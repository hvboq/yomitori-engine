package li.joye.yakuyomi.engine

/** Direct-backend experiments only; these observations do not instrument production constructors. */
@RequiresOptIn(
    message = "Explicit native load diagnostics require idle engines and single-owner handle lifetimes",
    level = RequiresOptIn.Level.ERROR,
)
@Retention(AnnotationRetention.BINARY)
@Target(AnnotationTarget.CLASS, AnnotationTarget.FUNCTION, AnnotationTarget.PROPERTY)
annotation class NcnnLoadDiagnosticApi

/** Actual fields from the bundled ncnn::Net::opt, not inferred constructor defaults or selected kernels. */
@NcnnLoadDiagnosticApi
data class NcnnNetOptions(
    val numThreads: Int,
    val openmpBlocktime: Int,
    val lightmode: Boolean,
    val useWinogradConvolution: Boolean,
    val useWinograd23Convolution: Boolean,
    val useWinograd43Convolution: Boolean,
    val useWinograd63Convolution: Boolean,
    val useSgemmConvolution: Boolean,
    val usePackingLayout: Boolean,
    val useFp16Packed: Boolean,
    val useFp16Storage: Boolean,
    val useFp16Arithmetic: Boolean,
    val useBf16Storage: Boolean,
    val useBf16Packed: Boolean,
    val useInt8Inference: Boolean,
    val useInt8Packed: Boolean,
    val useInt8Storage: Boolean,
    val useInt8Arithmetic: Boolean,
    val useLocalPoolAllocator: Boolean,
    val useMappedModelLoading: Boolean,
    val useA53A55OptimizedKernel: Boolean,
    val useVulkanCompute: Boolean,
)

@NcnnLoadDiagnosticApi
enum class NcnnLoadStage(internal val wireId: Int) {
    BEFORE_NEW_NET(1),
    AFTER_NEW_NET(2),
    AFTER_CONFIG(3),
    AFTER_LOAD_PARAM(4),
    AFTER_LOAD_MODEL(5),
    AFTER_FAILED_DELETE(6),
    BEFORE_DELETE(7),
    AFTER_DELETE(8),
}

/**
 * CLOCK_MONOTONIC brackets each small sample. mallinfo is process-wide, non-atomic and inherently
 * incomplete: these values are neither RSS/PSS nor a model's exclusive ownership. No callbacks,
 * logs, smaps or file IO run inside a sample. SimpleOMP bootstrap precedes this JNI observation.
 */
@NcnnLoadDiagnosticApi
data class NcnnLoadSnapshot(
    val stage: NcnnLoadStage,
    val startedAtNs: Long,
    val finishedAtNs: Long,
    val allocatedBytes: Long,
    val arenaBytes: Long,
    val mappedBytes: Long,
    val freeBytes: Long,
    val options: NcnnNetOptions?,
) {
    val sampleOverheadNs: Long get() = finishedAtNs - startedAtNs
}

/** No native pointer, path, recognized text or model contents escape through this report. */
@NcnnLoadDiagnosticApi
data class NcnnLoadReport(
    val headerVersionNumber: Int,
    val linkedVersionNumber: Int,
    val paramResult: Int,
    val modelResult: Int,
    val usedExtendedOptions: Boolean,
    val winogradDisabled: Boolean,
    val loaded: Boolean,
    val snapshots: List<NcnnLoadSnapshot>,
) {
    companion object {
        /** Sentinel reported for [modelResult] when `load_param` failed and `load_model` was skipped. */
        const val MODEL_RESULT_SKIPPED = Int.MIN_VALUE
    }
}

@NcnnLoadDiagnosticApi
data class NcnnReleaseReport(
    val headerVersionNumber: Int,
    val linkedVersionNumber: Int,
    val snapshots: List<NcnnLoadSnapshot>,
)

/**
 * One diagnostic Net owner. Run all synchronous work on one executor and loan the handle only
 * inside [withHandle]; it must not escape that block. The ordinary ncnn forward lock does not
 * protect handle lifetime. Reentrant borrowing/closing is rejected, while another thread waits
 * for the current loan to finish. Existing production owners and release paths are unchanged.
 * Use [detachHandle] for a permanent ownership transfer instead of storing a borrowed handle.
 */
@NcnnLoadDiagnosticApi
class NcnnDiagnosticNet internal constructor(
    handle: Long,
    val loadReport: NcnnLoadReport,
    private val releaser: NcnnDiagnosticReleaser,
) : AutoCloseable {
    private var nativeHandle = handle
    private var borrowed = false

    val isOpen: Boolean
        @Synchronized get() = nativeHandle != 0L

    @Synchronized
    fun <T> withHandle(block: (Long) -> T): T {
        check(nativeHandle != 0L) { "Diagnostic Net is not open" }
        check(!borrowed) { "Diagnostic handle is already borrowed" }
        borrowed = true
        return try {
            block(nativeHandle)
        } finally {
            borrowed = false
        }
    }

    /**
     * Permanently transfers the open Net to the caller without releasing it or allocating a report.
     * This primitive-long return is an ownership transfer, not a loan: this owner becomes closed,
     * later close calls do nothing, and a second transfer or later loan is rejected. A reentrant
     * transfer during [withHandle] is rejected; another thread waits until that loan has ended.
     *
     * The caller must synchronously adopt the handle into an empty model wrapper. Until adoption
     * succeeds, it must release the handle through ordinary native release if adoption fails.
     * After adoption, only the new wrapper may release it, after all of its work has completed.
     * Never retain a second owning alias or pass a borrowed handle to this adoption path.
     */
    @Synchronized
    fun detachHandle(): Long {
        check(nativeHandle != 0L) { "Diagnostic Net is not open" }
        check(!borrowed) { "Cannot detach a borrowed diagnostic handle" }
        val handle = nativeHandle
        nativeHandle = 0L
        return handle
    }

    /**
     * Allocation happens before ownership transfer. If it fails, [close] still needs no report
     * allocation. Once native release starts it always deletes the Net, including output errors;
     * clearing the handle first prevents a decoder/copy failure from causing a second delete.
     */
    @Synchronized
    fun closeWithReport(): NcnnReleaseReport? {
        if (nativeHandle == 0L) return null
        check(!borrowed) { "Cannot close a borrowed diagnostic handle" }
        val output = LongArray(NcnnLoadDiagnosticCodec.RELEASE_LONGS)
        val handle = nativeHandle
        nativeHandle = 0L
        try {
            releaser.releaseWithReport(handle, output)
        } catch (missingEntry: UnsatisfiedLinkError) {
            // This error cannot originate in the diagnostic release body: its native ownership
            // transfer never happened. A stale/partial library may still expose ordinary release.
            // Native output/decode errors take the normal already-deleted path, never this fallback.
            try {
                releaser.release(handle)
            } catch (releaseFailure: Throwable) {
                if (releaseFailure !== missingEntry) missingEntry.addSuppressed(releaseFailure)
            }
            throw missingEntry
        }
        return NcnnLoadDiagnosticCodec.decodeRelease(output)
    }

    /** Fallback teardown allocates no diagnostic payload and remains safe after decode failures. */
    @Synchronized
    override fun close() {
        if (nativeHandle == 0L) return
        check(!borrowed) { "Cannot close a borrowed diagnostic handle" }
        val handle = nativeHandle
        nativeHandle = 0L
        releaser.release(handle)
    }
}

/** Primitive-long calls avoid boxing a native pointer during allocation-free fallback teardown. */
internal interface NcnnDiagnosticReleaser {
    fun release(handle: Long)
    fun releaseWithReport(handle: Long, output: LongArray)
}

/** Fixed layout shared only by the opt-in JNI entries; strict decoding catches stale library ABI. */
@OptIn(NcnnLoadDiagnosticApi::class)
internal object NcnnLoadDiagnosticCodec {
    const val SCHEMA_VERSION = 1L
    const val OPTION_LONGS = 22
    const val SAMPLE_LONGS = 8 + OPTION_LONGS
    const val LOAD_HEADER_LONGS = 10
    const val LOAD_LONGS = LOAD_HEADER_LONGS + 6 * SAMPLE_LONGS
    const val RELEASE_HEADER_LONGS = 5
    const val RELEASE_LONGS = RELEASE_HEADER_LONGS + 2 * SAMPLE_LONGS
    const val OPTIONS_HEADER_LONGS = 3
    const val OPTIONS_LONGS = OPTIONS_HEADER_LONGS + OPTION_LONGS

    fun decodeLoad(raw: LongArray, hasHandle: Boolean): NcnnLoadReport {
        require(raw.size == LOAD_LONGS) { "Invalid load diagnostic length" }
        version(raw)
        val paramResult = int(raw[3])
        val modelResult = int(raw[4])
        val loaded = boolean(raw[6])
        require(loaded == hasHandle && loaded == (paramResult == 0 && modelResult == 0)) {
            "Load result and diagnostic ownership disagree"
        }
        require(paramResult == 0 || modelResult == NcnnLoadReport.MODEL_RESULT_SKIPPED) {
            "Failed load_param must skip load_model"
        }
        val stages = buildList {
            add(NcnnLoadStage.BEFORE_NEW_NET)
            add(NcnnLoadStage.AFTER_NEW_NET)
            add(NcnnLoadStage.AFTER_CONFIG)
            add(NcnnLoadStage.AFTER_LOAD_PARAM)
            if (paramResult == 0) add(NcnnLoadStage.AFTER_LOAD_MODEL)
            if (!loaded) add(NcnnLoadStage.AFTER_FAILED_DELETE)
        }
        require(raw[5] == stages.size.toLong() && raw[9] == 0L) { "Invalid load diagnostic header" }
        val snapshots = snapshots(raw, LOAD_HEADER_LONGS, stages)
        return NcnnLoadReport(
            positiveInt(raw[1]),
            positiveInt(raw[2]),
            paramResult,
            modelResult,
            boolean(raw[7]),
            boolean(raw[8]),
            loaded,
            snapshots,
        )
    }

    fun decodeRelease(raw: LongArray): NcnnReleaseReport {
        require(raw.size == RELEASE_LONGS) { "Invalid release diagnostic length" }
        version(raw)
        require(raw[3] == 2L && raw[4] == 0L) { "Invalid release diagnostic header" }
        return NcnnReleaseReport(
            positiveInt(raw[1]),
            positiveInt(raw[2]),
            snapshots(raw, RELEASE_HEADER_LONGS, listOf(NcnnLoadStage.BEFORE_DELETE, NcnnLoadStage.AFTER_DELETE)),
        )
    }

    fun decodeOptions(raw: LongArray): NcnnNetOptions {
        require(raw.size == OPTIONS_LONGS) { "Invalid options diagnostic length" }
        version(raw)
        return options(raw, OPTIONS_HEADER_LONGS)
    }

    private fun version(raw: LongArray) {
        require(raw[0] == SCHEMA_VERSION) { "Unsupported native load diagnostic schema" }
        positiveInt(raw[1])
        positiveInt(raw[2])
    }

    private fun snapshots(raw: LongArray, header: Int, stages: List<NcnnLoadStage>): List<NcnnLoadSnapshot> {
        var previousEnd = 0L
        val result = stages.mapIndexed { index, stage ->
            val start = header + index * SAMPLE_LONGS
            require(raw[start] == stage.wireId.toLong()) { "Unexpected native load diagnostic stage" }
            val sampleStart = raw[start + 1]
            val sampleEnd = raw[start + 2]
            require(sampleStart > 0 && sampleStart >= previousEnd && sampleEnd >= sampleStart) {
                "Native load diagnostic clock is not monotonic"
            }
            previousEnd = sampleEnd
            require((3..6).all { raw[start + it] >= 0 }) { "Negative allocator observation" }
            val hasOptions = boolean(raw[start + 7])
            val expectedOptions = stage != NcnnLoadStage.BEFORE_NEW_NET &&
                stage != NcnnLoadStage.AFTER_FAILED_DELETE && stage != NcnnLoadStage.AFTER_DELETE
            require(hasOptions == expectedOptions) { "Unexpected native options lifetime" }
            val options = if (hasOptions) {
                options(raw, start + 8)
            } else {
                require((start + 8 until start + SAMPLE_LONGS).all { raw[it] == 0L }) {
                    "Options survived the native Net lifetime"
                }
                null
            }
            NcnnLoadSnapshot(
                stage,
                sampleStart,
                sampleEnd,
                raw[start + 3],
                raw[start + 4],
                raw[start + 5],
                raw[start + 6],
                options,
            )
        }
        require((header + stages.size * SAMPLE_LONGS until raw.size).all { raw[it] == 0L }) {
            "Unexpected trailing native load diagnostic data"
        }
        return result
    }

    private fun options(raw: LongArray, start: Int): NcnnNetOptions {
        val threads = positiveInt(raw[start])
        require(threads <= 4096) { "Unbounded native thread count" }
        val blocktime = int(raw[start + 1])
        require(blocktime >= 0) { "Negative OpenMP blocktime" }
        val flags = (2 until OPTION_LONGS).map { boolean(raw[start + it]) }
        return NcnnNetOptions(
            threads,
            blocktime,
            flags[0], flags[1], flags[2], flags[3], flags[4], flags[5], flags[6], flags[7], flags[8], flags[9],
            flags[10], flags[11], flags[12], flags[13], flags[14],
            flags[15], flags[16], flags[17], flags[18], flags[19],
        )
    }

    private fun boolean(value: Long): Boolean {
        require(value == 0L || value == 1L) { "Invalid native option boolean" }
        return value == 1L
    }

    private fun int(value: Long): Int {
        require(value in Int.MIN_VALUE.toLong()..Int.MAX_VALUE.toLong()) { "Invalid native integer" }
        return value.toInt()
    }

    private fun positiveInt(value: Long): Int = int(value).also {
        require(it > 0) { "Invalid native positive integer" }
    }
}
