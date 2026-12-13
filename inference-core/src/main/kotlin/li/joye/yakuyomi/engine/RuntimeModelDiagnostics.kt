package li.joye.yakuyomi.engine

/**
 * Explicit read-only observations. The caller must hold the owning engine's lifetime lease and
 * exclude inference/close for the entire call. No ordinary creation or forward invokes these APIs.
 */
@RequiresOptIn(
    message = "Runtime diagnostics require an explicit idle owner lease; values are export allowlists only",
    level = RequiresOptIn.Level.ERROR,
)
@Retention(AnnotationRetention.BINARY)
@Target(AnnotationTarget.CLASS, AnnotationTarget.FUNCTION, AnnotationTarget.PROPERTY)
annotation class EngineRuntimeDiagnosticsApi

enum class RuntimeNetState { OPEN, CLOSED }

/** Actual Net.opt fields; these do not identify selected kernels or exclusive memory ownership. */
data class RuntimeNetOptions(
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

data class RuntimeNetSnapshot(val state: RuntimeNetState, val options: RuntimeNetOptions?)

data class DetectorConfigurationSnapshot(
    val minSideBits: Int,
    val segThresholdBits: Int,
    val dbnetInputSize: Int,
    val detectUnsharp: Boolean,
    val dbBinThresholdBits: Int,
    val dbBoxThresholdBits: Int,
    val dbUnclipRatioBits: Int,
)

data class DetectorRuntimeSnapshot(
    val configuration: DetectorConfigurationSnapshot,
    /** Zero means the actual ordinary constructor requested NCNN's default thread selection. */
    val requestedThreads: Int,
    val serializeInference: Boolean,
    val lowPriority: Boolean,
    val net: RuntimeNetSnapshot,
)

/** Mirrors the existing createNet overload's branch without creating or changing a Net. */
@EngineRuntimeDiagnosticsApi
internal fun detectorRuntimeThreadRequest(flavor: NcnnFlavor): Int =
    if (flavor.numThreads > 0) flavor.numThreads else 0

/** Pure allowlist projection; never includes NcnnFlavor.hook or a model path. */
@EngineRuntimeDiagnosticsApi
fun DetectorConfig.configurationDiagnostics(): DetectorConfigurationSnapshot = DetectorConfigurationSnapshot(
    minSideBits = minSide.toRawBits(),
    segThresholdBits = segThreshold.toRawBits(),
    dbnetInputSize = dbnetInputSize,
    detectUnsharp = detectUnsharp,
    dbBinThresholdBits = dbBinThreshold.toRawBits(),
    dbBoxThresholdBits = dbBoxThreshold.toRawBits(),
    dbUnclipRatioBits = dbUnclipRatio.toRawBits(),
)

/**
 * Borrows an already-owned handle only for this synchronous read. Never loads, forwards, mutates,
 * releases, or retains it. Linkage/native/decoder failures propagate; none are reported as OPEN.
 */
@EngineRuntimeDiagnosticsApi
@OptIn(InternalEngineApi::class, NcnnLoadDiagnosticApi::class)
fun observeRuntimeNet(handle: Long): RuntimeNetSnapshot {
    if (handle == 0L) return RuntimeNetSnapshot(RuntimeNetState.CLOSED, null)
    val actual = NcnnBackend.readNetOptionsDiagnostic(handle)
    return RuntimeNetSnapshot(RuntimeNetState.OPEN, actual.runtimeOptionsSnapshot())
}

@OptIn(NcnnLoadDiagnosticApi::class)
internal fun NcnnNetOptions.runtimeOptionsSnapshot(): RuntimeNetOptions = RuntimeNetOptions(
    numThreads = numThreads,
    openmpBlocktime = openmpBlocktime,
    lightmode = lightmode,
    useWinogradConvolution = useWinogradConvolution,
    useWinograd23Convolution = useWinograd23Convolution,
    useWinograd43Convolution = useWinograd43Convolution,
    useWinograd63Convolution = useWinograd63Convolution,
    useSgemmConvolution = useSgemmConvolution,
    usePackingLayout = usePackingLayout,
    useFp16Packed = useFp16Packed,
    useFp16Storage = useFp16Storage,
    useFp16Arithmetic = useFp16Arithmetic,
    useBf16Storage = useBf16Storage,
    useBf16Packed = useBf16Packed,
    useInt8Inference = useInt8Inference,
    useInt8Packed = useInt8Packed,
    useInt8Storage = useInt8Storage,
    useInt8Arithmetic = useInt8Arithmetic,
    useLocalPoolAllocator = useLocalPoolAllocator,
    useMappedModelLoading = useMappedModelLoading,
    useA53A55OptimizedKernel = useA53A55OptimizedKernel,
    useVulkanCompute = useVulkanCompute,
)
