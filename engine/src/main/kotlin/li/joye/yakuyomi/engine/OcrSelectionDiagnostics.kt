package li.joye.yakuyomi.engine

import java.security.MessageDigest
import java.util.Collections
import java.util.concurrent.CancellationException

/**
 * Explicit, bounded observation of an owning private [Ocr]. It does not select an OCR result.
 * No images, tensors, native handles or TextLines are retained. Create a new collector for each
 * diagnostic run; warm-up is excluded. A truncated snapshot is never complete path evidence.
 */
@InternalEngineApi
class OcrSelectionDiagnostics(val maxLines: Int = 128, val maxEvents: Int = 4096) {
    private var inputGeometryEnabled = false

    /** Preserve the ordinary constructor and require a separate, explicit geometry opt-in. */
    constructor(maxLines: Int, maxEvents: Int, captureInputGeometry: Boolean) : this(maxLines, maxEvents) {
        inputGeometryEnabled = captureInputGeometry
    }

    init {
        require(maxLines in 1..4096)
        require(maxEvents in 1..65536)
    }

    enum class EventType { CALL_START, CALL_END, ATTEMPT_START, CROP, INFER, CONTEXT, TERMINAL, ATTEMPT_END, LINE_END }
    enum class InferRole { PRIMARY, LEGACY_FALLBACK, BODY }
    enum class StemEvaluation { NOT_EVALUATED, ABSENT, PRESENT }

    /**
     * Original recognize-input geometry, before crop expansion or sorting. Coordinates are the
     * ordered x/y Float raw bits of exactly four input points; this is not an OCR confidence score.
     * No source list, TextLine or mutable array is retained.
     */
    class InputGeometry internal constructor(orderedQuadFloatBits: List<Int>, val detectorScoreBits: Int) {
        val orderedQuadFloatBits: List<Int>

        init {
            require(orderedQuadFloatBits.size == 8)
            this.orderedQuadFloatBits = Collections.unmodifiableList(ArrayList(orderedQuadFloatBits))
        }
    }

    /**
     * Indices are call ordinal 1-based, line/attempt 0-based; -1 means outside a line/attempt.
     * INFER text/probability are the unchanged private infer result, before selection/correction.
     * Native counters are line-cumulative entries/returns of that existing inference boundary.
     * CROP quad SHA uses expanded, sorted warp coordinates, not the original removal geometry.
     * Optional LINE_END inputGeometry uses original ordered coordinates; direction is the final
     * line direction. The line index is local to this recognize call, including resume subsets.
     */
    data class Event(
        val callOrdinal: Long,
        val lineIndex: Int,
        val attemptIndex: Int,
        val type: EventType,
        val role: InferRole? = null,
        val reason: String? = null,
        val stripPad: Int? = null,
        val bicubic: Boolean? = null,
        val direction: String? = null,
        val stripWidth: Int? = null,
        val stripHeight: Int? = null,
        val requestedMargin: Int? = null,
        val actualMargin: Int? = null,
        val selectedMargin: Int? = null,
        val stemEvaluation: StemEvaluation? = null,
        val text: String? = null,
        val probabilityBits: Int? = null,
        val inputWidth: Int? = null,
        val inputHeight: Int? = null,
        val chwSha256: String? = null,
        val quadSha256: String? = null,
        val bodyMode: String? = null,
        val bodyEnd: Int? = null,
        val originalText: String? = null,
        val bodyText: String? = null,
        val correctedText: String? = null,
        val accepted: Boolean? = null,
        val intentionallyKept: Boolean? = null,
        val nativeCallsStarted: Long? = null,
        val nativeCallsCompleted: Long? = null,
        val errorClass: String? = null,
        val inputGeometry: InputGeometry? = null,
    )

    data class Snapshot(
        val callCount: Long,
        val lineCount: Long,
        val recordedLines: Long,
        val droppedLines: Long,
        val droppedEvents: Long,
        val recordingFailureCount: Long,
        val truncated: Boolean,
        val events: List<Event>,
    )

    private val lock = Any()
    private val events = ArrayList<Event>()
    private var callCount = 0L
    private var lineCount = 0L
    private var recordedLines = 0L
    private var droppedLines = 0L
    private var droppedEvents = 0L
    private var recordingFailureCount = 0L
    private var retainedTextCodeUnits = 0L
    private var disabled = false

    fun snapshot(): Snapshot = synchronized(lock) {
        Snapshot(
            callCount, lineCount, recordedLines, droppedLines, droppedEvents, recordingFailureCount,
            droppedLines != 0L || droppedEvents != 0L || recordingFailureCount != 0L,
            Collections.unmodifiableList(ArrayList(events)),
        )
    }

    internal fun beginCall(): CallTrace {
        val ordinal = synchronized(lock) {
            callCount = increment(callCount)
            callCount
        }
        return CallTrace(this, ordinal).also { call ->
            record { Event(call.ordinal, -1, -1, EventType.CALL_START) }
        }
    }

    /** Factories and hashes are evaluated only after event admission, never when disabled/full. */
    internal fun record(factory: () -> Event) {
        synchronized(lock) {
            if (disabled || events.size >= maxEvents) {
                droppedEvents = increment(droppedEvents)
                return
            }
            try {
                val event = factory()
                val lengths = listOf(
                    event.reason, event.direction, event.text, event.chwSha256, event.quadSha256,
                    event.bodyMode, event.originalText, event.bodyText, event.correctedText, event.errorClass,
                )
                val units = lengths.sumOf { it?.length?.toLong() ?: 0L }
                if (lengths.any { (it?.length ?: 0) > MAX_FIELD_CODE_UNITS } ||
                    units > MAX_RETAINED_CODE_UNITS - retainedTextCodeUnits
                ) {
                    droppedEvents = increment(droppedEvents)
                    return
                }
                events.add(event)
                retainedTextCodeUnits += units
            } catch (error: CancellationException) {
                throw error
            } catch (_: Exception) {
                recordingFailureCount = increment(recordingFailureCount)
                disabled = true
            }
        }
    }

    /** Recording-only computation. OCR/native operations must remain outside this boundary. */
    internal fun <T> capture(factory: () -> T): T? = synchronized(lock) {
        if (disabled || events.size >= maxEvents) return@synchronized null
        try {
            factory()
        } catch (error: CancellationException) {
            throw error
        } catch (_: Exception) {
            recordingFailureCount = increment(recordingFailureCount)
            disabled = true
            null
        }
    }

    internal class CallTrace(private val owner: OcrSelectionDiagnostics, val ordinal: Long) {
        fun line(index: Int): LineTrace? = synchronized(owner.lock) {
            owner.lineCount = increment(owner.lineCount)
            if (owner.recordedLines >= owner.maxLines) {
                owner.droppedLines = increment(owner.droppedLines)
                null
            } else {
                owner.recordedLines = increment(owner.recordedLines)
                LineTrace(owner, ordinal, index)
            }
        }

        fun finish(error: Throwable?) = owner.record {
            Event(ordinal, -1, -1, EventType.CALL_END, reason = if (error == null) "completed" else "error",
                errorClass = error?.javaClass?.name)
        }
    }

    internal class LineTrace(private val owner: OcrSelectionDiagnostics, val ordinal: Long, val index: Int) {
        private var inputGeometry: InputGeometry? = null

        var attemptIndex = -1
            private set
        var contextCalls = 0
            private set
        var firstMargin: Int? = null
            private set
        var stemEvaluation = StemEvaluation.NOT_EVALUATED
            private set
        var nativeCallsStarted = 0L
            private set
        var nativeCallsCompleted = 0L
            private set

        /** Called once before OCR mutates the line; disabled/full recording never reads the quad. */
        fun captureInputGeometry(quad: List<Pt>, detectorScore: Float) {
            if (!owner.inputGeometryEnabled) return
            inputGeometry = owner.capture {
                require(quad.size == 4)
                val bits = ArrayList<Int>(8)
                for (point in quad) {
                    bits.add(point.x.toRawBits())
                    bits.add(point.y.toRawBits())
                }
                InputGeometry(bits, detectorScore.toRawBits())
            }
        }

        fun startAttempt(pad: Int, bicubic: Boolean) = beginAttempt(pad, bicubic, null)

        fun startSlantedReverseAttempt(pad: Int) = beginAttempt(pad, true, "slanted-reverse")

        fun startAxisAwareAttempt(readingPad: Int) = beginAttempt(readingPad, true, "axis-aware-crop")

        fun startOrthogonalAttempt(pad: Int) = beginAttempt(pad, true, "orthogonal-orientation")

        fun startSiblingDeoverlapAttempt(pad: Int) = beginAttempt(pad, true, "sibling-deoverlap")

        fun startInvertedAttempt(pad: Int) = beginAttempt(pad, true, "inverted-source-rgb")

        private fun beginAttempt(pad: Int, bicubic: Boolean, reason: String?) {
            attemptIndex++
            contextCalls = 0
            firstMargin = null
            stemEvaluation = StemEvaluation.NOT_EVALUATED
            record { event(EventType.ATTEMPT_START, reason = reason, stripPad = pad, bicubic = bicubic) }
        }

        fun contextRole(margin: Int): InferRole {
            if (contextCalls++ == 0) {
                firstMargin = margin
                return InferRole.PRIMARY
            }
            return InferRole.LEGACY_FALLBACK
        }

        fun stemEvaluated(found: Boolean) {
            stemEvaluation = if (found) StemEvaluation.PRESENT else StemEvaluation.ABSENT
        }

        fun nativeStarted() { nativeCallsStarted = increment(nativeCallsStarted) }
        fun nativeCompleted() { nativeCallsCompleted = increment(nativeCallsCompleted) }
        fun record(factory: () -> Event) = owner.record(factory)
        fun <T> capture(factory: () -> T): T? = owner.capture(factory)

        fun event(
            type: EventType,
            role: InferRole? = null,
            reason: String? = null,
            stripPad: Int? = null,
            bicubic: Boolean? = null,
            direction: String? = null,
            stripWidth: Int? = null,
            stripHeight: Int? = null,
            requestedMargin: Int? = null,
            actualMargin: Int? = null,
            selectedMargin: Int? = null,
            stemEvaluation: StemEvaluation? = null,
            text: String? = null,
            probabilityBits: Int? = null,
            inputWidth: Int? = null,
            inputHeight: Int? = null,
            chwSha256: String? = null,
            quadSha256: String? = null,
            bodyMode: String? = null,
            bodyEnd: Int? = null,
            originalText: String? = null,
            bodyText: String? = null,
            correctedText: String? = null,
            accepted: Boolean? = null,
            intentionallyKept: Boolean? = null,
            errorClass: String? = null,
        ) = Event(
            ordinal, index, attemptIndex, type, role, reason, stripPad, bicubic, direction, stripWidth,
            stripHeight, requestedMargin, actualMargin, selectedMargin, stemEvaluation, text, probabilityBits,
            inputWidth, inputHeight, chwSha256, quadSha256, bodyMode, bodyEnd, originalText, bodyText,
            correctedText, accepted, intentionallyKept, nativeCallsStarted, nativeCallsCompleted, errorClass,
            if (type == EventType.LINE_END) inputGeometry else null,
        )
    }

    internal companion object {
        private const val MAX_FIELD_CODE_UNITS = 4096
        private const val MAX_RETAINED_CODE_UNITS = 262144L
        private fun increment(value: Long): Long = if (value == Long.MAX_VALUE) value else value + 1

        /** SHA of exact float raw bits in little-endian order; no tensor copy is retained. */
        internal fun floatBitsSha256(values: FloatArray): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(4096)
            var used = 0
            for (value in values) {
                val bits = value.toRawBits()
                for (shift in 0..24 step 8) buffer[used++] = (bits ushr shift).toByte()
                if (used == buffer.size) {
                    digest.update(buffer)
                    used = 0
                }
            }
            if (used != 0) digest.update(buffer, 0, used)
            val alphabet = "0123456789abcdef"
            val output = CharArray(64)
            digest.digest().forEachIndexed { index, byte ->
                val unsigned = byte.toInt() and 255
                output[index * 2] = alphabet[unsigned ushr 4]
                output[index * 2 + 1] = alphabet[unsigned and 15]
            }
            return String(output)
        }
    }
}

/** Null observation never evaluates or allocates the recording payload at the call site. */
internal inline fun <T> OcrSelectionDiagnostics.LineTrace?.captureIfEnabled(crossinline factory: () -> T): T? {
    val trace = this ?: return null
    return trace.capture { factory() }
}
