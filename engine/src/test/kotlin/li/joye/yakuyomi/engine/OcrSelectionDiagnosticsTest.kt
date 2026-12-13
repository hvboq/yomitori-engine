package li.joye.yakuyomi.engine

import java.util.concurrent.CancellationException
import li.joye.yakuyomi.engine.OcrSelectionDiagnostics.Event
import li.joye.yakuyomi.engine.OcrSelectionDiagnostics.EventType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class OcrSelectionDiagnosticsTest {
    @Test fun absentObserverDoesNotEvaluateTheProductionHashFactory() {
        val trace: OcrSelectionDiagnostics.LineTrace? = null
        var evaluations = 0
        val actual = trace.captureIfEnabled {
            evaluations++
            error("OFF must not inspect or allocate its diagnostic payload")
        }
        assertNull(actual)
        assertEquals(0, evaluations)
    }

    @Test fun lineAndEventCapsRejectBeforeEvaluatingPayloads() {
        val diagnostics = OcrSelectionDiagnostics(maxLines = 1, maxEvents = 2)
        val call = diagnostics.beginCall()
        val line = checkNotNull(call.line(0))
        assertNull(call.line(1))
        line.startAttempt(4, true)
        var evaluations = 0
        assertNull(line.captureIfEnabled { evaluations++; "not retained" })
        line.record { evaluations++; line.event(EventType.INFER) }
        call.finish(null)
        val snapshot = diagnostics.snapshot()
        assertEquals(0, evaluations)
        assertEquals(1L, snapshot.callCount)
        assertEquals(2L, snapshot.lineCount)
        assertEquals(1L, snapshot.recordedLines)
        assertEquals(1L, snapshot.droppedLines)
        assertEquals(2L, snapshot.droppedEvents)
        assertEquals(2, snapshot.events.size)
        assertTrue(snapshot.truncated)
        assertEquals(0L, snapshot.recordingFailureCount)
    }

    @Test fun snapshotIsDefensiveAndCannotMutateTheCollector() {
        val diagnostics = OcrSelectionDiagnostics()
        val call = diagnostics.beginCall()
        val before = diagnostics.snapshot()
        call.finish(null)
        val after = diagnostics.snapshot()
        assertEquals(1, before.events.size)
        assertEquals(2, after.events.size)
        assertFalse(after.truncated)
        try {
            (before.events as MutableList<Event>).clear()
            fail("Published diagnostic events must be immutable")
        } catch (_: UnsupportedOperationException) {
            assertEquals(2, diagnostics.snapshot().events.size)
        }
    }

    @Test fun ordinaryRecordingFailuresDisableFurtherPayloadsAndMarkTheSnapshotIncomplete() {
        for (inCapture in listOf(false, true)) {
            val diagnostics = OcrSelectionDiagnostics()
            val trace = checkNotNull(diagnostics.beginCall().line(0))
            if (inCapture) {
                assertNull(trace.captureIfEnabled { throw IllegalStateException("recording only") })
            } else {
                trace.record { throw IllegalStateException("recording only") }
            }
            var laterPayloads = 0
            trace.record { laterPayloads++; trace.event(EventType.LINE_END) }
            assertEquals(0, laterPayloads)
            val snapshot = diagnostics.snapshot()
            assertEquals(1L, snapshot.recordingFailureCount)
            assertEquals(1L, snapshot.droppedEvents)
            assertTrue(snapshot.truncated)
            assertEquals(1, snapshot.events.size)
        }
    }

    @Test fun cancellationAndErrorsEscapeBothRecordingBoundariesUnchanged() {
        for (failure in listOf(CancellationException("cancel"), AssertionError("fatal"))) {
            for (inCapture in listOf(false, true)) {
                val diagnostics = OcrSelectionDiagnostics()
                val trace = checkNotNull(diagnostics.beginCall().line(0))
                var caught: Throwable? = null
                try {
                    if (inCapture) trace.captureIfEnabled { throw failure } else trace.record { throw failure }
                } catch (error: Throwable) {
                    caught = error
                }
                assertSame(failure, caught)
                assertEquals(0L, diagnostics.snapshot().recordingFailureCount)
            }
        }
    }

    @Test fun oversizedTextIsDroppedAsIncompleteInsteadOfRetainingUnboundedPayloads() {
        val diagnostics = OcrSelectionDiagnostics()
        val trace = checkNotNull(diagnostics.beginCall().line(0))
        trace.record { trace.event(EventType.INFER, text = "x".repeat(4097)) }
        trace.record { trace.event(EventType.LINE_END, text = "actual result") }
        val snapshot = diagnostics.snapshot()
        assertEquals(1L, snapshot.droppedEvents)
        assertEquals(0L, snapshot.recordingFailureCount)
        assertTrue(snapshot.truncated)
        assertEquals("actual result", snapshot.events.last().text)
    }

    @Test fun indicesRolesAndLineCumulativeCountsRemainScalarAcrossAttempts() {
        val diagnostics = OcrSelectionDiagnostics()
        val first = diagnostics.beginCall()
        val trace = checkNotNull(first.line(3))
        trace.startAttempt(4, true)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.NOT_EVALUATED, trace.stemEvaluation)
        assertEquals(OcrSelectionDiagnostics.InferRole.PRIMARY, trace.contextRole(32))
        trace.stemEvaluated(true)
        assertEquals(OcrSelectionDiagnostics.InferRole.LEGACY_FALLBACK, trace.contextRole(16))
        trace.nativeStarted()
        trace.nativeCompleted()
        trace.startAttempt(8, false)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.NOT_EVALUATED, trace.stemEvaluation)
        assertEquals(OcrSelectionDiagnostics.InferRole.PRIMARY, trace.contextRole(32))
        trace.nativeStarted()
        trace.nativeCompleted()
        trace.record { trace.event(EventType.LINE_END, text = "body", accepted = true, intentionallyKept = false) }
        first.finish(null)
        val second = diagnostics.beginCall()
        assertEquals(2L, second.ordinal)
        val end = diagnostics.snapshot().events.single { it.type == EventType.LINE_END }
        assertEquals(1L, end.callOrdinal)
        assertEquals(3, end.lineIndex)
        assertEquals(1, end.attemptIndex)
        assertEquals(2L, checkNotNull(end.nativeCallsStarted))
        assertEquals(2L, checkNotNull(end.nativeCallsCompleted))
        assertNotNull(end.accepted)
        assertEquals(false, end.intentionallyKept)
    }

    @Test fun axisAwareAttemptRecordsReasonPadBicubicAndResetsPerAttemptState() {
        val diagnostics = OcrSelectionDiagnostics()
        val call = diagnostics.beginCall()
        val trace = checkNotNull(call.line(0))
        trace.startAttempt(4, true)
        assertEquals(OcrSelectionDiagnostics.InferRole.PRIMARY, trace.contextRole(32))
        trace.stemEvaluated(true)
        assertEquals(1, trace.contextCalls)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.PRESENT, trace.stemEvaluation)

        trace.startAxisAwareAttempt(14)
        assertEquals(1, trace.attemptIndex)
        assertEquals(0, trace.contextCalls)
        assertNull(trace.firstMargin)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.NOT_EVALUATED, trace.stemEvaluation)
        call.finish(null)

        val axisStart = diagnostics.snapshot().events
            .filter { it.type == EventType.ATTEMPT_START }
            .last()
        assertEquals(1, axisStart.attemptIndex)
        assertEquals("axis-aware-crop", axisStart.reason)
        assertEquals(14, axisStart.stripPad)
        assertEquals(true, axisStart.bicubic)
    }

    @Test fun orthogonalAttemptRecordsReasonPadBicubicAndResetsPerAttemptState() {
        val diagnostics = OcrSelectionDiagnostics()
        val call = diagnostics.beginCall()
        val trace = checkNotNull(call.line(0))
        trace.startAttempt(4, true)
        assertEquals(OcrSelectionDiagnostics.InferRole.PRIMARY, trace.contextRole(32))
        trace.stemEvaluated(true)
        assertEquals(1, trace.contextCalls)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.PRESENT, trace.stemEvaluation)

        trace.startOrthogonalAttempt(4)
        assertEquals(1, trace.attemptIndex)
        assertEquals(0, trace.contextCalls)
        assertNull(trace.firstMargin)
        assertEquals(OcrSelectionDiagnostics.StemEvaluation.NOT_EVALUATED, trace.stemEvaluation)
        call.finish(null)

        val orthoStart = diagnostics.snapshot().events
            .filter { it.type == EventType.ATTEMPT_START }
            .last()
        assertEquals(1, orthoStart.attemptIndex)
        assertEquals("orthogonal-orientation", orthoStart.reason)
        assertEquals(4, orthoStart.stripPad)
        assertEquals(true, orthoStart.bicubic)
    }

    @Test fun ordinaryConstructorsPreserveTheirJvmSignaturesAndDoNotInspectInputGeometry() {
        assertNotNull(OcrSelectionDiagnostics::class.java.getConstructor())
        assertNotNull(OcrSelectionDiagnostics::class.java.getConstructor(Int::class.javaPrimitiveType, Int::class.javaPrimitiveType))
        val unreadableQuad = unreadableQuad { error("Geometry is not enabled") }
        for (diagnostics in listOf(OcrSelectionDiagnostics(), OcrSelectionDiagnostics(1, 8), OcrSelectionDiagnostics(1, 8, false))) {
            val call = diagnostics.beginCall()
            val trace = checkNotNull(call.line(0))
            trace.captureInputGeometry(unreadableQuad, 0.5f)
            trace.record { trace.event(EventType.LINE_END, direction = "v") }
            call.finish(null)
            val snapshot = diagnostics.snapshot()
            assertFalse(snapshot.truncated)
            assertTrue(snapshot.events.all { it.inputGeometry == null })
        }
    }

    @Test fun explicitInputGeometryPreservesOriginalPointOrderRawBitsAndFinalDirection() {
        val score = Float.fromBits(0x3f000001)
        val quad = mutableListOf(Pt(-0.0f, 9f), Pt(3f, 7f), Pt(1f, 2f), Pt(8f, Float.fromBits(0x7fc0002a)))
        val expectedBits = listOf(
            Int.MIN_VALUE, 9f.toRawBits(), 3f.toRawBits(), 7f.toRawBits(),
            1f.toRawBits(), 2f.toRawBits(), 8f.toRawBits(), 0x7fc0002a,
        )
        val diagnostics = OcrSelectionDiagnostics(1, 16, captureInputGeometry = true)
        val call = diagnostics.beginCall()
        val trace = checkNotNull(call.line(0))
        trace.captureInputGeometry(quad, score)
        quad[0] = Pt(100f, 100f)
        trace.startAttempt(4, true)
        trace.record { trace.event(EventType.LINE_END, direction = "v", accepted = false) }
        call.finish(null)
        val snapshot = diagnostics.snapshot()
        assertFalse(snapshot.truncated)
        val end = snapshot.events.single { it.type == EventType.LINE_END }
        val geometry = checkNotNull(end.inputGeometry)
        assertEquals(expectedBits, geometry.orderedQuadFloatBits)
        assertEquals(score.toRawBits(), geometry.detectorScoreBits)
        assertEquals("v", end.direction)
        assertTrue(snapshot.events.filter { it.type != EventType.LINE_END }.all { it.inputGeometry == null })
        try {
            (geometry.orderedQuadFloatBits as MutableList<Int>)[0] = 0
            fail("Published input geometry must be immutable")
        } catch (_: UnsupportedOperationException) {
            assertEquals(expectedBits, checkNotNull(diagnostics.snapshot().events.single { it.type == EventType.LINE_END }.inputGeometry).orderedQuadFloatBits)
        }
    }

    @Test fun inputGeometryDefensivelyCopiesExactlyEightCoordinateBits() {
        val source = MutableList(8) { it }
        val geometry = OcrSelectionDiagnostics.InputGeometry(source, -1)
        source[0] = 999
        assertEquals((0..7).toList(), geometry.orderedQuadFloatBits)
        assertEquals(-1, geometry.detectorScoreBits)
        for (size in listOf(0, 7, 9)) {
            try {
                OcrSelectionDiagnostics.InputGeometry(List(size) { it }, 0)
                fail("Input geometry must have exactly four ordered points")
            } catch (_: IllegalArgumentException) {
                // Fixed shape also bounds a geometry payload independently of the caller's list.
            }
        }
    }

    @Test fun geometryDoesNotAddEventsOrChangeExistingScalarFields() {
        fun collect(withGeometry: Boolean): OcrSelectionDiagnostics.Snapshot {
            val diagnostics = OcrSelectionDiagnostics(1, 16, captureInputGeometry = withGeometry)
            val call = diagnostics.beginCall()
            val trace = checkNotNull(call.line(5))
            trace.captureInputGeometry(listOf(Pt(4f, 2f), Pt(7f, 3f), Pt(8f, 9f), Pt(1f, 6f)), 0.75f)
            trace.startAttempt(4, true)
            trace.nativeStarted()
            trace.nativeCompleted()
            trace.record { trace.event(EventType.INFER, text = "same", probabilityBits = 0.7f.toRawBits()) }
            trace.record { trace.event(EventType.LINE_END, text = "same", accepted = true, direction = "h") }
            call.finish(null)
            return diagnostics.snapshot()
        }
        val ordinary = collect(false)
        val geometry = collect(true)
        assertEquals(ordinary.copy(events = emptyList()), geometry.copy(events = emptyList()))
        assertEquals(ordinary.events, geometry.events.map { it.copy(inputGeometry = null) })
        assertNotNull(geometry.events.single { it.type == EventType.LINE_END }.inputGeometry)
    }

    @Test fun inputGeometryHonorsLineAndEventAdmissionBeforeReadingCoordinates() {
        val unreadableQuad = unreadableQuad { error("A full collector must not read geometry") }
        val diagnostics = OcrSelectionDiagnostics(1, 1, captureInputGeometry = true)
        val call = diagnostics.beginCall()
        val trace = checkNotNull(call.line(0))
        assertNull(call.line(1))
        trace.captureInputGeometry(unreadableQuad, 0.5f)
        trace.record { trace.event(EventType.LINE_END) }
        call.finish(null)
        val snapshot = diagnostics.snapshot()
        assertEquals(1L, snapshot.recordedLines)
        assertEquals(1L, snapshot.droppedLines)
        assertEquals(2L, snapshot.droppedEvents)
        assertEquals(0L, snapshot.recordingFailureCount)
        assertEquals(1, snapshot.events.size)
        assertTrue(snapshot.truncated)
    }

    @Test fun invalidInputGeometryDisablesRecordingWithoutTurningItIntoAnOcrFailure() {
        val diagnostics = OcrSelectionDiagnostics(1, 8, captureInputGeometry = true)
        val call = diagnostics.beginCall()
        val trace = checkNotNull(call.line(0))
        trace.captureInputGeometry(listOf(Pt(0f, 0f)), 0.5f)
        var laterReads = 0
        trace.captureInputGeometry(unreadableQuad { laterReads++; error("Already disabled") }, 0.5f)
        trace.record { trace.event(EventType.LINE_END) }
        call.finish(null)
        val snapshot = diagnostics.snapshot()
        assertEquals(0, laterReads)
        assertEquals(1L, snapshot.recordingFailureCount)
        assertEquals(2L, snapshot.droppedEvents)
        assertTrue(snapshot.truncated)
    }

    @Test fun inputGeometryCapturePreservesCancellationAndFatalErrors() {
        for (failure in listOf(CancellationException("cancel"), AssertionError("fatal"))) {
            val diagnostics = OcrSelectionDiagnostics(1, 8, captureInputGeometry = true)
            val trace = checkNotNull(diagnostics.beginCall().line(0))
            var caught: Throwable? = null
            try {
                trace.captureInputGeometry(unreadableQuad { throw failure }, 0.5f)
            } catch (error: Throwable) {
                caught = error
            }
            assertSame(failure, caught)
            assertEquals(0L, diagnostics.snapshot().recordingFailureCount)
        }
    }

    private fun unreadableQuad(onRead: () -> Nothing): List<Pt> = object : AbstractList<Pt>() {
        override val size: Int get() = onRead()
        override fun get(index: Int): Pt = onRead()
    }
}
