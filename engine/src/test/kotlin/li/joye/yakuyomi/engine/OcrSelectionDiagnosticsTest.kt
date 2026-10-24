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
}
