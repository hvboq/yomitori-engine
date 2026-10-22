package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class OcrRecoveryTest {
    @Test fun recoveryUsesChangedCropsAndStopsAfterTwoAlternatives() = runBlocking {
        val line = line()
        val calls = mutableListOf<Pair<OcrAttempt, Boolean>>()
        assertFalse(recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { attempt, policy ->
            calls += attempt to policy
            false
        })
        assertEquals(listOf(OcrAttempt(4, true), OcrAttempt(8, false), OcrAttempt(12, true)), calls.map { it.first })
        assertEquals(listOf(true, false, false), calls.map { it.second })
        assertEquals("", line.text)
    }

    @Test fun aRecoveredLineIsNeverOverwrittenByLaterAlternatives() = runBlocking {
        val line = line()
        var calls = 0
        recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { _, _ ->
            calls++
            if (calls == 2) line.text = "読めた"
            false
        }
        assertEquals(2, calls)
        assertEquals("読めた", line.text)
    }

    @Test fun existingTextNeedsNoRecognition() = runBlocking {
        val line = line().apply { text = "成功済み" }
        recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { _, _ ->
            fail("Recognized lines must remain monotonic")
            false
        }
        assertEquals("成功済み", line.text)
    }

    @Test fun intentionalIgnoreStopsWithoutCreatingPendingFallbacks() = runBlocking {
        var calls = 0
        assertTrue(recognizeWithRecovery(line(), ocrRecoveryAttempts(4, true)) { _, policy ->
            calls++
            assertTrue(policy)
            true
        })
        assertEquals(1, calls)
    }

    @Test fun capacityFailurePropagatesWithoutAnotherCrop() = runBlocking {
        var calls = 0
        try {
            recognizeWithRecovery(line(), ocrRecoveryAttempts(4, true)) { _, _ ->
                calls++
                throw OcrInputTooLong(10000)
            }
            fail("Capacity failures must remain failures")
        } catch (_: OcrInputTooLong) {
            assertEquals(1, calls)
        }
    }

    @Test fun cancellationIsNeverConsumedAsEmptyOcr() = runBlocking {
        var calls = 0
        try {
            recognizeWithRecovery(line(), ocrRecoveryAttempts(4, true)) { _, _ ->
                calls++
                throw CancellationException("stop")
            }
            fail("Cancellation must propagate")
        } catch (_: CancellationException) {
            assertEquals(1, calls)
        }
    }

    @Test fun cropExpansionCannotOverflowToNegativePadding() {
        val attempts = ocrRecoveryAttempts(Int.MAX_VALUE, true)
        assertEquals(2, attempts.size)
        assertTrue(attempts.all { it.stripPad == Int.MAX_VALUE })
    }

    private fun line() = TextLine(listOf(Pt(0f, 0f), Pt(50f, 0f), Pt(50f, 20f), Pt(0f, 20f)), 1f)
}
