package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class OcrPolarityRecoveryTest {
    @Test fun ordinarySuccessAndExistingTextNeverRequestInvertedCrops() = runBlocking {
        for (preexisting in listOf(false, true)) {
            val line = line().apply { if (preexisting) text = "KNOWN" }
            var ordinaryCalls = 0
            val kept = recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { _, _ ->
                ordinaryCalls++
                if (ordinaryCalls == 2) line.text = "KNOWN"
                false
            }
            assertFalse(recoverInvertedOcr(line, kept, 4, 0.5f) {
                fail("Successful text must not be reprocessed")
                null
            })
            assertEquals(if (preexisting) 0 else 2, ordinaryCalls)
            assertEquals("KNOWN", line.text)
        }
    }

    @Test fun intentionalIgnoreNeverRequestsInvertedCrops() = runBlocking {
        val line = line()
        var ordinaryCalls = 0
        val kept = recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { _, policy ->
            ordinaryCalls++
            assertTrue(policy)
            true
        }
        assertFalse(recoverInvertedOcr(line, kept, 4, 0.5f) {
            fail("Intentional exclusions must remain exclusions")
            null
        })
        assertEquals(1, ordinaryCalls)
        assertEquals("", line.text)
    }

    @Test fun onlyTwoQualifiedExactCandidatesCommitAfterOrdinaryExhaustion() = runBlocking {
        val line = line().apply { direction = "v" }
        val originalQuad = line.quad
        val originalScore = line.score.toRawBits()
        var ordinaryCalls = 0
        val kept = recognizeWithRecovery(line, ocrRecoveryAttempts(4, true)) { _, _ ->
            ordinaryCalls++
            false
        }
        val pads = mutableListOf<Int>()
        assertTrue(recoverInvertedOcr(line, kept, 4, 0.5f) { pad ->
            assertEquals("", line.text)
            assertEquals("v", line.direction)
            pads += pad
            candidate(sourcePad = pad)
        })
        assertEquals(3, ordinaryCalls)
        assertEquals(listOf(4, 8), pads)
        assertEquals("NEUTRAL", line.text)
        assertEquals("h", line.direction)
        assertSame(originalQuad, line.quad)
        assertEquals(originalScore, line.score.toRawBits())
    }

    @Test fun firstRejectedCandidateStopsBeforeTheSecondCrop() = runBlocking {
        for (first in listOf(null, candidate(probability = 0.98f), candidate(text = "  "))) {
            val line = line()
            var calls = 0
            assertFalse(recoverInvertedOcr(line, false, 4, 0.5f) {
                calls++
                first
            })
            assertEquals(1, calls)
            assertEquals("", line.text)
        }
    }

    @Test fun aRejectedSecondCandidateDoesNotPublishFirstCandidate() = runBlocking {
        val rejections = listOf(
            null,
            candidate(probability = 0.98f, sourcePad = 8),
            candidate(text = "NEUTRAL ", sourcePad = 8),
            candidate(text = "DIFFERENT", sourcePad = 8),
            candidate(direction = "v", sourcePad = 8),
            candidate(direction = "invalid", sourcePad = 8),
            candidate(probability = Float.NaN, sourcePad = 8),
            candidate(probability = Float.POSITIVE_INFINITY, sourcePad = 8),
        )
        for (second in rejections) {
            val line = line().apply { text = " "; direction = "v" }
            val quad = line.quad
            val score = line.score.toRawBits()
            var calls = 0
            assertFalse(recoverInvertedOcr(line, false, 4, 0.5f) {
                calls++
                if (calls == 1) candidate() else second
            })
            assertEquals(2, calls)
            assertEquals(" ", line.text)
            assertEquals("v", line.direction)
            assertSame(quad, line.quad)
            assertEquals(score, line.score.toRawBits())
        }
    }

    @Test fun differentPaddingRequestsWithTheSameActualSourceQuadAreRejected() = runBlocking {
        val line = line().apply { direction = "v" }
        val first = candidate()
        val second = first.copy(sourceQuad = first.sourceQuad.map { Pt(it.x, it.y) })
        val pads = mutableListOf<Int>()
        assertFalse(recoverInvertedOcr(line, false, 4, 0.5f) { pad ->
            pads += pad
            if (pads.size == 1) first else second
        })
        assertEquals(listOf(4, 8), pads)
        assertEquals("", line.text)
        assertEquals("v", line.direction)
    }

    @Test fun strictConfidenceFloorNeverLowersUserThresholdOrAcceptsNonfiniteValues() {
        assertTrue(acceptsInvertedOcrCandidate(candidate(probability = 0.99f), 0.5f))
        assertFalse(acceptsInvertedOcrCandidate(candidate(probability = 0.989f), 0.5f))
        assertFalse(acceptsInvertedOcrCandidate(candidate(probability = 0.995f), 0.999f))
        assertTrue(acceptsInvertedOcrCandidate(candidate(probability = 0.999f), 0.999f))
        assertFalse(acceptsInvertedOcrCandidate(candidate(), Float.NaN))
        assertFalse(acceptsInvertedOcrCandidate(candidate(), Float.POSITIVE_INFINITY))
        for (probability in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            assertFalse(acceptsInvertedOcrCandidate(candidate(probability = probability), 0.5f))
        }
    }

    @Test fun saturatedPaddingCannotMasqueradeAsTwoIndependentCandidates() = runBlocking {
        assertFalse(recoverInvertedOcr(line(), false, Int.MAX_VALUE, 0.5f) {
            fail("Two identical padding requests are not independent evidence")
            null
        })
        val pads = mutableListOf<Int>()
        assertTrue(recoverInvertedOcr(line(), false, -4, 0.5f) { pad ->
            pads += pad
            candidate(sourcePad = pad)
        })
        assertEquals(listOf(0, 4), pads)
    }

    @Test fun failedSecondCropPreservesOriginalFailureIdentityAndUncommittedLine() = runBlocking {
        val failures = listOf(
            CancellationException("stop"),
            OcrInputTooLong(10000),
            IllegalStateException("native failure"),
            AssertionError("fatal"),
        )
        for (failure in failures) {
            val line = line().apply { direction = "v" }
            var calls = 0
            try {
                recoverInvertedOcr(line, false, 4, 0.5f) {
                    calls++
                    if (calls == 2) throw failure
                    candidate()
                }
                fail("Failures must not be relabelled as empty recognition")
            } catch (actual: Throwable) {
                assertSame(failure, actual)
            }
            assertEquals(2, calls)
            assertEquals("", line.text)
            assertEquals("v", line.direction)
        }
    }

    @Test fun cancellationAfterSecondPredictionPreventsCommit() = runBlocking {
        val line = line()
        var calls = 0
        val work = async {
            recoverInvertedOcr(line, false, 4, 0.5f) {
                calls++
                if (calls == 2) currentCoroutineContext().cancel()
                candidate(sourcePad = calls * 4)
            }
        }
        try {
            work.await()
            fail("Cancellation must be checked before commit")
        } catch (_: CancellationException) {
            assertEquals(2, calls)
            assertEquals("", line.text)
        }
    }

    private fun candidate(
        text: String = "NEUTRAL",
        direction: String = "h",
        probability: Float = 0.999f,
        sourcePad: Int = 4,
    ) = OcrPolarityCandidate(
        text, direction, probability,
        listOf(Pt(sourcePad.toFloat(), 0f), Pt(50f, 0f), Pt(50f, 20f), Pt(0f, 20f)),
    )

    private fun line() = TextLine(listOf(Pt(0f, 0f), Pt(50f, 0f), Pt(50f, 20f), Pt(0f, 20f)), 1f)
}
