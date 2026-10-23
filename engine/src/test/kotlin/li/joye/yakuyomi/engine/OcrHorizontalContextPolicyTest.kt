package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.fail
import org.junit.Test

class OcrHorizontalContextPolicyTest {
    @Test fun explicitLegacyKeepsItsPredictionAndDoesNotInspectStemGeometry() = runBlocking {
        val config = OcrConfig(horizontalContextPolicy = HorizontalOcrContextPolicy.LEGACY_16)
        val calls = mutableListOf<Int>()
        val original = "原文ば。" to 0.99f
        val actual = inferHorizontalOcrContext(config.horizontalContextPolicy, 150, {
            calls += it
            original
        }, { fail("Legacy policy must not acquire a new geometry gate"); false })
        assertSame(original, actual.result)
        assertEquals(16, actual.rightMargin)
        assertEquals(listOf(16), calls)
    }

    @Test fun productionDefaultsSelectGuarded32IncludingItsBoundedFallbacks() = runBlocking {
        val policy = OcrConfig().horizontalContextPolicy
        assertEquals(HorizontalOcrContextPolicy.GUARDED_32, policy)
        assertEquals(policy, EngineConfig().ocr.horizontalContextPolicy)
        val candidate = "本文。" to 0.99f
        val legacy = "本文♪" to 0.8f
        for ((width, ambiguous, expectedMargins) in listOf(
            Triple(150, false, listOf(32)),
            Triple(150, true, listOf(32, 16)),
            Triple(8183, true, listOf(16)),
        )) {
            val calls = mutableListOf<Int>()
            var geometryCalls = 0
            val actual = inferHorizontalOcrContext(policy, width, {
                calls += it
                if (it == 32) candidate else legacy
            }, { geometryCalls++; ambiguous })
            assertEquals(expectedMargins, calls)
            assertSame(if (expectedMargins.last() == 32) candidate else legacy, actual.result)
            assertEquals(expectedMargins.last(), actual.rightMargin)
            assertEquals(if (width == 8183) 0 else 1, geometryCalls)
        }
    }

    @Test fun ordinaryFullStopsUseCandidateWithoutAnExtraForward() = runBlocking {
        val calls = mutableListOf<Int>()
        val candidate = "句点。" to 0.8f
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
            calls += it
            candidate
        }, { false })
        assertSame(candidate, actual.result)
        assertEquals(32, actual.rightMargin)
        assertEquals(listOf(32), calls)
    }

    @Test fun stemmedRingSelectsOneWholeLegacyPredictionWithoutChangingCharacters() = runBlocking {
        val calls = mutableListOf<Int>()
        val legacy = "別の本文♪" to 0.51f
        val candidate = "候補の本文。" to 0.99999f
        var geometryCalls = 0
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
            calls += it
            if (it == 32) candidate else legacy
        }, { geometryCalls++; true })
        assertSame(legacy, actual.result)
        assertEquals(16, actual.rightMargin)
        assertEquals(listOf(32, 16), calls)
        assertEquals(1, geometryCalls)
    }

    @Test fun aFallbackEndingInAFullStopDoesNotStartAnotherFallback() = runBlocking {
        val calls = mutableListOf<Int>()
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
            calls += it
            "同じ本文。" to 0.9f
        }, { true })
        assertEquals("同じ本文。", actual.result.first)
        assertEquals(listOf(32, 16), calls)
    }

    @Test fun kanaCommasNotesAndQuotedTextAreModelResultsWithoutAStemGate() = runBlocking {
        for (text in listOf("これは", "ことば", "らっぱ", "末尾、", "歌♪", "音楽♫", "「本文。」")) {
            val calls = mutableListOf<Int>()
            val prediction = text to 0.7f
            val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
                calls += it
                prediction
            }, { fail("Non-terminal-full-stop output must not be rewritten"); false })
            assertSame(prediction, actual.result)
            assertEquals(listOf(32), calls)
        }
    }

    @Test fun aBlankLegacyFallbackRemainsUnreadInsteadOfKeepingAnUnsupportedPeriod() = runBlocking {
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
            if (it == 32) "本文。" to 0.99f else "" to 0f
        }, { true })
        assertEquals("" to 0f, actual.result)
        assertEquals(16, actual.rightMargin)
    }

    @Test fun candidateOnlyWidthBoundaryUsesLegacyBeforeAnyAllocationOrForward() = runBlocking {
        val maximumInput = (OCR_MAX_TIME_STEPS + 2) * 4 - 1
        val lastCandidate = maximumInput - 32
        assertEquals(32, horizontalOcrRightMargin(lastCandidate, HorizontalOcrContextPolicy.GUARDED_32))
        assertEquals(16, horizontalOcrRightMargin(lastCandidate + 1, HorizontalOcrContextPolicy.GUARDED_32))
        assertEquals(16, horizontalOcrRightMargin(maximumInput - 16, HorizontalOcrContextPolicy.GUARDED_32))
        val calls = mutableListOf<Int>()
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, maximumInput - 16, {
            calls += it
            "幅境界。" to 0.9f
        }, { fail("An already-legacy capacity fallback must not retry16"); false })
        assertEquals(16, actual.rightMargin)
        assertEquals(listOf(16), calls)
    }

    @Test fun widthsTooLargeForLegacyAndInvalidWidthsStillFailBeforeCallingNative() = runBlocking {
        for (policy in HorizontalOcrContextPolicy.entries) {
            for (width in listOf(8184, Int.MAX_VALUE, 0, -1)) {
                var called = false
                val error = runCatching {
                    inferHorizontalOcrContext(policy, width, {
                        called = true
                        "" to 0f
                    }, { false })
                }.exceptionOrNull()
                assertFalse(called)
                assertEquals(true, error is IllegalArgumentException)
            }
        }
    }

    @Test fun nativeCapacityAndCancellationFailuresPropagateFromEitherForward() = runBlocking {
        for (failure in listOf(IllegalStateException("native"), OcrInputTooLong(9999), CancellationException("stop"))) {
            for (failingMargin in listOf(32, 16)) {
                val actual = runCatching {
                    inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
                        if (it == failingMargin) throw failure
                        "本文。" to 0.9f
                    }, { true })
                }.exceptionOrNull()
                assertSame(failure, actual)
            }
        }
    }

    @Test fun cancellationDuringGeometryPreventsTheLegacyForward() {
        val calls = mutableListOf<Int>()
        val cancellation = CancellationException("cancel geometry")
        val error = runCatching {
            runBlocking {
                val job = currentCoroutineContext()[Job]!!
                inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
                    calls += it
                    "本文。" to 0.9f
                }, { job.cancel(cancellation); true })
            }
        }.exceptionOrNull()
        assertSame(cancellation, error)
        assertEquals(listOf(32), calls)
    }

    @Test fun aGeometryFailurePropagatesInsteadOfSelectingAnUnverifiedPrediction() = runBlocking {
        val failure = IllegalStateException("pixel reader")
        val calls = mutableListOf<Int>()
        val error = runCatching {
            inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_32, 150, {
                calls += it
                "本文。" to 0.9f
            }, { throw failure })
        }.exceptionOrNull()
        assertSame(failure, error)
        assertEquals(listOf(32), calls)
    }
}
