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

    @Test fun diagnostic48CapacityFallbackPreservesEveryLegacyValidWidthWithoutInspectingGeometry() = runBlocking {
        val policy = HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC
        assertEquals(48, horizontalOcrRightMargin(1, policy))
        assertEquals(48, horizontalOcrRightMargin(8151, policy))
        val candidateCalls = mutableListOf<Int>()
        val candidate = inferHorizontalOcrContext(policy, 8151, {
            candidateCalls += it
            "境界" to 0.9f
        }, { fail("A non-full-stop result must not inspect geometry"); false })
        assertEquals(48, candidate.rightMargin)
        assertEquals(listOf(48), candidateCalls)
        for (width in 8152..8183) {
            assertEquals(16, horizontalOcrRightMargin(width, policy))
            val calls = mutableListOf<Int>()
            val legacy = "幅境界。" to 0.9f
            val actual = inferHorizontalOcrContext(policy, width, {
                calls += it
                legacy
            }, { fail("Capacity fallback must not inspect geometry or start another forward"); false })
            assertSame(legacy, actual.result)
            assertEquals(16, actual.rightMargin)
            assertEquals(listOf(16), calls)
        }
    }

    @Test fun diagnostic48OrdinaryFullStopUsesOneCandidateForward() = runBlocking {
        val candidate = "本文。" to 0.81f
        val calls = mutableListOf<Int>()
        var geometryCalls = 0
        val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC, 150, {
            calls += it
            candidate
        }, { geometryCalls++; false })
        assertSame(candidate, actual.result)
        assertEquals(48, actual.rightMargin)
        assertEquals(listOf(48), calls)
        assertEquals(1, geometryCalls)
    }

    @Test fun diagnostic48StemGuardSelectsExactlyOneWholeLegacyResultIncludingBlankOrFullStop() = runBlocking {
        for (legacy in listOf("別の本文♪" to 0.51f, "" to 0f, "別の本文。" to 0.6f)) {
            val candidate = "候補の本文。" to 0.99999f
            val calls = mutableListOf<Int>()
            var geometryCalls = 0
            val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC, 150, {
                calls += it
                if (it == 48) candidate else legacy
            }, { geometryCalls++; true })
            assertSame(legacy, actual.result)
            assertEquals(16, actual.rightMargin)
            assertEquals(listOf(48, 16), calls)
            assertEquals(1, geometryCalls)
        }
    }

    @Test fun diagnostic48PreservesNonTerminalModelTextWithoutInspectingGeometry() = runBlocking {
        for (text in listOf("", "これは", "ことば", "らっぱ", "末尾、", "歌♪", "音楽♫", "「本文。」")) {
            val prediction = text to 0.7f
            val calls = mutableListOf<Int>()
            val actual = inferHorizontalOcrContext(HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC, 150, {
                calls += it
                prediction
            }, { fail("Only a terminal full stop may inspect the unchanged stem guard"); false })
            assertSame(prediction, actual.result)
            assertEquals(48, actual.rightMargin)
            assertEquals(listOf(48), calls)
        }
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
        for (policy in guardedPolicies) {
            val primaryMargin = horizontalOcrRightMargin(150, policy)
            val failures = listOf(IllegalStateException("native"), OcrInputTooLong(9999), CancellationException("stop"))
            for (failure in failures) {
                for (failingMargin in listOf(primaryMargin, 16)) {
                    val calls = mutableListOf<Int>()
                    val actual = runCatching {
                        inferHorizontalOcrContext(policy, 150, {
                            calls += it
                            if (it == failingMargin) throw failure
                            "本文。" to 0.9f
                        }, { true })
                    }.exceptionOrNull()
                    assertSame(failure, actual)
                    assertEquals(if (failingMargin == 16) listOf(primaryMargin, 16) else listOf(primaryMargin), calls)
                }
            }
        }
    }

    @Test fun cancellationDuringGeometryPreventsTheLegacyForward() {
        for (policy in guardedPolicies) {
            val calls = mutableListOf<Int>()
            val cancellation = CancellationException("cancel geometry")
            val error = runCatching {
                runBlocking {
                    val job = currentCoroutineContext()[Job]!!
                    inferHorizontalOcrContext(policy, 150, {
                        calls += it
                        "本文。" to 0.9f
                    }, { job.cancel(cancellation); true })
                }
            }.exceptionOrNull()
            assertSame(cancellation, error)
            assertEquals(listOf(horizontalOcrRightMargin(150, policy)), calls)
        }
    }

    @Test fun aGeometryFailurePropagatesInsteadOfSelectingAnUnverifiedPrediction() = runBlocking {
        for (policy in guardedPolicies) {
            for (failure in listOf(IllegalStateException("pixel reader"), CancellationException("cancel geometry"))) {
                val calls = mutableListOf<Int>()
                val error = runCatching {
                    inferHorizontalOcrContext(policy, 150, {
                        calls += it
                        "本文。" to 0.9f
                    }, { throw failure })
                }.exceptionOrNull()
                assertSame(failure, error)
                assertEquals(listOf(horizontalOcrRightMargin(150, policy)), calls)
            }
        }
    }

    private val guardedPolicies = listOf(
        HorizontalOcrContextPolicy.GUARDED_32,
        HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC,
    )
}
