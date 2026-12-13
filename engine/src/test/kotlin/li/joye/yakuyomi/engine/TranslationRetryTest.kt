package li.joye.yakuyomi.engine

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test
import java.io.IOException

class TranslationRetryTest {
    @Test fun transientGatewayResponseRetriesTheSameRequestOnce() = runBlocking {
        for (status in listOf(502, 503, 504)) {
            var attempts = 0
            val result = retryTransientTranslationRequest {
                attempts++
                if (attempts == 1) throw HttpStatusFailure(status, false)
                "translated page"
            }
            assertEquals("translated page", result)
            assertEquals(2, attempts)
        }
    }

    @Test fun persistentGatewayFailureStopsAfterOneRetry() {
        var attempts = 0
        val error = assertThrows(HttpStatusFailure::class.java) {
            runBlocking {
                retryTransientTranslationRequest {
                    attempts++
                    throw HttpStatusFailure(502, false)
                }
            }
        }
        assertEquals(502, error.status)
        assertEquals(2, attempts)
    }

    @Test fun authenticationRateLimitAndOtherHttpErrorsAreNotRetried() {
        for (status in listOf(400, 401, 403, 404, 408, 429, 500)) {
            var attempts = 0
            assertThrows(HttpStatusFailure::class.java) {
                runBlocking {
                    retryTransientTranslationRequest {
                        attempts++
                        throw HttpStatusFailure(status, false)
                    }
                }
            }
            assertEquals(1, attempts)
        }
    }

    @Test fun ambiguousIoAndInvalidResponsesAreNotRetried() {
        for (failure in listOf(IOException("transport"), IllegalArgumentException("response"))) {
            var attempts = 0
            val actual = assertThrows(Exception::class.java) {
                runBlocking {
                    retryTransientTranslationRequest {
                        attempts++
                        throw failure
                    }
                }
            }
            assertSame(failure, actual)
            assertEquals(1, attempts)
        }
    }

    @Test fun outputLimitAndOtherClassifiedResponseFailuresAreNotRetried() {
        for ((finish, expectedKind) in listOf(
            "length" to FailureKind.OUTPUT_LIMIT,
            "content_filter" to FailureKind.INVALID_RESPONSE,
        )) {
            val failure = assertThrows(ClassifiedTranslationFailure::class.java) {
                requireCompleteTranslationResponse(finish)
            }
            var attempts = 0
            val actual = assertThrows(ClassifiedTranslationFailure::class.java) {
                runBlocking {
                    withTranslationRequestFailure {
                        retryTransientTranslationRequest {
                            attempts++
                            withInvalidTranslationResponse { throw failure }
                        }
                    }
                }
            }
            assertSame(failure, actual)
            assertEquals(expectedKind, actual.failure.kind)
            assertEquals(1, attempts)
        }
    }

    @Test fun aWaitOverTenSecondsReturnsTheOriginalStatusWithoutRetrying() {
        val unavailable = HttpStatusFailure(503, false, 10_001)
        var attempts = 0
        val actual = assertThrows(HttpStatusFailure::class.java) {
            runBlocking {
                retryTransientTranslationRequest {
                    attempts++
                    throw unavailable
                }
            }
        }
        assertSame(unavailable, actual)
        assertEquals(1, attempts)
    }

    @Test fun cancellationDuringBackoffPreventsAnotherRequest() = runBlocking {
        var attempts = 0
        val job = launch(start = CoroutineStart.UNDISPATCHED) {
            retryTransientTranslationRequest {
                attempts++
                throw HttpStatusFailure(503, false, 10_000L)
            }
        }
        job.cancelAndJoin()
        assertEquals(1, attempts)
    }
}
