package li.joye.yakuyomi.engine

import okhttp3.MediaType
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody
import okio.Buffer
import okio.BufferedSource
import okio.ForwardingSource
import okio.buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.time.Instant

class BoundedHttpTest {
    private fun response(
        text: String, code: Int = 200, knownLength: Boolean = true,
        onRead: ((Long) -> Unit)? = null,
    ): Response {
        val buffer = Buffer().writeUtf8(text)
        val length = buffer.size
        val source = if (onRead == null) buffer else object : ForwardingSource(buffer) {
            override fun read(sink: Buffer, byteCount: Long): Long =
                super.read(sink, byteCount).also { if (it > 0) onRead(it) }
        }.buffer()
        return Response.Builder().request(Request.Builder().url("https://example.test/models").build())
            .protocol(Protocol.HTTP_1_1).code(code).message("fixture")
            .body(object : ResponseBody() {
                override fun contentType(): MediaType? = null
                override fun contentLength() = if (knownLength) length else -1L
                override fun source(): BufferedSource = source
            }).build()
    }

    @Test fun acceptsExactLimitAndRejectsOversizedFixedAndChunkedBodies() {
        val exact = "a".repeat(MAX_HTTP_RESPONSE_BYTES.toInt())
        response(exact).use { assertEquals(exact, readBoundedResponse(it)) }
        listOf(true, false).forEach { known ->
            response(exact + "a", knownLength = known).use { response ->
                assertThrows(IllegalArgumentException::class.java) { readBoundedResponse(response) }
            }
        }
    }

    @Test fun httpErrorRetainsRetryHintWithoutReflectedCredentials() {
        response("reasoning unsupported; secret-api-key", 400).use { response ->
            val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(response) }
            assertTrue(error.thinkingRejected)
            assertEquals("HTTP 400", safeHttpError(error))
            assertFalse(error.toString().contains("secret"))
        }
    }

    @Test fun retryAfterAcceptsDelaySecondsAndHttpDatesRelativeToReceipt() {
        val received = Instant.parse("1994-11-06T08:49:37.250Z").toEpochMilli()
        val cases = mapOf(
            "0002" to 2000L,
            "0" to 0L,
            "120" to 120_000L,
            "Sun, 06 Nov 1994 08:49:40 GMT" to 2750L,
            "Sun, 06 Nov 1994 08:49:30 GMT" to 0L,
            "later" to 0L,
            "-2" to 0L,
        )
        for ((header, expected) in cases) {
            response("", 503).newBuilder().header("Retry-After", header)
                .receivedResponseAtMillis(received).build().use {
                    val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(it) }
                    assertEquals(header, expected, error.retryAfterMillis)
                }
        }
    }

    @Test fun anOutOfRangeDelayRemainsBeyondTheAutomaticWaitBudget() {
        val beyondInt = Int.MAX_VALUE.toLong() + 1
        for (code in listOf(503, 408)) {
            response("", code).newBuilder().header("Retry-After", beyondInt.toString()).build().use { original ->
                val normalized = original.withBoundedRetryAfter()
                assertEquals(Int.MAX_VALUE.toString(), normalized.header("Retry-After"))
                val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(normalized) }
                assertEquals(code, error.status)
                assertEquals(Int.MAX_VALUE.toLong() * 1000, error.retryAfterMillis)
            }
        }
    }

    @Test fun modelDiscoveryDoesNotCrashDispatcherOnOversizedRetryAfter() {
        val uncaught = java.util.concurrent.CopyOnWriteArrayList<Throwable>()
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { _, error -> uncaught += error }
        try {
            for ((code, expectedKind) in listOf(503 to FailureKind.HTTP_SERVER, 408 to FailureKind.HTTP_REQUEST)) {
                java.net.ServerSocket(0).use { server ->
                    val worker = Thread {
                        runCatching {
                            server.accept().use { socket ->
                                val reader = socket.getInputStream().bufferedReader()
                                while (!reader.readLine().isNullOrEmpty()) { }
                                val payload = "HTTP/1.1 $code Fixture\r\nRetry-After: 9999999999\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                socket.getOutputStream().write(payload.toByteArray(Charsets.US_ASCII))
                                socket.getOutputStream().flush()
                            }
                        }
                    }.apply { start() }
                    val result = kotlinx.coroutines.runBlocking {
                        LlmModels.listDetailed("http://127.0.0.1:${server.localPort}/v1/models", ModelSource.OPENAI, "")
                    }
                    worker.join(5_000)
                    assertEquals(expectedKind, result.failure)
                    assertTrue(result.models.isEmpty())
                }
            }
            assertTrue("Unexpected uncaught dispatcher exception: $uncaught", uncaught.isEmpty())
        } finally {
            Thread.setDefaultUncaughtExceptionHandler(previous)
        }
    }

    @Test fun statusOnlyErrorsNeverReadTheBody() {
        for (code in listOf(302, 401, 429, 502, 503, 504)) {
            val body = object : ResponseBody() {
                override fun contentType(): MediaType? = null
                override fun contentLength() = -1L
                override fun source(): BufferedSource = error("HTTP $code should not read its body")
            }
            val response = response("").newBuilder().code(code).body(body).build()
            val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(response) }
            assertEquals(code, error.status)
            assertFalse(error.thinkingRejected)
        }
    }

    @Test fun oversizedBadRequestOnlyUsesTheLeadingReasoningHint() {
        val padding = "x".repeat(MAX_HTTP_RESPONSE_BYTES.toInt())
        for (knownLength in listOf(true, false)) {
            val early = "가".repeat(270) + " reasoning unsupported " + padding
            val late = " ".repeat(300) + "reasoning unsupported " + padding
            for ((text, hasHint) in listOf(early to true, late to false)) {
                var read = 0L
                response(text, 400, knownLength) { read += it }.use {
                    val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(it) }
                    assertEquals(400, error.status)
                    assertEquals(hasHint, error.thinkingRejected)
                    assertTrue("Only a buffered prefix should be consumed, read $read bytes", read in 1..8192L)
                }
            }
        }
    }

    @Test fun unreadableBadRequestDetailKeepsStatusWithoutInventingARetryHint() {
        val source = object : ForwardingSource(Buffer()) {
            override fun read(sink: Buffer, byteCount: Long): Long = throw IOException("fixture body unavailable")
        }.buffer()
        val body = object : ResponseBody() {
            override fun contentType(): MediaType? = null
            override fun contentLength() = -1L
            override fun source() = source
        }
        response("").newBuilder().code(400).body(body).build().use {
            val error = assertThrows(HttpStatusFailure::class.java) { readBoundedResponse(it) }
            assertEquals("HTTP 400", safeHttpError(error))
            assertFalse(error.thinkingRejected)
        }
    }

    @Test fun parserAndUrlExceptionDetailsAreNotExposed() {
        assertEquals("IllegalArgumentException", safeHttpError(IllegalArgumentException("secret-api-key")))
    }
}
