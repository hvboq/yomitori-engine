package li.joye.yakuyomi.engine

import kotlinx.coroutines.runBlocking
import okhttp3.MediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody
import okio.Buffer
import okio.BufferedSource
import okio.ForwardingSource
import okio.buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException

class LlmModelsFatalErrorTest {

    @Test
    fun listDetailedPropagatesFatalErrorsUnchanged() {
        val fatalErrors = listOf(
            AssertionError("synthetic assertion error"),
            LinkageError("synthetic linkage error"),
        )
        for (expected in fatalErrors) {
            for (source in listOf(ModelSource.OPENAI, ModelSource.GEMINI)) {
                val client = OkHttpClient.Builder()
                    .addInterceptor { chain ->
                        val failingSource = object : ForwardingSource(Buffer()) {
                            override fun read(sink: Buffer, byteCount: Long): Long = throw expected
                        }.buffer()
                        Response.Builder()
                            .request(chain.request())
                            .protocol(Protocol.HTTP_1_1)
                            .code(200)
                            .message("OK")
                            .body(
                                object : ResponseBody() {
                                    override fun contentType(): MediaType? = null
                                    override fun contentLength(): Long = -1L
                                    override fun source(): BufferedSource = failingSource
                                },
                            )
                            .build()
                    }
                    .build()
                try {
                    val actual = assertThrows(Error::class.java) {
                        runBlocking {
                            LlmModels.listDetailed("https://example.test/v1/models", source, "", client)
                        }
                    }
                    assertEquals(expected::class.java, actual::class.java)
                    assertEquals(expected.message, actual.message)
                    assertNull(LlmModels.lastError)
                } finally {
                    client.dispatcher.executorService.shutdownNow()
                    client.connectionPool.evictAll()
                }
            }
        }
    }

    @Test
    fun listDetailedStillHandlesOrdinaryTransportExceptions() {
        val client = OkHttpClient.Builder()
            .addInterceptor { throw IOException("synthetic transport failure") }
            .build()
        try {
            val result = runBlocking {
                LlmModels.listDetailed("https://example.test/v1/models", ModelSource.OPENAI, "", client)
            }
            assertTrue(result.models.isEmpty())
            assertEquals(FailureKind.CONNECTION, result.failure)
        } finally {
            client.dispatcher.executorService.shutdownNow()
            client.connectionPool.evictAll()
        }
    }
}
