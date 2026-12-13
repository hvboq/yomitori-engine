package li.joye.yakuyomi.engine

import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.delay
import okhttp3.Call
import okhttp3.Callback
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okio.Buffer
import java.io.IOException
import java.nio.ByteBuffer
import java.util.concurrent.TimeUnit

/** Carries only a status and a derived retry hint, never a server-reflected credential or prompt. */
internal class HttpStatusFailure(val status: Int, val thinkingRejected: Boolean, val retryAfterMillis: Long = 0) :
    IOException("HTTP $status")

internal class ResponseTooLarge : IllegalArgumentException("HTTP response exceeds 1 MiB")

internal fun safeHttpError(error: Throwable): String = when (error) {
    is HttpStatusFailure -> "HTTP ${error.status}"
    is ResponseTooLarge -> "HTTP response exceeds 1 MiB"
    else -> error.javaClass.simpleName
}

internal const val MAX_HTTP_RESPONSE_BYTES = 1024L * 1024L
private const val ERROR_PREVIEW_BYTES = 2048L
private const val MAX_AUTOMATIC_WAIT_MS = 10_000L

/** OkHttp reads numeric 503 and 408 Retry-After hints as Ints before delivering the response. */
internal fun Response.withBoundedRetryAfter(): Response {
    if (code != 503 && code != 408) return this
    val value = header("Retry-After") ?: return this
    if (value.length < 10 || value.toIntOrNull() != null || !value.all { it in '0'..'9' }) return this
    return newBuilder().header("Retry-After", Int.MAX_VALUE.toString()).build()
}

internal fun Response.withBounded503RetryAfter(): Response = withBoundedRetryAfter()

private fun Response.retryAfterMillis(): Long {
    val value = header("Retry-After") ?: return 0
    if (value.isNotEmpty() && value.all { it in '0'..'9' }) {
        return TimeUnit.SECONDS.toMillis(value.toLongOrNull() ?: Long.MAX_VALUE)
    }
    val date = headers.getDate("Retry-After") ?: return 0
    return (date.time - receivedResponseAtMillis).coerceAtLeast(0)
}

/** Retry a transient gateway/service response once; do not repeat OCR or retry ambiguous transport failures. */
internal suspend fun <T> retryTransientTranslationRequest(request: suspend () -> T): T {
    try {
        return request()
    } catch (error: HttpStatusFailure) {
        if (error.status !in setOf(502, 503, 504) || error.retryAfterMillis > MAX_AUTOMATIC_WAIT_MS) throw error
        delay(maxOf(1000L, error.retryAfterMillis))
        return request()
    }
}

/** Shared transport for translations and model discovery. Cancellation includes body consumption. */
internal suspend fun OkHttpClient.executeBounded(request: Request): String = suspendCancellableCoroutine { continuation ->
    val call = newCall(request)
    continuation.invokeOnCancellation { call.cancel() }
    call.enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            continuation.resumeWith(Result.failure(e))
        }

        override fun onResponse(call: Call, response: Response) {
            continuation.resumeWith(runCatching { response.use(::readBoundedResponse) })
        }
    })
}

internal fun readBoundedResponse(response: Response): String {
    if (!response.isSuccessful) {
        val thinkingRejected = (response.code == 400 || response.code == 422) && try {
            val prefix = response.peekBody(ERROR_PREVIEW_BYTES).string().take(300)
            LlmTranslator.isThinkingParamRejection("HTTP ${response.code} $prefix")
        } catch (_: Exception) {
            false // The status is known even if the optional error detail cannot be read or decoded.
        }
        throw HttpStatusFailure(response.code, thinkingRejected, response.retryAfterMillis())
    }
    val body = response.body
    if (body.contentLength() > MAX_HTTP_RESPONSE_BYTES) throw ResponseTooLarge()
    val buffer = Buffer()
    val source = body.source()
    while (true) {
        val read = source.read(buffer, minOf(8192L, MAX_HTTP_RESPONSE_BYTES + 1 - buffer.size))
        if (read == -1L) break
        if (buffer.size > MAX_HTTP_RESPONSE_BYTES) throw ResponseTooLarge()
    }
    val charset = body.contentType()?.charset(Charsets.UTF_8) ?: Charsets.UTF_8
    return charset.newDecoder().decode(ByteBuffer.wrap(buffer.readByteArray())).toString()
}
