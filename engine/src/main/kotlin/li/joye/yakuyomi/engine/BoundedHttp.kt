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

/** Carries only a status and a derived retry hint, never a server-reflected credential or prompt. */
internal class HttpStatusFailure(val status: Int, val thinkingRejected: Boolean) :
    IOException("HTTP $status")

internal class ResponseTooLarge : IllegalArgumentException("HTTP response exceeds 1 MiB")

internal fun safeHttpError(error: Throwable): String = when (error) {
    is HttpStatusFailure -> "HTTP ${error.status}"
    is ResponseTooLarge -> "HTTP response exceeds 1 MiB"
    else -> error.javaClass.simpleName
}

internal const val MAX_HTTP_RESPONSE_BYTES = 1024L * 1024L

/** Retry a transient gateway/service response once; do not repeat OCR or retry ambiguous transport failures. */
internal suspend fun <T> retryTransientTranslationRequest(request: suspend () -> T): T {
    try {
        return request()
    } catch (error: HttpStatusFailure) {
        if (error.status !in setOf(502, 503, 504)) throw error
        delay(1000)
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
    val body = response.body
    if (body.contentLength() > MAX_HTTP_RESPONSE_BYTES) throw ResponseTooLarge()
    val buffer = Buffer()
    val source = body.source()
    while (true) {
        val read = source.read(buffer, minOf(8192L, MAX_HTTP_RESPONSE_BYTES + 1 - buffer.size))
        if (read == -1L) break
        if (buffer.size > MAX_HTTP_RESPONSE_BYTES) throw ResponseTooLarge()
    }
    val text = buffer.readString(body.contentType()?.charset(Charsets.UTF_8) ?: Charsets.UTF_8)
    if (!response.isSuccessful) {
        throw HttpStatusFailure(
            response.code,
            LlmTranslator.isThinkingParamRejection("HTTP ${response.code} ${text.take(300)}"),
        )
    }
    return text
}
