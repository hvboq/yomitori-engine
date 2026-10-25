package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import java.io.IOException
import java.io.InterruptedIOException
import java.net.SocketException
import java.net.UnknownHostException
import javax.net.ssl.SSLException

/** Safe per-call metadata. It never contains a request, response, credential, or source text. */
data class ProcessingFailure(val stage: ProcessingStage, val kind: FailureKind)

enum class ProcessingStage {
    DETECT, OCR, TRANSLATE, INPAINT, RENDER, UNKNOWN,
}

enum class FailureKind {
    DNS, CONNECTION, TIMEOUT, TLS, AUTH, RATE_LIMIT, HTTP_SERVER, HTTP_REQUEST, INVALID_RESPONSE, UNKNOWN,
}

/** Internal attribution is attached only inside a known request or response-validation boundary. */
internal class ClassifiedTranslationFailure(val failure: ProcessingFailure, cause: Exception) :
    Exception(safeHttpError(cause), cause)

internal inline fun <T> withTranslationRequestFailure(block: () -> T): T = try {
    block()
} catch (cancelled: CancellationException) {
    throw cancelled
} catch (classified: ClassifiedTranslationFailure) {
    throw classified
} catch (error: Exception) {
    val kind = when (error) {
        is HttpStatusFailure -> when (error.status) {
            401, 403 -> FailureKind.AUTH
            429 -> FailureKind.RATE_LIMIT
            in 500..599 -> FailureKind.HTTP_SERVER
            else -> FailureKind.HTTP_REQUEST
        }
        is ResponseTooLarge -> FailureKind.INVALID_RESPONSE
        is UnknownHostException -> FailureKind.DNS
        is InterruptedIOException -> FailureKind.TIMEOUT
        is SSLException -> FailureKind.TLS
        is SocketException, is IOException -> FailureKind.CONNECTION
        else -> FailureKind.UNKNOWN
    }
    throw ClassifiedTranslationFailure(ProcessingFailure(ProcessingStage.TRANSLATE, kind), error)
}

internal inline fun <T> withInvalidTranslationResponse(block: () -> T): T = try {
    block()
} catch (cancelled: CancellationException) {
    throw cancelled
} catch (classified: ClassifiedTranslationFailure) {
    throw classified
} catch (error: Exception) {
    throw ClassifiedTranslationFailure(
        ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE),
        error,
    )
}

/** The callback is deliberately outside protocol attribution: its own exceptions are not HTTP errors. */
internal fun parseClassifiedTranslations(
    raw: String,
    count: Int,
    postProcess: ((String) -> String)?,
): List<String> {
    val translations = withInvalidTranslationResponse { TranslationResponseParser.parse(raw, count) }
    return translations.map { translation ->
        val processed = postProcess?.invoke(translation) ?: translation
        withInvalidTranslationResponse {
            require(processed.hasTranslationContent()) { "Empty postprocessed translation" }
        }
        processed
    }
}

internal fun translationFailure(error: Throwable): ProcessingFailure =
    (error as? ClassifiedTranslationFailure)?.failure
        ?: ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.UNKNOWN)

internal fun translationFailureCause(error: Throwable): Throwable =
    if (error is ClassifiedTranslationFailure) requireNotNull(error.cause) else error

/** [stage] is pipeline-owned state, never a parsed provider or exception message. */
internal fun pipelineFailure(stage: String, error: Throwable): ProcessingFailure =
    (error as? ClassifiedTranslationFailure)?.failure?.takeIf { stage == "translate" } ?: ProcessingFailure(
        when (stage) {
            "detect" -> ProcessingStage.DETECT
            "ocr" -> ProcessingStage.OCR
            "translate" -> ProcessingStage.TRANSLATE
            "inpaint" -> ProcessingStage.INPAINT
            "render" -> ProcessingStage.RENDER
            else -> ProcessingStage.UNKNOWN
        },
        FailureKind.UNKNOWN,
    )
