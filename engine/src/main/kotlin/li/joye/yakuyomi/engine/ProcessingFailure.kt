package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import java.io.IOException
import java.io.InterruptedIOException
import java.net.SocketException
import java.net.UnknownHostException
import java.nio.charset.CharacterCodingException
import javax.net.ssl.SSLException

/** Safe per-call metadata. It never contains a request, response, credential, or source text. */
data class ProcessingFailure(val stage: ProcessingStage, val kind: FailureKind)

enum class ProcessingStage {
    DETECT, OCR, TRANSLATE, INPAINT, RENDER, UNKNOWN,
}

enum class FailureKind {
    DNS, CONNECTION, TIMEOUT, TLS, AUTH, RATE_LIMIT, HTTP_SERVER, HTTP_REQUEST, INVALID_RESPONSE, UNKNOWN, OUTPUT_LIMIT,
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
    throw ClassifiedTranslationFailure(ProcessingFailure(ProcessingStage.TRANSLATE, requestFailureKind(error)), error)
}

internal fun requestFailureKind(error: Throwable): FailureKind = when (error) {
    is HttpStatusFailure -> when (error.status) {
        401, 403 -> FailureKind.AUTH
        429 -> FailureKind.RATE_LIMIT
        in 500..599 -> FailureKind.HTTP_SERVER
        else -> FailureKind.HTTP_REQUEST
    }
    is ResponseTooLarge, is CharacterCodingException -> FailureKind.INVALID_RESPONSE
    is UnknownHostException -> FailureKind.DNS
    is InterruptedIOException -> FailureKind.TIMEOUT
    is SSLException -> FailureKind.TLS
    is SocketException, is IOException -> FailureKind.CONNECTION
    else -> FailureKind.UNKNOWN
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

/** An omitted finish reason stays compatible; only the structured length reason identifies a limit. */
internal fun requireCompleteTranslationResponse(finish: String) {
    withInvalidTranslationResponse {
        if (finish == "length") {
            throw ClassifiedTranslationFailure(
                ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.OUTPUT_LIMIT),
                IllegalArgumentException("Translation output limit reached"),
            )
        }
        require(finish.isEmpty() || finish == "stop") { "Incomplete completion" }
    }
}

private const val MAX_TRAILING_NOTE_BODY_LENGTH = 160

private fun isArtifactWhitespace(c: Char): Boolean =
    c <= ' ' || Character.isWhitespace(c) || Character.isSpaceChar(c)

private fun String.trimArtifactSpaces(): String {
    var start = 0
    var end = length
    while (start < end && isArtifactWhitespace(this[start])) start++
    while (end > start && isArtifactWhitespace(this[end - 1])) end--
    return if (start == 0 && end == length) this else substring(start, end)
}

private fun findTrailingTranslatorNoteStart(text: String): Int {
    if (text.length < 4) return -1
    val last = text[text.length - 1]
    if (last != ')' && last != '）') return -1
    var open = -1
    var i = text.length - 2
    while (i >= 0) {
        when (text[i]) {
            '(', '（' -> {
                open = i
                break
            }
            ')', '）' -> return -1
        }
        i--
    }
    if (open < 0) return -1
    var p = open + 1
    while (p < text.length - 1 && isArtifactWhitespace(text[p])) p++
    if (p >= text.length - 1 || text[p] != '※') return -1
    val bodyLength = (text.length - 1) - (p + 1)
    if (bodyLength !in 1..MAX_TRAILING_NOTE_BODY_LENGTH) return -1
    return open
}

private fun findTrailingDanglingOpenAngleStart(text: String): Int {
    if (text.length < 2 || text[text.length - 1] != '<') return -1
    var i = text.length - 2
    while (i >= 0 && (text[i] == ' ' || text[i] == '\t' || Character.isSpaceChar(text[i]))) i--
    if (i < 0 || text[i] != '\n') return -1
    return if (i > 0 && text[i - 1] == '\r') i - 1 else i
}

/** Strips stray trailing `</code>`, `(※...)` notes, and dangling newline `<` artifacts absent in source. */
internal fun sanitizeModelTranslationArtifacts(source: String, target: String): String {
    var out = target.trimArtifactSpaces()
    repeat(3) {
        val before = out
        if (!source.contains("</code>", ignoreCase = true) &&
            !out.contains("<code", ignoreCase = true) &&
            out.endsWith("</code>", ignoreCase = true)
        ) {
            out = out.dropLast(7).trimArtifactSpaces()
        }
        if ('<' !in source) {
            val angleStart = findTrailingDanglingOpenAngleStart(out)
            if (angleStart >= 0) {
                val prefix = out.substring(0, angleStart).trimArtifactSpaces()
                if (prefix.hasTranslationContent()) {
                    out = prefix
                }
            }
        }
        if ('※' !in source) {
            val noteStart = findTrailingTranslatorNoteStart(out)
            if (noteStart >= 0) {
                val prefix = out.substring(0, noteStart).trimArtifactSpaces()
                if (prefix.hasTranslationContent()) {
                    out = prefix
                }
            }
        }
        if (out == before) return out
    }
    return out
}

/** The callback is deliberately outside protocol attribution: its own exceptions are not HTTP errors. */
internal fun parseClassifiedTranslations(
    raw: String,
    count: Int,
    postProcess: ((String) -> String)?,
): List<String> = parseClassifiedTranslations(raw, count, postProcess, sources = null)

internal fun parseClassifiedTranslations(
    raw: String,
    count: Int,
    postProcess: ((String) -> String)? = null,
    sources: List<String>?,
): List<String> {
    require(sources == null || sources.size == count) {
        "Expected $count source texts, received ${sources?.size}"
    }
    val translations = withInvalidTranslationResponse { TranslationResponseParser.parse(raw, count) }
    return translations.mapIndexed { index, translation ->
        val sanitized = if (sources != null) {
            sanitizeModelTranslationArtifacts(sources[index], translation)
        } else {
            translation
        }
        withInvalidTranslationResponse {
            require(sanitized.hasTranslationContent()) { "Empty sanitized translation" }
        }
        val processed = postProcess?.invoke(sanitized) ?: sanitized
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
