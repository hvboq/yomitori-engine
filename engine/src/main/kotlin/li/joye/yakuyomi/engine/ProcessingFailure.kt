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

private val JAPANESE_TARGET_LANG =
    Regex("""^(?:japanese|日本語|일본어|ja(?:[-_][a-z0-9]+)*|jp|jpn)(?:$|\s|\(|（)""", RegexOption.IGNORE_CASE)

private val LEFTOVER_KANA_MARK = Regex(
    """(?<![\u3040-\u30FF\u3400-\u9FFF])[ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ]+[\u3040-\u30FF]?(?![\u3040-\u30FF])""",
)

internal fun isJapaneseTargetLanguage(targetLangName: String?): Boolean =
    targetLangName?.trim()?.let { JAPANESE_TARGET_LANG.containsMatchIn(it) } == true

/**
 * Drops a source kana sound mark left in a non-Japanese reply (e.g. `"못 참겠어…っ"`, `"done…っと"`):
 * a kana run opening on a small kana with at most one trailing kana, not next to other kana or kanji;
 * longer kana runs and counters (`3ヶ月`, `霞ヶ関`) stay intact.
 */
internal fun dropLeftoverKanaMarks(text: String): String {
    var hasKana = false
    for (i in 0 until text.length) {
        if (text[i].code in 0x3040..0x30FF) {
            hasKana = true
            break
        }
    }
    if (!hasKana) return text
    return LEFTOVER_KANA_MARK.replace(text, "")
}

/**
 * Display-time kana mark cleanup for rendered translations: strips leftover sound marks only when
 * the reply is in a non-Japanese script (Hangul/Cyrillic/etc., or Latin-dominant without kanji),
 * preserving Japanese quotes (`「すごい」`) and Japanese replies (`LINEは3ヶ月`, `OKっす！`).
 */
internal fun dropLeftoverKanaMarksForDisplay(text: String): String {
    var hasKana = false
    for (i in 0 until text.length) {
        if (text[i].code in 0x3040..0x30FF) {
            hasKana = true
            break
        }
    }
    if (!hasKana) return text
    var latin = 0
    var kana = 0
    var other = false
    var kanji = false
    var idx = 0
    while (idx < text.length) {
        val cp = text.codePointAt(idx)
        idx += Character.charCount(cp)
        if (!Character.isAlphabetic(cp)) continue
        when {
            cp in 0x3040..0x30FF || cp in 0xFF66..0xFF9D -> kana++
            cp == 0x3005 || cp == 0x3007 || cp in 0x3400..0x9FFF || cp in 0xF900..0xFAFF || cp in 0x20000..0x3FFFF -> kanji = true
            cp < 0x250 || cp in 0x1E00..0x1EFF || cp in 0xFF21..0xFF3A || cp in 0xFF41..0xFF5A -> latin++
            else -> other = true
        }
    }
    if (!other && (kanji || latin < 3 * kana)) return text
    val stripped = dropLeftoverKanaMarks(text)
    return if (stripped.hasTranslationContent()) stripped else text
}

/** Applies display-time kana mark cleanup unless the configured target language is Japanese. */
internal fun displayTextForRender(translatedText: String, targetLangName: String?): String =
    if (isJapaneseTargetLanguage(targetLangName)) {
        translatedText
    } else {
        dropLeftoverKanaMarksForDisplay(translatedText)
    }

/** Strips stray trailing `</code>`, `(※...)` notes, dangling `<`, and leftover kana marks on non-Japanese replies. */
internal fun sanitizeModelTranslationArtifacts(
    source: String,
    target: String,
    targetLangName: String? = null,
): String {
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
        if (out == before) return@repeat
    }
    if (targetLangName != null && !isJapaneseTargetLanguage(targetLangName)) {
        val stripped = dropLeftoverKanaMarks(out).trimArtifactSpaces()
        if (stripped.hasTranslationContent()) {
            out = stripped
        }
    }
    return out
}

/** The callback is deliberately outside protocol attribution: its own exceptions are not HTTP errors. */
internal fun parseClassifiedTranslations(
    raw: String,
    count: Int,
    postProcess: ((String) -> String)?,
): List<String> = parseClassifiedTranslations(raw, count, postProcess, sources = null, targetLangName = null)

internal fun parseClassifiedTranslations(
    raw: String,
    count: Int,
    postProcess: ((String) -> String)? = null,
    sources: List<String>?,
    targetLangName: String? = null,
): List<String> {
    require(sources == null || sources.size == count) {
        "Expected $count source texts, received ${sources?.size}"
    }
    val translations = withInvalidTranslationResponse { TranslationResponseParser.parse(raw, count) }
    return translations.mapIndexed { index, translation ->
        val sanitized = if (sources != null) {
            sanitizeModelTranslationArtifacts(sources[index], translation, targetLangName)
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
