@file:JvmName("PromptOptionsCalls")

package li.joye.yakuyomi.engine.promptoptions

import android.graphics.Bitmap
import li.joye.yakuyomi.engine.LlmTranslator
import li.joye.yakuyomi.engine.PageAnalysis
import li.joye.yakuyomi.engine.PageResult
import li.joye.yakuyomi.engine.PromptOptionsTranslationEngine
import li.joye.yakuyomi.engine.PromptOptionsTranslator
import li.joye.yakuyomi.engine.TranslationContext
import li.joye.yakuyomi.engine.TranslationEngine
import li.joye.yakuyomi.engine.TranslationPromptOptions
import li.joye.yakuyomi.engine.Translator
import li.joye.yakuyomi.engine.TranslatorConfig

internal const val UNSUPPORTED = "Translation preferences unavailable"

fun TranslationContext.Companion.fromTranslator(
    config: TranslatorConfig,
    options: TranslationPromptOptions,
): TranslationContext =
    if (options.isEmpty()) fromTranslator(config) else fromOptions(config, options)

private inline fun knownContext(read: () -> TranslationContext?): TranslationContext? = try {
    read()
} catch (cancelled: java.util.concurrent.CancellationException) {
    throw cancelled
} catch (_: Exception) {
    null
}

fun Translator.translationContext(options: TranslationPromptOptions): TranslationContext? =
    if (options.isEmpty()) {
        translationContext
    } else {
        knownContext {
            (this as? PromptOptionsTranslator)?.contextForOptions(options)
        }
    }

fun TranslationEngine.translationContext(options: TranslationPromptOptions): TranslationContext? =
    if (options.isEmpty()) {
        translationContext
    } else {
        knownContext {
            (this as? PromptOptionsTranslationEngine)?.contextForOptions(options)
        }
    }

suspend fun Translator.translate(queries: List<String>, options: TranslationPromptOptions): List<String> {
    if (options.isEmpty()) return translate(queries)
    check(this is PromptOptionsTranslator && translationContext(options) != null) { UNSUPPORTED }
    return translateWithOptions(queries, options)
}

suspend fun LlmTranslator.translateDetailed(queries: List<String>, options: TranslationPromptOptions) =
    if (options.isEmpty()) translateDetailed(queries) else translateDetailedWithOptions(queries, options)

suspend fun TranslationEngine.translatePage(page: Bitmap, options: TranslationPromptOptions): PageResult {
    if (options.isEmpty()) return translatePage(page)
    if (this !is PromptOptionsTranslationEngine ||
        translationContext(options) == null
    ) {
        return PageResult.Failed(UNSUPPORTED)
    }
    return translatePageWithOptions(page, options)
}

suspend fun TranslationEngine.resumePage(
    original: Bitmap,
    analysis: PageAnalysis,
    options: TranslationPromptOptions,
): PageResult {
    if (options.isEmpty()) return resumePage(original, analysis)
    if (this !is PromptOptionsTranslationEngine ||
        translationContext(options) == null
    ) {
        return PageResult.Failed(UNSUPPORTED)
    }
    return resumePageWithOptions(original, analysis, options)
}
