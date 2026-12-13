package li.joye.yakuyomi.engine

/**
 * 翻譯器介面（CLAUDE.md §5 Translator）。
 * translate(queries) → 對應筆數的譯文；失敗的項回傳原文（§11 不變式：永不比原文更糟）。
 */
interface Translator {
    /** Context of this translator's actual prompt and postprocessing, without transport secrets. */
    val translationContext: TranslationContext? get() = null

    suspend fun translate(queries: List<String>): List<String>
}

interface PromptOptionsTranslator : Translator {
    fun contextForOptions(options: TranslationPromptOptions): TranslationContext?
    suspend fun translateWithOptions(queries: List<String>, options: TranslationPromptOptions): List<String>
}
