package li.joye.yakuyomi.engine

import java.nio.ByteBuffer
import java.security.MessageDigest

/**
 * Secret-free identity of translation meaning, rather than a provider or rendering configuration.
 * Only a SHA-256 digest is retained: endpoint, model and credentials never enter this identity.
 * A null context means an implementation cannot promise compatible saved-target reuse.
 */
data class TranslationContext(val semanticFingerprint: String) {
    init {
        require(semanticFingerprint.matches(Regex("[0-9a-f]{64}"))) { "Invalid translation context fingerprint" }
    }

    companion object {
        /** Hash the actual effective prompt, including accepted few-shot messages and language rules. */
        fun fromTranslator(config: TranslatorConfig): TranslationContext = fingerprint(
            // Bump when request/response ownership or postprocessing semantics change independently
            // of the prompt. Prompt edits themselves automatically change the digest below.
            listOf("page-translation-exact-ids-v1") +
                TranslationPrompt.messages(emptyList(), config).flatMap { listOf(it.role, it.content) },
        )

        /** Recovery crop, probability, precision and concurrency changes preserve previous targets. */
        fun forOcrPolicy(ignoreBubble: Int): TranslationContext = fingerprint(
            listOf("ocr-intentional-filter-v1", ignoreBubble.takeIf { it in 1..50 }?.toString() ?: "0"),
        )

        /** Use actual components, not the potentially different configuration used to assemble them. */
        fun forPipeline(
            translator: TranslationContext?,
            intentionalFilter: TranslationContext?,
            filterText: String?,
        ): TranslationContext? {
            if (translator == null || intentionalFilter == null) return null
            return fingerprint(
                listOf(
                    "pipeline-target-selection-v1",
                    // Fresh original-pixel enclosure can join columns into one complete source.
                    // Old pending IDs/targets must restart from the preserved original in the app.
                    "vertical-balloon-grouping-original-enclosure-v1",
                    translator.semanticFingerprint,
                    intentionalFilter.semanticFingerprint,
                    // TextFilter's blank/numeric/source-equality rules are covered by this version.
                    "text-filter-v1",
                    if (filterText == null) "absent" else "present",
                    filterText.orEmpty(),
                ),
            )
        }

        private fun fingerprint(fields: List<String>): TranslationContext {
            val digest = MessageDigest.getInstance("SHA-256")
            fields.forEach { field ->
                val bytes = field.toByteArray(Charsets.UTF_8)
                digest.update(ByteBuffer.allocate(Int.SIZE_BYTES).putInt(bytes.size).array())
                digest.update(bytes)
            }
            return TranslationContext(digest.digest().joinToString("") { "%02x".format(it) })
        }
    }
}
