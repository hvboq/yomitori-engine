package li.joye.yakuyomi.engine

import java.text.Normalizer
import java.util.Collections
import java.util.Locale

class GlossaryValidationException(
    val field: String,
    val reason: String,
    val row: Int? = null,
    val previousRow: Int? = null,
) : IllegalArgumentException("Invalid glossary $field ($reason)")

private fun canonical(value: String, field: String, limit: Int, required: Boolean): String {
    fun reject(reason: String): Nothing = throw GlossaryValidationException(field, reason)
    if (value.length > 4096) reject("limit")
    val stripped = buildString {
        var i = 0
        while (i < value.length) {
            val c = value.codePointAt(i)
            if (c in 0xd800..0xdfff) reject("encoding")
            i += Character.charCount(c)
            if ((c in 0..31 && c != 9 && c != 10 && c != 13) || c in 0x7f..0x9f || c == 0xfeff ||
                c == 0x061c || c == 0x200e || c == 0x200f || c in 0x202a..0x202e || c in 0x2066..0x2069
            ) {
                continue
            }
            appendCodePoint(c)
        }
    }
    var substantive = false
    val result = buildString {
        var space = false
        val normalized = Normalizer.normalize(stripped, Normalizer.Form.NFC)
        var i = 0
        while (i < normalized.length) {
            val c = normalized.codePointAt(i)
            i += Character.charCount(c)
            if (Character.isSpaceChar(c) || Character.isWhitespace(c)) {
                space = isNotEmpty()
            } else {
                if (space) append(' ')
                space = false
                appendCodePoint(c)
                when (Character.getType(c)) {
                    Character.CONTROL.toInt(), Character.FORMAT.toInt(),
                    Character.UNASSIGNED.toInt(), Character.SURROGATE.toInt(),
                    -> Unit
                    else -> substantive = true
                }
            }
        }
    }
    if (!substantive) return if (required) reject("required") else ""
    if (result.codePointCount(0, result.length) > limit) reject("limit")
    return result
}

class GlossaryEntry(source: String, target: String, note: String = "") {
    val source = canonical(source, "source", 64, true)
    val target = canonical(target, "target", 96, true)
    val note = canonical(note, "note", 96, false)
    val sourceKey: String = Normalizer.normalize(this.source.lowercase(Locale.ROOT), Normalizer.Form.NFC)
    internal val json = """{"source":${TranslationPrompt.quote(
        this.source,
    )},"target":${TranslationPrompt.quote(this.target)},"note":${TranslationPrompt.quote(this.note)}}"""
    val encodedBytes: Int = json.toByteArray(Charsets.UTF_8).size

    override fun equals(other: Any?) = other is GlossaryEntry &&
        source == other.source && target == other.target && note == other.note

    override fun hashCode() = 31 * (31 * source.hashCode() + target.hashCode()) + note.hashCode()
    override fun toString() = "GlossaryEntry"
}

class TranslationPromptOptions(glossary: List<GlossaryEntry> = emptyList(), styleNote: String = "") {
    val glossary: List<GlossaryEntry>
    val styleNote = canonical(styleNote, "style", 512, false)

    init {
        if (glossary.size > MAX_ENTRIES) throw GlossaryValidationException("glossary", "limit")
        val unique = sortedMapOf<String, Pair<Int, GlossaryEntry>>()
        glossary.forEachIndexed { index, entry ->
            val previous = unique.putIfAbsent(entry.sourceKey, index + 1 to entry)
            if (previous != null && previous.second != entry) {
                throw GlossaryValidationException("source", "duplicate", index + 1, previous.first)
            }
        }
        this.glossary = Collections.unmodifiableList(unique.values.map { it.second })
        if (arrayBytes(this.glossary) > MAX_BYTES) throw GlossaryValidationException("glossary", "limit")
    }

    fun isEmpty() = glossary.isEmpty() && styleNote.isEmpty()

    private val cachedWireJson: String by lazy(LazyThreadSafetyMode.PUBLICATION) {
        val terms = this.glossary.joinToString(",", "[", "]") { it.json }
        """{"glossary":$terms,"styleNote":${TranslationPrompt.quote(this.styleNote)}}"""
    }

    internal fun wireJson(): String = cachedWireJson

    override fun equals(other: Any?) = other is TranslationPromptOptions &&
        glossary == other.glossary && styleNote == other.styleNote

    override fun hashCode() = 31 * glossary.hashCode() + styleNote.hashCode()
    override fun toString() = "TranslationPromptOptions(entries=${glossary.size}, style=${styleNote.isNotEmpty()})"

    companion object {
        const val MAX_ENTRIES = 100
        const val MAX_BYTES = 16384
        val EMPTY = TranslationPromptOptions()
        fun arrayBytes(entries: List<GlossaryEntry>) =
            2 + (entries.size - 1).coerceAtLeast(0) + entries.sumOf { it.encodedBytes }
    }
}
