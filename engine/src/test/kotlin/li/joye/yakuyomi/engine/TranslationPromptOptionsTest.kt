package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertThrows
import org.junit.Test
import java.util.Locale

class TranslationPromptOptionsTest {
    @Test fun canonicalizesWhitespaceControlsAndNfc() {
        val row = GlossaryEntry("e\u200e\u0301", " A \u007f\u0085\u2066 B\n\u00a0 C ", "a\u200db\u200cc")
        assertEquals("é", row.source)
        assertEquals("A B C", row.target)
        assertEquals("a\u200db\u200cc", row.note)
        assertEquals("", TranslationPromptOptions(styleNote = "\u200b\u200d\u2067\ufeff").styleNote)
        assertEquals(row, GlossaryEntry(row.source, row.target, row.note))
    }

    @Test fun localeRootKeysDoNotDependOnTurkishLocale() {
        val original = Locale.getDefault()
        try {
            Locale.setDefault(Locale.forLanguageTag("tr"))
            assertEquals("i", GlossaryEntry("I", "x").sourceKey)
            assertNotEquals(GlossaryEntry("Ａ", "x").sourceKey, GlossaryEntry("A", "x").sourceKey)
        } finally {
            Locale.setDefault(original)
        }
    }

    @Test fun rejectsUnpairedSurrogatesMissingTextAndConflictingKeys() {
        for (value in listOf("\ud800", "X\udfff", "\u200b", "\u0378", " ".repeat(4097))) {
            assertThrows(GlossaryValidationException::class.java) { GlossaryEntry(value, "x") }
        }
        val error = assertThrows(GlossaryValidationException::class.java) {
            TranslationPromptOptions(listOf(GlossaryEntry("Key", "first"), GlossaryEntry("key", "second")))
        }
        assertEquals(1, error.previousRow)
        assertEquals(2, error.row)
    }

    @Test fun countsSupplementaryScalarsAndEscapedUtf8Bytes() {
        val emoji = "😀"
        assertEquals(128, GlossaryEntry(emoji.repeat(64), "t").source.length)
        val rows = mutableListOf<GlossaryEntry>()
        // Fill the actual escaped wire array to a single-byte boundary.
        var remaining = TranslationPromptOptions.MAX_BYTES - 2
        while (remaining > 0) {
            val source = "row" + rows.size
            val comma = if (rows.isEmpty()) 0 else 1
            val overhead = GlossaryEntry(source, "t").encodedBytes + comma
            val payload = minOf(remaining - overhead, 95 * 12)
            require(payload >= 0)
            val supplementary = payload / 12
            val ascii = payload % 12
            val entry = GlossaryEntry(source, "t" + emoji.repeat(supplementary), "x".repeat(ascii))
            rows += entry
            remaining -= entry.encodedBytes + comma
        }
        val options = TranslationPromptOptions(rows)
        assertEquals(16384, TranslationPromptOptions.arrayBytes(options.glossary))
        rows[0] = GlossaryEntry(rows[0].source, rows[0].target, "x")
        assertThrows(GlossaryValidationException::class.java) { TranslationPromptOptions(rows) }
    }

    @Test fun enforces100EntriesAndFieldLimitsAtBothEdges() {
        val row = GlossaryEntry("x".repeat(64), "x".repeat(96), "x".repeat(96))
        assertEquals(1, TranslationPromptOptions(List(100) { row }, "x".repeat(512)).glossary.size)
        for (call in listOf<() -> Unit>(
            { TranslationPromptOptions(List(101) { row }) },
            { TranslationPromptOptions(styleNote = "x".repeat(513)) },
            { GlossaryEntry(row.source + "x", "t") },
            { GlossaryEntry("s", row.target + "x") },
            { GlossaryEntry("s", "t", row.note + "x") },
        )) {
            assertThrows(GlossaryValidationException::class.java) { call() }
        }
    }

    @Test fun inputListCannotChangeAdmittedOptions() {
        val rows = arrayListOf(GlossaryEntry("B", "b"), GlossaryEntry("a", "A"))
        val options = TranslationPromptOptions(rows)
        assertEquals(TranslationPromptOptions(rows.reversed()), options)
        rows.clear()
        assertEquals(listOf("a", "B"), options.glossary.map { it.source })
        assertThrows(UnsupportedOperationException::class.java) { (options.glossary as MutableList).clear() }
    }

    @Test fun toStringAndValidationErrorsExcludeCanaries() {
        val text = "scope-canary"
        val entry = GlossaryEntry(text, text, text)
        assertFalse(text in entry.toString())
        assertFalse(text in TranslationPromptOptions(listOf(entry), text).toString())
        assertFalse(
            text in
                assertThrows(GlossaryValidationException::class.java) {
                    GlossaryEntry(text.repeat(20), text)
                }.toString(),
        )
    }
}
