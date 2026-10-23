package li.joye.yakuyomi.engine

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TranslationTextTest {
    @Test fun rejectsWhitespaceControlsAndFormattingWithoutContent() {
        for (text in listOf(
            "", " \t\r\n", "\u00A0\u1680\u2000\u2003\u2028\u2029\u202F\u205F\u3000",
            "\u0000\u0001\u0007\u007F\u0085", "\u200B\uFEFF\u200C\u200D\u2060\u00AD",
            "\u061C\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069",
            " \t\u0000\u00A0\u200B\uFEFF\u200D\u202E\n",
        )) {
            assertFalse("Code points ${text.toCharArray().map { it.code }}", text.hasTranslationContent())
        }
    }

    @Test fun classifiesSupplementaryFormatCodePointsWithoutTreatingSurrogateHalvesAsContent() {
        val languageTag = String(Character.toChars(0xE0001))
        val tagSpace = String(Character.toChars(0xE0020))
        assertFalse(languageTag.hasTranslationContent())
        assertFalse("\u200B$languageTag$tagSpace\uFEFF ".hasTranslationContent())
        assertTrue("$languageTag 번역 $tagSpace".hasTranslationContent())
        assertTrue("👩\u200D💻".hasTranslationContent())
    }

    @Test fun acceptsMixedLanguageTextWithMeaningfulFormatting() {
        for (text in listOf("한\u200B글\uFEFF 번역", "می\u200Cروم", "\u2067مرحبا\u2069", "👩\u200D💻", "\t 번역\n")) {
            assertTrue(text.hasTranslationContent())
        }
    }
}
