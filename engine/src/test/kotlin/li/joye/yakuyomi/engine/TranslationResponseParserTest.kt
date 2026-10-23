package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TranslationResponseParserTest {
    @Test fun rejectsFormatAndControlOnlyTranslations() {
        for (value in listOf(
            "\u200B", "\uFEFF", "\u200C", "\u200D", "\u2060", "\u00AD",
            "\u061C\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069",
            "\u0000\u0001\u0007\u0085", " \t\n\u00A0\u2003\u200B\uFEFF\u200D\u202E ",
        )) {
            assertThrows("Control/format-only target ${value.toCharArray().map { it.code }}", IllegalArgumentException::class.java) {
                TranslationResponseParser.parse("<|1|>$value", 1)
            }
        }
    }

    @Test fun rejectsTheWholeBatchWhenOneTranslationContainsOnlyFormatting() {
        for (raw in listOf("<|1|>정상 번역\n<|2|>\u200B", "<|2|>정상 번역\n<|1|>\uFEFF\u200D")) {
            assertThrows(IllegalArgumentException::class.java) { TranslationResponseParser.parse(raw, 2) }
        }
    }

    @Test fun preservesVisibleTranslationsWithJoinersAndDirectionControlsExactly() {
        val targets = listOf("한\u200B글\uFEFF 번역", "می\u200Cروم", "\u2067مرحبا\u2069", "👩\u200D💻")
        val raw = targets.mapIndexed { index, value -> "<|${index + 1}|>$value" }.joinToString("\n")
        assertEquals(targets, TranslationResponseParser.parse(raw, targets.size))
    }

    @Test fun alignsReorderedIds() {
        assertEquals(listOf("one", "two"), TranslationResponseParser.parse("<|2|>two\n<|1|>one", 2))
    }

    @Test fun keepsMultilineTextAndSeparatesSameLineIds() {
        assertEquals(listOf("first\ncontinued", "second"), TranslationResponseParser.parse("<|1|>first\ncontinued <|2|>second", 2))
    }

    @Test fun removesCompleteThinkingBlock() {
        assertEquals(listOf("translated"), TranslationResponseParser.parse("<think>reasoning</think>\n<|1|>translated", 1))
    }

    @Test fun acceptsOnlyCompletePlainTextWrappersAndStillAlignsIds() {
        for (language in listOf("", "text", "plaintext")) {
            val raw = "<think>reasoning</think>\n```$language\r\n<|2|>둘\r\n<|1|>하나\r\n```"
            assertEquals(listOf("하나", "둘"), TranslationResponseParser.parse(raw, 2))
        }
    }

    @Test fun rejectsWrappersThatHideMissingDuplicateOrUnexpectedIds() {
        for (body in listOf("<|1|>one", "<|1|>one\n<|1|>two", "<|1|>one\n<|9|>two")) {
            assertThrows(IllegalArgumentException::class.java) {
                TranslationResponseParser.parse("```text\n$body\n```", 2)
            }
        }
    }

    @Test fun rejectsPartialMultipleAndCommentedWrappers() {
        for (raw in listOf(
            "```\n<|1|>one",
            "<|1|>one\n```",
            "Here it is:\n```\n<|1|>one\n```",
            "```\n<|1|>one\n```\ncommentary",
            "```\n<|1|>one\n```\n```\n<|2|>two\n```",
        )) {
            assertThrows(IllegalArgumentException::class.java) { TranslationResponseParser.parse(raw, 1) }
        }
    }

    @Test fun neverDeletesReasoningMarkupInsideATranslatedRegion() {
        for (raw in listOf(
            "<|1|>first<think>text</think>last",
            "<think>outer<think>inner</think></think><|1|>one",
            "<think>one</think><think>two</think><|1|>one",
            "<|01|>one",
        )) {
            assertThrows(IllegalArgumentException::class.java) { TranslationResponseParser.parse(raw, 1) }
        }
    }

    @Test fun rejectsMissingUnexpectedDuplicateEmptyAndMalformedIds() {
        listOf(
            "<|1|>one",
            "<|1|>one\n<|99|>two",
            "<|1|>one\n<|1|>two",
            "<|1|>one\n<|2|>   ",
            "<|0|>zero\n<|2|>two",
            "<|1|>one\n<|2>two",
            "preamble\n<|1|>one\n<|2|>two",
            "<think>unfinished <|1|>one\n<|2|>two",
        ).forEach { raw ->
            assertThrows(raw, IllegalArgumentException::class.java) { TranslationResponseParser.parse(raw, 2) }
        }
    }
}
