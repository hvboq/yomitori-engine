package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TranslationResponseParserTest {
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
