package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TranslationResponseParserTest {
    @Test fun reflectedPreferenceCannotBecomeParserFailureReason() {
        val marker = "private-note-canary"
        val error = assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<|1|>$marker<|1|>$marker", 2)
        }
        assertEquals(false, error.toString().contains(marker))
    }

    @Test fun rejectsFormatAndControlOnlyTranslations() {
        for (value in listOf(
            "\u200B", "\uFEFF", "\u200C", "\u200D", "\u2060", "\u00AD",
            "\u061C\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069",
            "\u0000\u0001\u0007\u0085", " \t\n\u00A0\u2003\u200B\uFEFF\u200D\u202E ",
        )) {
            assertThrows(
                "Control/format-only target ${value.toCharArray().map {
                    it.code
                }}",
                IllegalArgumentException::class.java,
            ) {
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
        assertEquals(
            listOf("first\ncontinued", "second"),
            TranslationResponseParser.parse("<|1|>first\ncontinued <|2|>second", 2),
        )
    }

    @Test fun removesCompleteThinkingBlock() {
        assertEquals(
            listOf("translated"),
            TranslationResponseParser.parse("<think>reasoning</think>\n<|1|>translated", 1),
        )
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
            "<|1|>one\n<2|>two",
            "preamble\n<|1|>one\n<|2|>two",
            "<think>unfinished <|1|>one\n<|2|>two",
        ).forEach { raw ->
            assertThrows(raw, IllegalArgumentException::class.java) { TranslationResponseParser.parse(raw, 2) }
        }
    }

    @Test fun rejectsDroppedOpeningBarMarkersInsideTranslationValues() {
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<|1|>하나\n<2|>둘", 1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<|1|>하나\n<|2|>둘\n<3|>환각", 2)
        }
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<|1|>하나 |> 둘", 1)
        }
    }

    @Test fun acceptsCaseInsensitivePlainTextAndTxtWholeWrappers() {
        for (language in listOf("txt", "TXT", "Text", "PlainText", "TEXT", "Txt")) {
            val raw = "<think>reasoning</think>\n```$language\r\n<|2|>둘\r\n<|1|>하나\r\n```"
            assertEquals(listOf("하나", "둘"), TranslationResponseParser.parse(raw, 2))
        }
        for (raw in listOf(
            "```txt\n<|1|>하나",
            "Here it is:\n```txt\n<|1|>하나\n```",
            "```txt\n<|1|>하나\n```\ncommentary",
            "```txt\n<|1|>하나\n```\n```txt\n<|2|>둘\n```",
            "```json\n<|1|>하나\n```",
        )) {
            assertThrows(raw, IllegalArgumentException::class.java) {
                TranslationResponseParser.parse(raw, 1)
            }
        }
    }

    @Test fun stripsSingleLeadingBomWithoutAffectingInValueBomOrControlRejection() {
        assertEquals(listOf("안녕하세요"), TranslationResponseParser.parse("\uFEFF<|1|>안녕하세요", 1))
        assertEquals(
            listOf("안녕하세요"),
            TranslationResponseParser.parse("\uFEFF<think>r</think>\n<|1|>안녕하세요", 1),
        )
        assertEquals(
            listOf("안녕하세요"),
            TranslationResponseParser.parse("\uFEFF```markdown\n<|1|>안녕하세요\n```", 1),
        )
        assertEquals(listOf("한\uFEFF글"), TranslationResponseParser.parse("\uFEFF<|1|>한\uFEFF글", 1))
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<|1|>\uFEFF", 1)
        }
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("\uFEFF\uFEFF<|1|>안녕하세요", 1)
        }
    }

    @Test fun acceptsWholeResponseMarkdownAndPlainFencesWhileRejectingJsonAndPartialFences() {
        for (language in listOf("plain", "PLAIN", "md", "MD", "markdown", "Markdown")) {
            val raw = "<think>reasoning</think>\n```$language\r\n<|2|>둘\r\n<|1|>하나\r\n```"
            assertEquals(listOf("하나", "둘"), TranslationResponseParser.parse(raw, 2))
        }
        for (raw in listOf(
            "```markdown\n<|1|>하나",
            "Here it is:\n```markdown\n<|1|>하나\n```",
            "```md\n<|1|>하나\n```\ncommentary",
            "```plain\n<|1|>하나\n```\n```plain\n<|2|>둘\n```",
            "```json\n<|1|>하나\n```",
        )) {
            assertThrows(raw, IllegalArgumentException::class.java) {
                TranslationResponseParser.parse(raw, 1)
            }
        }
    }

    @Test fun unwrapsWholeCodeTagWrappersAndRejectsPartialDoubleOrInRegionCodeTags() {
        for (raw in listOf(
            "<code>\n<|2|>둘\n<|1|>하나\n</code>",
            "<CODE><|1|>하나\n<|2|>둘</CODE>",
            "<think>reasoning</think>\n<code>\n<|1|>하나\n<|2|>둘\n</code>",
            "```text\n<code><|1|>하나\n<|2|>둘</code>\n```",
        )) {
            assertEquals(listOf("하나", "둘"), TranslationResponseParser.parse(raw, 2))
        }
        for (raw in listOf(
            "<code><|1|>하나",
            "Here:\n<code><|1|>하나</code>",
            "<code><|1|>하나</code>\ncommentary",
            "<code><|1|>하나</code>\n<code><|2|>둘</code>",
            "<code><code><|1|>하나</code></code>",
            "<|1|>하나<code>둘",
            "<|1|>하나<CODE>둘</CODE>",
        )) {
            assertThrows(raw, IllegalArgumentException::class.java) {
                TranslationResponseParser.parse(raw, 1)
            }
        }
    }

    @Test fun sanitizesStrayTrailingCodeCloseAndUnsolicitedTranslatorNotes() {
        assertEquals("하나", sanitizeModelTranslationArtifacts("一", "하나</code>"))
        assertEquals("하나", sanitizeModelTranslationArtifacts("一", "하나  </CODE>\n"))
        assertEquals("하나</code>", sanitizeModelTranslationArtifacts("一</code>", "하나</code>"))
        assertEquals("<code>하나</code>", sanitizeModelTranslationArtifacts("一", "<code>하나</code>"))

        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아 (※원문 강조)"))
        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아（ ※ 원문 참고 ）"))
        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아\n(※보충 설명)</code>"))

        // Trailing dangling newline '<' artifact (truncated delimiter token) when absent in source.
        assertEquals("제13화", sanitizeModelTranslationArtifacts("第13話", "제13화\n<"))
        assertEquals("제13화", sanitizeModelTranslationArtifacts("第13話", "제13화\r\n  < "))
        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아 (※원문 강조)\n<"))
        assertEquals("제13화\n<", sanitizeModelTranslationArtifacts("第13話\n<", "제13화\n<"))
        assertEquals("값 <", sanitizeModelTranslationArtifacts("値", "값 <"))
        assertEquals("<", sanitizeModelTranslationArtifacts("値", "<"))

        // Negative controls: preserve note when source already contains ※ or note is the entire output.
        assertEquals("괜찮아 (※원문 주석)", sanitizeModelTranslationArtifacts("大丈夫※注", "괜찮아 (※원문 주석)"))
        assertEquals("(※보충 설명)", sanitizeModelTranslationArtifacts("大丈夫", "(※보충 설명)"))
        assertEquals("\u200B (※보충 설명)", sanitizeModelTranslationArtifacts("大丈夫", "\u200B (※보충 설명)"))

        assertEquals(
            listOf("하나", "괜찮아"),
            parseClassifiedTranslations(
                raw = "<|1|>하나 (※설명)\n<|2|>괜찮아</code>",
                count = 2,
                postProcess = null,
                sources = listOf("一", "大丈夫"),
            ),
        )
        assertEquals(
            listOf("하나!"),
            parseClassifiedTranslations(
                raw = "<|1|>하나 (※설명)</code>",
                count = 1,
                postProcess = { "$it!" },
                sources = listOf("一"),
            ),
        )

        val emptyAfterStrip = assertThrows(ClassifiedTranslationFailure::class.java) {
            parseClassifiedTranslations(
                raw = "<|1|></code>",
                count = 1,
                postProcess = null,
                sources = listOf("一"),
            )
        }
        assertEquals(FailureKind.INVALID_RESPONSE, emptyAfterStrip.failure.kind)

        assertThrows(IllegalArgumentException::class.java) {
            parseClassifiedTranslations(
                raw = "<|1|>하나",
                count = 1,
                postProcess = null,
                sources = listOf("一", "二"),
            )
        }
    }

    @Test fun recoversMissingLineStartCorruptedMarkerOnlyWhenAllRemainingExactIdsMatch() {
        assertEquals(
            listOf("제8화", "등장!!", "제9화"),
            TranslationResponseParser.parse("<|1|>제8화\n<나|2|>등장!!\n<|3|>제9화", 3),
        )
        assertEquals(
            listOf("제8화", "등장!!", "제9화"),
            TranslationResponseParser.parse("  <|1|>제8화\r\n  <가|2|>등장!!\r\n<|3|>제9화", 3),
        )
        assertEquals(
            listOf("제8화", "등장!!", "제9화"),
            TranslationResponseParser.parse("<|1|>제8화\n<||2|>등장!!\n<|3||>제9화", 3),
        )
        assertEquals(
            listOf("제8화", "등장!!", "제9화"),
            TranslationResponseParser.parse("<|1|>제8화\n<||2||>등장!!\n<|3|>제9화", 3),
        )
        for (raw in listOf(
            "<|1|>하나\n<나|1|>둘",
            "<|1|>하나\n<||1|>둘",
            "<|1|>하나\n<|1||>둘",
            "<|1|>하나\n<||1||>둘",
            "<|1|>하나\n<나|9|>둘",
            "<|1|>하나\n<||9|>둘",
            "<|1|>하나\n<||9||>둘",
            "<|1|>하나\n<나|02|>둘",
            "<|1|>하나\n<||02|>둘",
            "<|1|>하나\n<||02||>둘",
            "<|1|>하나 <나|2|>둘",
            "<|1|>하나 <||2|>둘",
            "<|1|>하나 <|2||>둘",
            "<|1|>하나 <||2||>둘",
            "<|1|>하나\n<|||2|>둘",
            "<|1|>하나\n<|||2||>둘",
            "<|1|>하나\n<||2|||>둘",
            "<|1|>하나\n<나다|2|>둘",
            "<|1|>하나\n<2|>둘",
        )) {
            assertThrows(raw, IllegalArgumentException::class.java) {
                TranslationResponseParser.parse(raw, 2)
            }
        }
    }

    @Test fun stripsLeadingGemmaThoughtBlocksAndIndentedClosingFenceAndUnicodeSpaceArtifacts() {
        assertEquals(
            listOf("안녕", "반가워"),
            TranslationResponseParser.parse("<thought>step 1\nstep 2</thought>\n<|1|>안녕\n<|2|>반가워", 2),
        )
        assertEquals(
            listOf("안녕", "반가워"),
            TranslationResponseParser.parse("<|thought|>reasoning\nplan<|thought|>\n```text\n<|2|>반가워\n<|1|>안녕\n  ```", 2),
        )
        for (invalid in listOf(
            "<thought>unclosed <|1|>안녕",
            "<|thought|>unclosed <|1|>안녕",
            "<|1|>안녕<thought>mid</thought>",
            "<|1|>안녕<|thought|>mid<|thought|>",
            "<thought>a<thought>b</thought></thought><|1|>안녕",
            "<thought>a</thought><thought>b</thought><|1|>안녕",
            "<|thought|>a<|thought|><|thought|>b<|thought|><|1|>안녕",
        )) {
            assertThrows(invalid, IllegalArgumentException::class.java) {
                TranslationResponseParser.parse(invalid, 1)
            }
        }

        // Multi-pass order & Unicode whitespace in sanitizeModelTranslationArtifacts:
        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아 (※원문 강조)</code>\n<"))
        assertEquals("괜찮아", sanitizeModelTranslationArtifacts("大丈夫", "괜찮아（\u3000※원문 참고\u3000）\u3000"))
        assertEquals("하나", sanitizeModelTranslationArtifacts("一", "하나</code>\u00A0"))
        assertEquals("\u200B (※보충 설명)", sanitizeModelTranslationArtifacts("大丈夫", "\u200B (※보충 설명)"))
    }

    @Test(timeout = 1_000)
    fun rejectsUnclosedCodeWrapperAndLongWhitespaceRunsWithoutBacktracking() {
        val redosCode = "<code>" + " ".repeat(50_000) + "x"
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse(redosCode, 1)
        }
        val redosCodeMixedCase = "<CoDe>" + "\t\n ".repeat(20_000) + "<|1|>하나"
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse(redosCodeMixedCase, 1)
        }
        val longSpaces = "<|1|>a" + " ".repeat(200_000) + "b"
        assertEquals(listOf("a" + " ".repeat(200_000) + "b"), TranslationResponseParser.parse(longSpaces, 1))
        assertThrows(IllegalArgumentException::class.java) {
            TranslationResponseParser.parse("<code></code>", 1)
        }
    }
}
