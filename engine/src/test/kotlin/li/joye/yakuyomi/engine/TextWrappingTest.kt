package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class TextWrappingTest {
    private fun width(text: String) = textClusters(text).size.toFloat()
    private fun compact(text: String) = text.filterNot(Char::isWhitespace)

    @Test fun narrowBubblePaddingLeavesRoomForSeveralKoreanGlyphs() {
        assertEquals(60f, horizontalWrapWidth(80f, 20, 3), 0.001f)
        val lines = wrapTranslation("오늘은 정말 좋은 날이에요.", 3f, ::width)
        assertTrue(lines.size < compact("오늘은 정말 좋은 날이에요.").length)
        assertTrue(lines.all { width(it) <= 3f })
        assertEquals("오늘은정말좋은날이에요.", compact(lines.joinToString("")))
    }

    @Test fun prefersWordsAndSplitsOnlyOverlongWordsWithoutDroppingText() {
        assertEquals(listOf("오늘은", "정말", "좋아요"), wrapTranslation("오늘은 정말 좋아요", 5f, ::width))
        val text = "가나다라마바사아자차 and extraordinarilylongword"
        val lines = wrapTranslation(text, 5f, ::width)
        assertEquals(compact(text), compact(lines.joinToString("")))
        assertTrue(lines.all { width(it) <= 5f })
    }

    @Test fun punctuationStaysWithItsNeighborEvenAcrossWhitespace() {
        val samples = listOf("가나다,라마!", "가나(다라)", "가나 ,다라", "가나「다라。」", "정말?! 그래.")
        for (text in samples) {
            val lines = wrapTranslation(text, 3f, ::width)
            assertEquals(compact(text), compact(lines.joinToString("")))
            assertTrue(lines.all { width(it) <= 3f })
            assertTrue(lines.none { it.firstOrNull() in listOf(',', '.', '!', '?', ')', '」', '。') })
            assertTrue(lines.none { it.lastOrNull() in listOf('(', '「') })
        }
    }

    @Test fun explicitParagraphsAndBlankLinesRemainButSoftBoundarySpacesAreDiscarded() {
        assertEquals(listOf("안녕", "", "다음", ""), wrapTranslation("안녕\r\n\r\n다음\n", 8f, ::width))
        assertEquals(listOf("가나", "다라"), wrapTranslation("  가나   다라  ", 3f, ::width))
    }

    @Test fun supplementaryCombiningVariationAndZwjSequencesNeverSplit() {
        val clusters = listOf("😀", "e\u0301", "❤\uFE0F", "👩\u200D💻", "👍🏽", "🇰🇷", "\u1100\u1161")
        val text = clusters.joinToString("")
        assertEquals(clusters, textClusters(text))
        assertEquals(clusters, wrapTranslation(text, 1f, ::width))
        assertEquals(text, wrapTranslation(text, 2f, ::width).joinToString(""))
    }

    @Test fun oversizedGraphemeOrPunctuationGroupRemainsWholeForFitterToReject() {
        assertEquals(listOf("👩\u200D💻"), wrapTranslation("👩\u200D💻", 1f) { 2f })
        assertEquals(listOf("(가)"), wrapTranslation("(가)", 1f, ::width))
    }

    @Test fun KoreanDetectionIncludesDecomposedAndCompatibilityJamo() {
        assertTrue(hasHangul("안녕하세요!"))
        assertTrue(hasHangul("\u1100\u1161"))
        assertTrue(hasHangul("ㅋㅋ"))
        assertFalse(hasHangul("こんにちは Hello"))
    }

    @Test fun finalForcedKoreanWordSplitAvoidsOneSyllableTailWithinTheSameWidth() {
        assertEquals(listOf("오늘은", "정말", "좋은", "날이", "에요."), wrapTranslation("오늘은 정말 좋은 날이에요.", 3f, ::width))
        assertEquals(listOf("가나", "다라"), wrapTranslation("가나다라", 3f, ::width))
        assertEquals(listOf("가나", "다라!"), wrapTranslation("가나다라!", 3f, ::width))
        val text = "\u1100\u1161나다라."
        val lines = wrapTranslation(text, 3f, ::width)
        assertEquals(listOf("\u1100\u1161나", "다라."), lines)
        assertEquals(text, lines.joinToString(""))
        assertTrue(lines.all { width(it) <= 3f })
    }

    @Test fun narrowUnspacedHangulReadsOnlyLinearNumbersOfClusters() {
        fun reads(size: Int): Int {
            val text = "가".repeat(size)
            var reads = 0
            val cells = object : AbstractList<String>() {
                override val size = text.length
                override fun get(index: Int): String {
                    reads++
                    return text[index].toString()
                }
            }
            val lines = mutableListOf<String>()
            wrapParagraph(cells, 1f, { it.length.toFloat() }, lines)
            assertEquals(List(size) { "가" }, lines)
            assertEquals(text, lines.joinToString(""))
            return reads
        }
        assertTrue(reads(8192) <= 2 * reads(4096) + 32)
    }

    @Test fun balancingDoesNotAlterEnglishWordBoundariesBlankParagraphsOrImpossibleWidths() {
        assertEquals(listOf("abc", "d."), wrapTranslation("abcd.", 3f, ::width))
        assertEquals(listOf("가나다", "라."), wrapTranslation("가나다 라.", 3f, ::width))
        assertEquals(listOf("가나다", "", "라."), wrapTranslation("가나다\n\n라.", 3f, ::width))
        assertEquals(listOf("가나", "다라", "마."), wrapTranslation("가나다라마.", 2f, ::width))
        assertEquals(listOf("가나👩\u200D💻", "라."), wrapTranslation("가나👩\u200D💻라.", 3f, ::width))
    }

    @Test fun tildesAndDashesStayAttachedToPrecedingSyllable() {
        for (mark in listOf("~", "〜", "～", "―", "—")) {
            val text = "대단하네$mark"
            val lines = wrapTranslation(text, 4f, ::width)
            assertEquals(text, lines.joinToString(""))
            assertTrue("Line should not start with $mark: $lines", lines.none { it.firstOrNull()?.toString() == mark })
        }
    }

    @Test fun wrapTranslationMeasuredCountsForcedMidWordSplits() {
        val clean = wrapTranslationMeasured("이번엔 평균 50점!", 6f, ::width)
        assertEquals(listOf("이번엔 평균", "50점!"), clean.lines)
        assertEquals(0, clean.midWordSplits)

        val split = wrapTranslationMeasured("과찬이십니다...", 3f, ::width)
        assertTrue(split.midWordSplits > 0)
        assertEquals("과찬이십니다...", split.lines.joinToString(""))
    }

    @Test fun koreanMultiLineWordWrapBalancesWidthAndEliminatesShortWidow() {
        val first = wrapTranslationMeasured("지금 정말로 그렇게 말하는 거야?", 14f, ::width)
        assertEquals(listOf("지금 정말로 그렇게", "말하는 거야?"), first.lines)
        assertEquals(0, first.midWordSplits)

        val second = wrapTranslationMeasured("오늘 진짜 재밌는 일이 있었어.", 14f, ::width)
        assertEquals(listOf("오늘 진짜 재밌는", "일이 있었어."), second.lines)
        assertEquals(0, second.midWordSplits)
    }

    @Test fun koreanThreeLineWordWrapBalancesOvalDistributionAndAvoidsWidow() {
        val threeLine = wrapTranslationMeasured("겸손 떨지 마~ 이번엔 평균 50점도 못 넘겼잖아.", 12f, ::width)
        assertEquals(listOf("겸손 떨지 마~", "이번엔 평균 50점도", "못 넘겼잖아."), threeLine.lines)
        assertEquals(0, threeLine.midWordSplits)

        val singleSyllableWidow = wrapTranslationMeasured("정말로 그랬던 건가요 응", 11f, ::width)
        assertEquals(listOf("정말로 그랬던", "건가요 응"), singleSyllableWidow.lines)
        assertEquals(0, singleSyllableWidow.midWordSplits)
    }

    @Test fun koreanBalancerNeverExceedsGreedyLineCountOrMaxWidth() {
        fun greedyWordLineCount(text: String, maxWidth: Float): Int? {
            val words = text.trim().split(Regex("\\s+"))
            var lines = 1
            var current = ""
            for (word in words) {
                if (width(word) > maxWidth) return null
                val candidate = if (current.isEmpty()) word else "$current $word"
                if (width(candidate) <= maxWidth) {
                    current = candidate
                } else {
                    lines++
                    current = word
                }
            }
            return lines
        }

        val samples = listOf(
            "지금 정말로 그렇게 말하는 거야?",
            "겸손 떨지 마~ 이번엔 평균 50점도 못 넘겼잖아.",
            "오늘 진짜 재밌는 일이 있었어.",
            "가나 ,다라 마바 사아",
            "정말로 (가) 나다 라마 바사",
            "가나( 다라) 마바 사아",
            "잠시만 기다려 주세요 내일도 잘 부탁드립니다",
        )
        for (text in samples) {
            for (maxW in 4..20) {
                val limit = maxW.toFloat()
                val wrapped = wrapTranslationMeasured(text, limit, ::width)
                assertEquals(
                    "Text lost at width=$maxW for $text",
                    compact(text),
                    compact(wrapped.lines.joinToString("")),
                )
                assertTrue("Line exceeded maxWidth=$maxW: ${wrapped.lines}", wrapped.lines.all { width(it) <= limit })
                assertTrue(
                    "NO_LINE_START violated at width=$maxW: ${wrapped.lines}",
                    wrapped.lines.none { it.firstOrNull() in listOf(',', '.', '!', '?', ')', '」', '。', '~') },
                )
                assertTrue(
                    "NO_LINE_END violated at width=$maxW: ${wrapped.lines}",
                    wrapped.lines.none { it.lastOrNull() in listOf('(', '「') },
                )
                if (wrapped.midWordSplits == 0 && " ," !in text && "( " !in text) {
                    val greedyCount = greedyWordLineCount(text, limit)
                    if (greedyCount != null) {
                        assertTrue(
                            "Balanced exceeded greedy line count ($greedyCount) at width=$maxW: ${wrapped.lines}",
                            wrapped.lines.size <= greedyCount,
                        )
                    }
                }
            }
        }
    }

    @Test fun koreanBalancerPreservesExplicitParagraphsAndFallsBackPastSpanCap() {
        val multi = wrapTranslationMeasured("지금 정말로 그렇게 말하는 거야?\n\n오늘 진짜 재밌는 일이 있었어.", 14f, ::width)
        assertEquals(
            listOf("지금 정말로 그렇게", "말하는 거야?", "", "오늘 진짜 재밌는", "일이 있었어."),
            multi.lines,
        )
        assertEquals(0, multi.midWordSplits)

        val longParagraph = (1..70).joinToString(" ") { "가나" }
        val fallback = wrapTranslationMeasured(longParagraph, 14f, ::width)
        assertEquals(0, fallback.midWordSplits)
        assertEquals(compact(longParagraph), compact(fallback.lines.joinToString("")))
        assertTrue(fallback.lines.all { width(it) <= 14f })
        assertEquals(14, fallback.lines.size)
    }

    @Test fun nonHangulParagraphsRemainGreedyUnchanged() {
        val english = wrapTranslationMeasured("Now are you really saying that?", 25f, ::width)
        assertEquals(listOf("Now are you really saying", "that?"), english.lines)
        assertEquals(0, english.midWordSplits)
    }

    @Test fun koreanInterrobangAndInterpunctStayAttachedToPrecedingWord() {
        for (mark in listOf("‼", "⁉", "⁇", "⁈", "·", "・", "％")) {
            val text = "대단하네$mark"
            val lines = wrapTranslation(text, 4f, ::width)
            assertEquals(text, lines.joinToString(""))
            assertTrue("Line should not start with $mark: $lines", lines.none { it.firstOrNull()?.toString() == mark })
        }
        val rebalanced = wrapTranslation("너 괜찮아⁉", 3f, ::width)
        assertEquals("너괜찮아⁉", compact(rebalanced.joinToString("")))
        assertTrue("Interrobang must never start a wrapped line: $rebalanced", rebalanced.none { it.startsWith("⁉") })
    }

    @Test fun gallopingPrefixSearchMatchesLinearScanExactlyAcrossWidthsAndScripts() {
        val noStart = ",.!?:;%)]}、。，．：；！？”’）〕】｝」』》〉…‥ー~〜～―—ゝゞヽヾ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ‼⁉⁇⁈·・％"
        val noEnd = "([{‘“（〔【｛「『《〈"
        fun linearGreedyParagraph(cells: List<String>, maxWidth: Float): Pair<List<String>, Int> {
            val tailEnd = cells.indexOfLast { !it.isBlank() } + 1
            if (tailEnd == 0) return listOf("") to 0
            val hangul = IntArray(cells.size + 1)
            var finalWordStart = 0
            for (i in tailEnd - 1 downTo 0) {
                val isHangul = hasHangul(cells[i])
                hangul[i] = hangul[i + 1] + if (isHangul) 1 else 0
                if (finalWordStart == 0 && !isHangul && !cells[i].all { it in noStart }) finalWordStart = i + 1
            }
            fun line(from: Int, to: Int) = cells.subList(from, to).joinToString("").trimEnd()
            fun legal(at: Int): Boolean {
                var left = at - 1
                var right = at
                while (left >= 0 && cells[left].isBlank()) left--
                while (right < cells.size && cells[right].isBlank()) right++
                val before = cells.getOrNull(left)?.lastOrNull()
                val after = cells.getOrNull(right)?.firstOrNull()
                return (before == null || before !in noEnd) && (after == null || after !in noStart)
            }
            val greedyLines = ArrayList<String>()
            var midWordSplits = 0
            var start = 0
            while (start < cells.size) {
                while (start < cells.size && cells[start].isBlank()) start++
                if (start == cells.size) break
                var end = start
                while (end < cells.size && width(line(start, end + 1)) <= maxWidth) end++
                if (end == cells.size) {
                    greedyLines.add(line(start, end))
                    break
                }
                val wordBoundary = (start + 1..end).lastOrNull {
                    cells.getOrNull(it)?.isBlank() == true && legal(it)
                }
                val boundary = wordBoundary ?: (end downTo start + 1).firstOrNull(::legal)
                if (boundary != null) {
                    end = boundary
                } else {
                    end = maxOf(start + 1, end)
                    while (end < cells.size && !legal(end)) end++
                }
                if (wordBoundary == null) {
                    midWordSplits++
                    if (start >= finalWordStart && hangul[end] == 1) {
                        val balanced = (start + 1 until end).filter { split ->
                            legal(split) && hangul[start] - hangul[split] >= 2 &&
                                hangul[split] >= 2 &&
                                width(line(start, split)) <= maxWidth && width(line(split, tailEnd)) <= maxWidth
                        }.minByOrNull { split ->
                            kotlin.math.abs(width(line(start, split)) - width(line(split, tailEnd)))
                        }
                        if (balanced != null) end = balanced
                    }
                }
                greedyLines.add(line(start, end))
                start = end
            }
            return greedyLines to midWordSplits
        }

        val samples = listOf(
            "지금 정말로 그렇게 말하는 거야?",
            "겸손 떨지 마~ 이번엔 평균 50점도 못 넘겼잖아.",
            "가나다라마바사아자차",
            "너... 괜찮아⁉",
            "Now are you really saying that? 12345",
            "안녕😀 e\u0301 ❤\uFE0F 👩\u200D💻 👍🏽 🇰🇷 \u1100\u1161!",
            "  가나   다라  \n\n  마바사·아자50％  ",
            "가나 ,다라 (마바) 「사아。」",
        )
        for (text in samples) {
            val prepared = prepareTranslationText(text)
            val rawParagraphs = text.replace("\r\n", "\n").replace('\r', '\n').split('\n')
            for (maxW in 1..30) {
                val limit = maxW.toFloat()
                val expectedLines = ArrayList<String>()
                var expectedSplits = 0
                for (p in rawParagraphs) {
                    val (ls, splits) = linearGreedyParagraph(textClusters(p), limit)
                    expectedLines.addAll(ls)
                    expectedSplits += splits
                }
                val actual = wrapPreparedMeasured(
                    prepared = prepared,
                    maxWidth = limit,
                    measureRange = { s, a, b -> width(s.substring(a, b)) },
                    balanceKorean = false,
                )!!
                assertEquals("Lines diverged for width=$maxW on $text", expectedLines, actual.lines)
                assertEquals("Splits diverged for width=$maxW on $text", expectedSplits, actual.midWordSplits)
            }
        }
    }

    @Test fun skippingKoreanBalanceMatchesLineCountAndWidthFit() {
        val samples = listOf(
            "지금 정말로 그렇게 말하는 거야?",
            "겸손 떨지 마~ 이번엔 평균 50점도 못 넘겼잖아.",
            "오늘 진짜 재밌는 일이 있었어.",
            "가나 ,다라 마바 사아",
            "정말로 (가) 나다 라마 바사",
            "가나( 다라) 마바 사아",
            "잠시만 기다려 주세요 내일도 잘 부탁드립니다",
            "지금 정말로 그렇게 말하는 거야?\n\n오늘 진짜 재밌는 일이 있었어.",
            "너... 괜찮아⁉ 정말로 50％ 넘겼어‼",
        )
        val measureRange: (String, Int, Int) -> Float = { s, a, b -> width(s.substring(a, b)) }
        for (text in samples) {
            val prepared = prepareTranslationText(text)
            for (maxW in 4..20) {
                val limit = maxW.toFloat()
                val balanced = wrapPreparedMeasured(prepared, limit, measureRange, balanceKorean = true)!!
                val unbalanced = wrapPreparedMeasured(prepared, limit, measureRange, balanceKorean = false)!!
                assertEquals(
                    "Line count mismatch at width=$maxW for $text",
                    balanced.lines.size,
                    unbalanced.lines.size,
                )
                assertEquals(
                    "midWordSplits mismatch at width=$maxW for $text",
                    balanced.midWordSplits,
                    unbalanced.midWordSplits,
                )
                val balancedFits = (balanced.lines.maxOfOrNull { width(it) } ?: 0f) <= limit
                val unbalancedFits = (unbalanced.lines.maxOfOrNull { width(it) } ?: 0f) <= limit
                assertEquals("Width fit mismatch at width=$maxW for $text", balancedFits, unbalancedFits)

                // Early maxLinesLimit abort must match exact line count for both balance modes.
                for (balance in listOf(false, true)) {
                    val exact = wrapPreparedMeasured(
                        prepared,
                        limit,
                        measureRange,
                        maxLinesLimit = balanced.lines.size,
                        balanceKorean = balance,
                    )
                    assertEquals(
                        if (balance) balanced else unbalanced,
                        exact,
                    )
                    val tooFew = wrapPreparedMeasured(
                        prepared,
                        limit,
                        measureRange,
                        maxLinesLimit = balanced.lines.size - 1,
                        balanceKorean = balance,
                    )
                    assertEquals(null, tooFew)
                }
            }
        }
    }

    @Test fun tidyRewrapEliminatesLoneWordEndsAndSplitsAfterDotRunsWithoutSplittingMoreWords() {
        val measureRange: (String, Int, Int) -> Float = { s, a, b -> width(s.substring(a, b)) }

        // Dotted word breaks cleanly right after ellipsis/dot run instead of mid-syllable or dot-led line.
        val dotted = "죄송했습니다...그만"
        val dottedPrep = prepareTranslationText(dotted)
        val initialDotted = wrapPreparedMeasured(dottedPrep, 9f, measureRange, balanceKorean = true)!!
        assertEquals(listOf("죄송했습니다...", "그만"), initialDotted.lines)

        // Force a bad dot-led or lone-letter line and verify tidyWrapPreparedIfBetter cleans it without adding lines.
        val badDotted = listOf("죄송했습니다", "...그만")
        assertEquals(1, countTidyBadLines(badDotted))
        val tidiedDotted = tidyWrapPreparedIfBetter(dottedPrep, badDotted, 9f, measureRange)
        assertEquals(listOf("죄송했습니다...", "그만"), tidiedDotted)
        assertEquals(0, countTidyBadLines(tidiedDotted!!))

        // Word with trailing lone letter ("안 / 녕하세요" or "안녕하세 / 요") rewraps to balanced 2+2+... split.
        val longWord = "안녕하세요"
        val wordPrep = prepareTranslationText(longWord)
        val badLone = listOf("안녕하세", "요")
        assertEquals(1, countTidyBadLines(badLone))
        val tidiedWord = tidyWrapPreparedIfBetter(wordPrep, badLone, 4f, measureRange)!!
        assertEquals(2, tidiedWord.size)
        assertTrue(tidiedWord.all { it.length >= 2 })
        assertEquals(0, countTidyBadLines(tidiedWord))

        // Reject tidy candidate when it splits an additional space-separated word ("채취하도록 하자" stays whole).
        val twoWords = "네! 채취하도록 하자"
        val twoPrep = prepareTranslationText(twoWords)
        val noExtraSplitInput = listOf("네!", "채취하도록 하자")
        // Already zero bad lines, plus even if preceded by lone token it never introduces extra word split:
        assertEquals(null, tidyWrapPreparedIfBetter(twoPrep, noExtraSplitInput, 8f, measureRange))

        val loneLeader = "아! 채취하도록 하자"
        val lonePrep = prepareTranslationText(loneLeader)
        val forcedBad = listOf("아!", "채취하도록 하자")
        assertEquals(1, countTidyBadLines(forcedBad))
        // At narrow width where tidy would have to split "채취하도록" into "채취하 / 도록", moreSplits rejects it.
        assertEquals(null, tidyWrapPreparedIfBetter(lonePrep, forcedBad, 6f, measureRange))

        // Reject tidy candidate when keeping an ellipsis attached makes a line wider than maxWidth ("가나다..." = 6 > 5).
        val overflowText = "가나다...마바"
        val overflowPrep = prepareTranslationText(overflowText)
        val badOverflow = listOf("가나다", "...마바")
        assertEquals(null, tidyWrapPreparedIfBetter(overflowPrep, badOverflow, 5f, measureRange))
    }
}
