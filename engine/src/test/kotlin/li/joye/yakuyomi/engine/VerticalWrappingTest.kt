package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VerticalWrappingTest {
    private val cellsMethod = Renderer::class.java.getDeclaredMethod(
        "toVerticalCells", String::class.java, Boolean::class.javaPrimitiveType,
    ).apply { isAccessible = true }
    private val columnsMethod = Renderer::class.java.getDeclaredMethod(
        "splitColumnsV", List::class.java, Int::class.javaPrimitiveType,
    ).apply { isAccessible = true }

    @Suppress("UNCHECKED_CAST")
    private fun cells(text: String, tcy: Boolean = true): List<String> =
        cellsMethod.invoke(Renderer, text, tcy) as List<String>

    @Suppress("UNCHECKED_CAST")
    private fun columns(cells: List<String>, capacity: Int): List<List<String>> =
        columnsMethod.invoke(Renderer, cells, capacity) as List<List<String>>

    private fun assertColumns(text: String, capacity: Int, expected: List<String>, tcy: Boolean = true) {
        val original = cells(text, tcy)
        val actual = columns(original, capacity)
        assertEquals("Every grapheme/TCY cell must remain whole and in order", original, actual.flatten())
        assertTrue("No empty column may be inserted", actual.none { it.isEmpty() })
        assertEquals(expected, actual.map { it.joinToString("") })
    }

    @Test fun openingBracketMovesToTheFollowingBody() {
        assertColumns("あ「い", 2, listOf("あ", "「い"))
    }

    @Test fun nestedOpeningBracketsMoveTogether() {
        assertColumns("あ（「い", 3, listOf("あ", "（「い"))
    }

    @Test fun openingAtParagraphStartStaysWithItsBodyAtOneCellCapacity() {
        assertColumns("「い", 1, listOf("「い"))
        assertColumns("（「い", 1, listOf("（「い"))
    }

    @Test fun asciiAndCjkOpeningBracketsUseTheSameBoundaryRule() {
        for (opening in listOf("(", "[", "{", "‘", "“", "〔", "【", "｛", "『", "《", "〈")) {
            assertColumns("あ${opening}い", 2, listOf("あ", "${opening}い"))
        }
    }

    @Test fun groupedAsciiTcyPunctuationHangsAsOneCell() {
        assertEquals(listOf("あ", "い", "!?"), cells("あい!?"))
        assertColumns("あい!?", 2, listOf("あい!?"))
        assertColumns("あい?!う", 2, listOf("あい?!", "う"))
    }

    @Test fun ungroupedAsciiClosingPunctuationAlsoStaysWithItsBody() {
        assertColumns("あい!?う", 2, listOf("あい!?", "う"), tcy = false)
        assertColumns("あい)う", 2, listOf("あい)", "う"))
    }

    @Test fun longerClosingChainIsNotSplitAfterTwoHangingCells() {
        assertColumns("あい。」』う", 2, listOf("あい。」』", "う"))
    }

    @Test fun existingJapanesePunctuationStillHangsByOneOrTwoCells() {
        assertColumns("あい、う", 2, listOf("あい、", "う"))
        assertColumns("あい。」う", 2, listOf("あい。」", "う"))
        assertColumns("あいっう", 2, listOf("あいっ", "う"))
    }

    @Test fun numericAndLatinTcyCellsRemainAtomicAndCanStartAColumn() {
        assertEquals(listOf("あ", "12", "い", "AB", "う"), cells("あ12いABう"))
        assertColumns("あ12いABう", 2, listOf("あ12", "いAB", "う"))
        assertColumns("あ12いABう", 1, listOf("あ", "12", "い", "AB", "う"))
        assertEquals(listOf("1", "2", "3", "4", "5"), cells("12345"))
    }

    @Test fun supplementaryCombiningVariationAndZwjCellsNeverSplit() {
        val original = listOf("😀", "e\u0301", "❤\uFE0F", "👩\u200D💻", "👍🏽", "🇰🇷", "\u1100\u1161")
        val text = original.joinToString("")
        assertEquals(original, cells(text))
        assertEquals(original, columns(cells(text), 2).flatten())
        assertColumns(text, 1, original)
    }

    @Test fun emptyAndAlreadyFittingInputNeedNoExtraColumns() {
        assertEquals(emptyList<String>(), cells(""))
        assertEquals(emptyList<List<String>>(), columns(emptyList(), 2))
        assertColumns("あい", 2, listOf("あい"))
        assertColumns("あい", 5, listOf("あい"))
    }

    @Test fun literalLeadingClosingAndTrailingOpeningAreNotDeletedOrSynthesized() {
        assertColumns("」あ", 1, listOf("」", "あ"))
        assertColumns("あ「", 2, listOf("あ「"))
        assertColumns("あ「", 1, listOf("あ", "「"))
        assertColumns("「", 1, listOf("「"))
    }

    @Test fun eachParagraphInputRetainsItsCellsIncludingEmptyParagraphs() {
        val paragraphs = listOf("あ", "", "「い", "")
        val result = paragraphs.map { paragraph -> columns(cells(paragraph), 2).flatten().joinToString("") }
        assertEquals(paragraphs, result)
    }

    @Test fun openingBoundaryLooksThroughSpacesAndKeepsThemWithTheFollowingBody() {
        assertColumns("あ「 い", 3, listOf("あ", "「 い"))
        assertColumns("あ「 （ い", 5, listOf("あ", "「 （ い"))
        assertColumns(" 「 い", 2, listOf(" 「 い"))
    }

    @Test fun closingBoundaryIncludesInterveningBlankCellsWithoutDroppingThem() {
        assertColumns("あい 、う", 2, listOf("あい 、", "う"))
        assertColumns("あい !?う", 2, listOf("あい !?", "う"))
        assertColumns("あい 。 」う", 2, listOf("あい 。 」", "う"))
    }

    @Test fun blankOnlyAndTrailingBlankCellsKeepTheirExactPositions() {
        assertColumns("   ", 1, listOf(" ", " ", " "))
        assertColumns("あい  ", 2, listOf("あい", "  "))
        assertColumns(" ".repeat(128), 4, List(32) { "    " })
        for (text in listOf("あ「  ", "あ\t \u3000", " 「 \tい  ")) {
            for (capacity in 1..3) {
                val original = cells(text)
                assertEquals(original, columns(original, capacity).flatten())
            }
        }
    }

    @Test fun koreanInterrobangInterpunctAndFullwidthPercentHangWithPrecedingCell() {
        for (mark in listOf("‼", "⁉", "⁇", "⁈", "·", "・", "％")) {
            assertColumns("あい${mark}う", 2, listOf("あい$mark", "う"))
        }
    }
}
