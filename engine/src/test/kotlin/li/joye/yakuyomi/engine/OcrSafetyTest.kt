package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class OcrSafetyTest {
    @Test fun exactModelBoundaryIncludesHorizontalAndVerticalTailContext() {
        assertEquals(8199, checkedOcrInputWidth(8183, 16))
        assertEquals(8199, checkedOcrInputWidth(8167, 32))
        for ((strip, margin) in listOf(8184 to 16, 8168 to 32, Int.MAX_VALUE to 32)) {
            try {
                checkedOcrInputWidth(strip, margin)
                fail("Over-capacity input must fail instead of becoming empty OCR")
            } catch (expected: OcrInputTooLong) {
                assertTrue(expected.message.orEmpty().contains("exceeds model capacity"))
            }
        }
    }

    @Test fun incompleteGroupedBalloonIsProtectedWhileOtherBalloonRemainsTranslatable() {
        val read = line(20f, 20f, "読める")
        val unread = line(20f, 65f, "")
        val other = line(300f, 300f, "別の台詞")
        val regions = Grouping.group(listOf(read, unread, other))
        assertEquals(2, regions.size)
        val candidates = selectOcrRegions(regions, emptySet()).ready
        assertEquals(listOf("別の台詞"), candidates.map { it.sourceText })
        val protected = regions.single { it.lines.contains(unread) }
        assertTrue(protected.lines.contains(read))
        assertTrue(protected.preserveOriginal)
        assertFalse(candidates.single().preserveOriginal)
        // Both recognized and unread original lines stay in saved analysis for re-rendering.
        assertEquals(2, protected.lines.size)
    }

    @Test fun blankLinesStayExplicitlyPendingRatherThanBecomingCompletedBlankPages() {
        val regions = Grouping.group(listOf(line(20f, 20f, ""), line(300f, 300f, " \n")))
        val selection = selectOcrRegions(regions, emptySet())
        assertTrue(selection.ready.isEmpty())
        assertEquals(regions.toSet(), selection.pending)
        assertTrue(regions.all { it.preserveOriginal })
        assertTrue(selectOcrRegions(emptyList(), emptySet()).pending.isEmpty())
    }

    @Test fun fullyRecognizedMultilineGroupKeepsExistingConcatenation() {
        val regions = Grouping.group(listOf(line(20f, 20f, "上"), line(20f, 65f, "下")))
        assertEquals(listOf("上下"), selectOcrRegions(regions, emptySet()).ready.map { it.sourceText })
    }

    @Test fun partiallyReadPageWithoutAnyCompleteRegionRemainsPendingInsteadOfBecomingOcrEmpty() {
        val regions = Grouping.group(listOf(line(20f, 20f, "読める"), line(20f, 65f, "")))
        assertEquals(1, regions.size)
        val selection = selectOcrRegions(regions, emptySet())
        assertTrue(selection.ready.isEmpty())
        assertEquals(regions.toSet(), selection.pending)
        assertTrue(regions.single().preserveOriginal)
        assertEquals("読める", regions.single().sourceText)
    }

    private fun line(x: Float, y: Float, text: String) = TextLine(
        listOf(Pt(x, y), Pt(x + 160, y), Pt(x + 160, y + 40), Pt(x, y + 40)), 1f,
    ).apply { this.text = text }
}
