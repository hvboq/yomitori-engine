package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class PipelineSpeculativeInpaintTest {

    private fun makeRegion(
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float,
        text: String,
        direction: String = "v",
        angle: Float = 0f,
    ): TextRegion {
        val line = TextLine(
            listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)),
            0.95f,
        ).apply {
            this.direction = direction
            this.text = text
        }
        return TextRegion(
            lines = listOf(line),
            direction = direction,
            angle = angle,
            cx = (x0 + x1) / 2f,
            cy = (y0 + y1) / 2f,
            boxW = x1 - x0,
            boxH = y1 - y0,
        )
    }

    @Test
    fun cloneRegionForSpeculativeInpaintIsolatesMutableFieldsFromLiveRegion() {
        val live = makeRegion(40f, 50f, 120f, 210f, "こんにちは", direction = "v", angle = -12f).apply {
            translatedText = ""
            preserveOriginal = true
            onArt = false
            dbgStd = 1.25f
            dbgWhite = 250f
        }

        val clone = cloneRegionForSpeculativeInpaint(live, preserveOriginal = false)

        assertNotSame(live, clone)
        assertSame(live.lines, clone.lines)
        assertEquals(live.direction, clone.direction)
        assertEquals(live.angle, clone.angle, 0f)
        assertEquals(live.cx, clone.cx, 0f)
        assertEquals(live.cy, clone.cy, 0f)
        assertEquals(live.boxW, clone.boxW, 0f)
        assertEquals(live.boxH, clone.boxH, 0f)
        assertEquals(live.x0, clone.x0, 0f)
        assertEquals(live.y0, clone.y0, 0f)
        assertEquals(live.x1, clone.x1, 0f)
        assertEquals(live.y1, clone.y1, 0f)
        assertFalse(clone.preserveOriginal)
        assertTrue(live.preserveOriginal)
        assertEquals(live.onArt, clone.onArt)
        assertEquals(live.dbgStd, clone.dbgStd, 0f)
        assertEquals(live.dbgWhite, clone.dbgWhite, 0f)

        // Mutating clone metadata during speculative inpaint must not touch live region.
        clone.onArt = true
        clone.dbgStd = 42.5f
        clone.dbgWhite = 112.0f
        clone.preserveOriginal = true
        live.translatedText = "안녕하세요"

        assertFalse(live.onArt)
        assertEquals(1.25f, live.dbgStd, 0f)
        assertEquals(250f, live.dbgWhite, 0f)
        assertEquals("", clone.translatedText)
    }

    @Test
    fun predictedSpeculativeErasedMaskMatchesFreshTranslationsAndDetectsTextFilterMismatch() {
        val r0 = makeRegion(20f, 20f, 80f, 120f, "おはよう")
        val r1 = makeRegion(100f, 20f, 160f, 120f, "数字だけ")
        val r2 = makeRegion(180f, 20f, 240f, 120f, "")
        val regions = listOf(r0, r1, r2)
        val selection = selectOcrRegions(regions, emptySet())

        val predicted = predictedSpeculativeErasedMask(regions, previousStates = null, selection = selection)
        assertArrayEquals(booleanArrayOf(true, true, false), predicted)

        // Exact match when TextFilter keeps both ready regions.
        r0.translatedText = "좋은 아침"
        r1.translatedText = "숫자만"
        val keptAll = TextFilter.apply(selection.ready, null)
        val statesAll = resolvedRegionStates(regions, null, selection, keptAll.toSet())
        assertTrue(speculativeErasedMatches(predicted, statesAll))

        // Mismatch when TextFilter drops r1 ("123").
        r1.translatedText = "123"
        val keptFiltered = TextFilter.apply(selection.ready, null)
        val statesFiltered = resolvedRegionStates(regions, null, selection, keptFiltered.toSet())
        assertFalse(speculativeErasedMatches(predicted, statesFiltered))
        assertEquals(RegionState.TRANSLATED, statesFiltered[0])
        assertEquals(RegionState.INTENTIONALLY_KEPT, statesFiltered[1])
        assertEquals(RegionState.OCR_PENDING, statesFiltered[2])
    }

    @Test
    fun predictedSpeculativeErasedMaskHandlesPartialResumeAndIntentionallyKeptRegions() {
        val priorTranslated = makeRegion(10f, 10f, 70f, 90f, "既訳").apply {
            translatedText = "기존 번역"
        }
        val priorKept = makeRegion(90f, 10f, 150f, 90f, "保持")
        val newlyReady = makeRegion(170f, 10f, 230f, 90f, "新規")
        val stillPending = makeRegion(250f, 10f, 310f, 90f, "")
        val regions = listOf(priorTranslated, priorKept, newlyReady, stillPending)
        val previousStates = listOf(
            RegionState.TRANSLATED,
            RegionState.INTENTIONALLY_KEPT,
            RegionState.OCR_PENDING,
            RegionState.OCR_PENDING,
        )
        val retryRegions = regions.filterIndexed { index, _ -> previousStates[index] == RegionState.OCR_PENDING }
        val selection = selectOcrRegions(retryRegions, emptySet())

        val predicted = predictedSpeculativeErasedMask(regions, previousStates, selection)
        assertArrayEquals(booleanArrayOf(true, false, true, false), predicted)

        // Exact match when newlyReady translates cleanly.
        newlyReady.translatedText = "새 번역"
        val statesClean = resolvedRegionStates(
            regions,
            previousStates,
            selection,
            TextFilter.apply(selection.ready).toSet(),
        )
        assertTrue(speculativeErasedMatches(predicted, statesClean))

        // Mismatch when newlyReady is dropped by TextFilter (translated == source).
        newlyReady.translatedText = "新規"
        val statesDropped = resolvedRegionStates(
            regions,
            previousStates,
            selection,
            TextFilter.apply(selection.ready).toSet(),
        )
        assertFalse(speculativeErasedMatches(predicted, statesDropped))
        assertEquals(RegionState.TRANSLATED, statesDropped[0])
        assertEquals(RegionState.INTENTIONALLY_KEPT, statesDropped[1])
        assertEquals(RegionState.INTENTIONALLY_KEPT, statesDropped[2])
        assertEquals(RegionState.OCR_PENDING, statesDropped[3])
    }

    @Test
    fun predictedSpeculativeErasedMaskExcludesIntentionallyKeptOcrLines() {
        val ignored = makeRegion(20f, 20f, 80f, 100f, "SFX")
        val ready = makeRegion(100f, 20f, 160f, 100f, "セリフ")
        val regions = listOf(ignored, ready)
        val selection = selectOcrRegions(regions, setOf(ignored.lines.single()))

        val predicted = predictedSpeculativeErasedMask(regions, null, selection)
        assertArrayEquals(booleanArrayOf(false, true), predicted)

        ready.translatedText = "대사"
        val states = resolvedRegionStates(regions, null, selection, TextFilter.apply(selection.ready).toSet())
        assertTrue(speculativeErasedMatches(predicted, states))
    }
}
