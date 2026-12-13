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
        assertEquals(listOf("読める"), listOf(regions.single().sourceText))
    }

    @Test fun degenerateCollinearQuadsReturnNullInsteadOfThrowingCapacityError() {
        val collinearHorizontal = listOf(Pt(10f, 0f), Pt(110f, 0f), Pt(110f, 0f), Pt(10f, 0f))
        val collinearVertical = listOf(Pt(0f, 10f), Pt(0f, 10f), Pt(0f, 110f), Pt(0f, 110f))
        val zeroPoint = listOf(Pt(5f, 5f), Pt(5f, 5f), Pt(5f, 5f), Pt(5f, 5f))
        val nonFinite = listOf(Pt(Float.NaN, 0f), Pt(100f, 0f), Pt(100f, 40f), Pt(0f, 40f))
        for (pts in listOf(collinearHorizontal, collinearVertical, zeroPoint, nonFinite)) {
            assertEquals(null, computeWarpStripSize(pts, isV = false, th = 48, HorizontalOcrContextPolicy.LEGACY_16))
            assertEquals(null, computeWarpStripSize(pts, isV = true, th = 48, HorizontalOcrContextPolicy.LEGACY_16))
        }
        val overlongHorizontal = listOf(Pt(0f, 0f), Pt(2000f, 0f), Pt(2000f, 10f), Pt(0f, 10f))
        try {
            computeWarpStripSize(overlongHorizontal, isV = false, th = 48, HorizontalOcrContextPolicy.LEGACY_16)
            fail("Non-degenerate overlong strip must still fail capacity check")
        } catch (_: OcrInputTooLong) {
            // Expected.
        }
    }

    @Test fun ctcCollapseDefendsAgainstOutOfRangeIndicesInvalidLengthsDictionariesAndNonFiniteScores() {
        val dictionary = listOf("<blank>", "あ", "<SP>", "ん")
        val (text, prob) = Ocr.ctcCollapse(
            idx = intArrayOf(0, 1, 1, 2, 3, 0),
            logp = FloatArray(6) { -0.1f },
            t = 6,
            dictionary = dictionary,
        )
        assertEquals("あ ん", text)
        assertTrue(prob.isFinite() && prob in 0f..1f)

        for (badIndices in listOf(
            intArrayOf(-1),
            intArrayOf(dictionary.size),
            intArrayOf(0, dictionary.size),
            intArrayOf(dictionary.size, dictionary.size),
            intArrayOf(Int.MAX_VALUE),
        )) {
            try {
                Ocr.ctcCollapse(badIndices, FloatArray(badIndices.size), badIndices.size, dictionary)
                fail("Out-of-bounds CTC index must be rejected: ${badIndices.contentToString()}")
            } catch (_: IllegalStateException) {
                // Expected safe rejection rather than IndexOutOfBoundsException.
            }
        }

        for (badLogp in listOf(Float.NaN, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY)) {
            try {
                Ocr.ctcCollapse(intArrayOf(1), floatArrayOf(badLogp), 1, dictionary)
                fail("Non-finite CTC logp must be rejected: $badLogp")
            } catch (_: IllegalStateException) {
                // Expected.
            }
        }

        for ((t, idxSize, logpSize) in listOf(
            Triple(-1, 1, 1),
            Triple(2, 1, 2),
            Triple(2, 2, 1),
            Triple(OCR_MAX_TIME_STEPS + 1, OCR_MAX_TIME_STEPS + 1, OCR_MAX_TIME_STEPS + 1),
        )) {
            try {
                Ocr.ctcCollapse(IntArray(idxSize), FloatArray(logpSize), t, dictionary)
                fail("Invalid CTC step length must be rejected: t=$t")
            } catch (_: IllegalArgumentException) {
                // Expected.
            }
        }

        for (badDict in listOf(emptyList<String>(), List(NcnnBackend.OCR_MAX_VOCAB + 1) { "a" })) {
            try {
                Ocr.ctcCollapse(intArrayOf(0), floatArrayOf(0f), 1, badDict)
                fail("Invalid dictionary size must be rejected: ${badDict.size}")
            } catch (_: IllegalArgumentException) {
                // Expected.
            }
            try {
                Ocr("dummy.ncnn.param", badDict)
                fail("Ocr constructor must reject invalid dictionary size: ${badDict.size}")
            } catch (_: IllegalArgumentException) {
                // Expected before native library availability check.
            }
        }
    }

    private fun line(x: Float, y: Float, text: String) = TextLine(
        listOf(Pt(x, y), Pt(x + 160, y), Pt(x + 160, y + 40), Pt(x, y + 40)), 1f,
    ).apply { this.text = text }
}
