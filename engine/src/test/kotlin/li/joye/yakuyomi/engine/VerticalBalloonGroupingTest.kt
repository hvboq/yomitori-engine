package li.joye.yakuyomi.engine

import java.io.IOException
import java.util.concurrent.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

/** Native baseline1 coordinates; pixels are a separate deterministic rounded-balloon fixture. */
class VerticalBalloonGroupingTest {
    @Test fun measuredNativeColumnsBecomeOneCompleteSourcePerEnclosedBalloon() {
        val lines = measuredLines()
        val quads = lines.map { it.quad.toList() }
        val original = Grouping.group(lines)
        // This confirms that the native defect is still reproduced by unchanged upstream grouping.
        assertEquals(3, original.size)
        val image = TestImage()
        val result = image.refine(original)
        assertEquals(2, result.size)
        val left = result.single { it.x0 < 600 }
        val right = result.single { it.x0 > 600 }
        assertSame(original[0], left)
        assertEquals("少し待って、ください。", left.sourceText)
        assertEquals("「明日もよろしくお願いします。」", right.sourceText)
        assertSame(lines[3], right.lines[0])
        assertSame(lines[2], right.lines[1])
        assertEquals(quads, lines.map { it.quad })
        assertEquals(listOf("少し待って、", "ください。", "お願いします。」", "「明日もよろしく"), lines.map { it.text })
        assertTrue(right.boxW >= 200f)
        assertTrue(right.boxH >= 615f)
        assertTrue(image.readPixels > 0)
        assertTrue(image.maxRow <= 1200)
    }

    @Test fun aMissingColumnProtectsTheWholeJoinedBalloonAndResumeKeepsStableIds() {
        val lines = measuredLines().also { it[2].text = "" }
        val regions = TestImage().refine(Grouping.group(lines))
        assertEquals(2, regions.size)
        val selection = selectOcrRegions(regions, emptySet())
        val pending = regions.single { it.x0 > 600 }
        assertEquals(setOf(pending), selection.pending)
        assertTrue(pending.preserveOriginal)
        assertEquals(listOf("少し待って、ください。"), selection.ready.map { it.sourceText })
        val left = selection.ready.single().apply { translatedText = "잠시만 기다려 주세요." }
        val states = resolvedRegionStates(regions, null, selection, setOf(left))
        val saved = PageProgress.capture(1200, 1600, regions, states)
        assertEquals(listOf(1), saved.pendingRegionIds)
        val restored = saved.toTextRegions()
        restored[1].lines[1].text = "お願いします。」"
        val retry = selectOcrRegions(listOf(restored[1]), emptySet())
        assertEquals(listOf("「明日もよろしくお願いします。」"), retry.ready.map { it.sourceText })
        val completed = resolvedRegionStates(restored, saved.regions.map { it.state }, retry, emptySet())
        assertEquals(RegionState.TRANSLATED, completed[0])
        assertEquals("잠시만 기다려 주세요.", restored[0].translatedText)
        assertEquals(listOf(0, 1), saved.regions.map { it.id })
        assertEquals(2, saved.regions[1].lines.size)
        assertEquals("", saved.regions[1].lines[1].text)
    }

    @Test fun aWallBetweenCloseColumnsCannotBeHiddenByAnOcrMask() {
        val regions = rightRegions()
        val image = TestImage(extraPixel = { x, _ -> if (x in 936..942) BLACK else null })
        // No detector-mask parameter exists: even a completely white mask cannot erase this wall.
        assertSame(regions, image.refine(regions))
    }

    @Test fun anOpenWhiteBackgroundIsNotBalloonOwnershipEvidence() {
        val regions = rightRegions()
        assertSame(regions, TestImage(open = true).refine(regions))
    }

    @Test fun anOpeningInTheBalloonContourIsUncertainAndKeepsTheOriginalRegions() {
        val regions = rightRegions()
        val image = TestImage(extraPixel = { x, y -> if (x in 1090..1130 && y in 650..680) WHITE else null })
        assertSame(regions, image.refine(regions))
    }

    @Test fun coloredOrMonochromeArtworkOutsideSourceQuadsPreventsMerging() {
        for (color in listOf(BLUE, BLACK, 0xfffff0d0.toInt())) {
            val regions = rightRegions()
            val image = TestImage(extraPixel = { x, y -> if (x in 930..945 && y in 500..800) color else null })
            assertSame(regions, image.refine(regions))
        }
    }

    @Test fun independentCaptionsInTheSameRectangularWhitePanelStayIndependent() {
        val regions = rightRegions()
        assertSame(regions, TestImage(rectangular = true).refine(regions))
    }

    @Test fun angleWidthOverlapAndProtectedRegionsRetainTheExistingGrouping() {
        val lines = measuredLines().drop(2)
        val variants = listOf(
            listOf(TextRegion(listOf(lines[0]), "v", angle = 18f), TextRegion(listOf(lines[1]), "v")),
            listOf(TextRegion(listOf(lines[0]), "h"), TextRegion(listOf(lines[1]), "v")),
            rightRegions().also { it[0].preserveOriginal = true },
            rightRegions().also { it[0].onArt = true },
            rightRegions().also { it[0].translatedText = "이전 번역" },
        )
        for (regions in variants) assertSame(regions, TestImage().refine(regions))
    }

    @Test fun anyBudgetExhaustionDiscardsEveryTentativeMerge() {
        for (budget in listOf(
            VerticalGroupingBudget(maxRoiPixels = 1),
            VerticalGroupingBudget(maxReadPixels = 1),
            VerticalGroupingBudget(maxVisitedPixels = 1),
            VerticalGroupingBudget(maxRegions = 1),
        )) {
            val regions = rightRegions()
            assertSame(regions, TestImage().refine(regions, budget))
        }
    }

    @Test fun invalidDimensionsAndOffPageQuadsDoNotReadPixelsOrChangeIdentity() {
        val regions = rightRegions()
        var read = false
        for ((width, height) in listOf(0 to 1600, 1200 to 0, 900 to 1600)) {
            assertSame(regions, refineVerticalBalloonGroups(regions, width, height, { _, _, _ -> read = true }))
        }
        assertFalse(read)
    }

    @Test fun aLateBudgetLimitRollsBackAnEarlierIndependentlyProvenBalloon() {
        val right = measuredLines().drop(2)
        val left = right.map { original ->
            TextLine(original.quad.map { Pt(it.x - 570, it.y) }, original.score).apply {
                direction = original.direction
                text = original.text
            }
        }
        val regions = (left + right).map { TextRegion(listOf(it), "v") }
        assertEquals(2, TestImage().refine(regions).size)
        val image = TestImage()
        assertSame(regions, image.refine(regions, VerticalGroupingBudget(maxReadPixels = 2_000_000)))
        assertTrue(image.readPixels > 1_000_000)
    }

    @Test fun veryDifferentColumnWidthsOrInsufficientVerticalOverlapAreNotAdjacent() {
        val originals = measuredLines().drop(2)
        val narrow = TextLine(originals[1].quad.map { Pt(1000 + (it.x - 1000) * 0.35f, it.y) }, 1f)
            .apply { direction = "v"; text = originals[1].text }
        val below = TextLine(originals[1].quad.map { Pt(it.x, it.y + 600) }, 1f)
            .apply { direction = "v"; text = originals[1].text }
        for (other in listOf(narrow, below)) {
            val regions = listOf(TextRegion(listOf(originals[0]), "v"), TextRegion(listOf(other), "v"))
            val image = TestImage()
            assertSame(regions, image.refine(regions))
            assertEquals(0L, image.readPixels)
        }
    }

    @Test fun cancellationAndOriginalPixelReadFailuresPropagateWithoutChangingInput() {
        val regions = rightRegions()
        val cancellation = CancellationException("neutral cancellation")
        val io = IOException("neutral row read failure")
        val before = regions.map { it.sourceText }
        try {
            refineVerticalBalloonGroups(regions, 1200, 1600, { _, _, _ -> error("read after cancellation") },
                checkActive = { throw cancellation })
            throw AssertionError("Cancellation was swallowed")
        } catch (actual: CancellationException) {
            assertSame(cancellation, actual)
        }
        try {
            refineVerticalBalloonGroups(regions, 1200, 1600, { _, _, _ -> throw io })
            throw AssertionError("Original-pixel failure was swallowed")
        } catch (actual: IOException) {
            assertSame(io, actual)
        }
        assertEquals(before, regions.map { it.sourceText })
        assertTrue(regions.all { it.translatedText.isEmpty() && !it.preserveOriginal })
    }

    @Test fun artworkInsideAColumnAabbButOutsideItsSlantedQuadIsNotTreatedAsText() {
        val lines = listOf(
            line("お願いします。」", 820f, 292f, 900f, 292f, 940f, 886f, 860f, 886f),
            measuredLines()[3],
        )
        val regions = lines.map { TextRegion(listOf(it), "v", angle = -3f) }
        val withoutArtwork = TestImage(extraPixel = { x, y ->
            if (x in 850..908 && y in 320..850) WHITE else null
        })
        assertEquals(1, withoutArtwork.refine(regions).size)
        val image = TestImage(extraPixel = { x, y ->
            when {
                // Remove this helper image's axis-aligned first column: the input quad is slanted.
                x in 850..908 && y in 320..850 -> WHITE
                // This is inside the new AABB, outside the actual quad and away from its collars.
                x in 824..835 && y in 700..730 -> BLACK
                else -> null
            }
        })
        assertSame(regions, image.refine(regions))
        assertTrue(image.readPixels > 0)
    }

    @Test fun aProtectedThirdSourceInsideTheSameWhiteComponentBlocksTheWholeJoin() {
        val protected = TextRegion(listOf(line("", 934f, 400f, 946f, 400f, 946f, 800f, 934f, 800f)), "v")
            .apply { preserveOriginal = true }
        val regions = rightRegions() + protected
        val image = TestImage()
        assertSame(regions, image.refine(regions))
        assertTrue(image.readPixels > 0)
        assertTrue(protected.preserveOriginal)
    }

    private fun measuredLines(): List<TextLine> = listOf(
        line("少し待って、", 468.83316f, 286.075f, 475.33493f, 717.35785f, 390.78552f, 718.63245f, 384.28375f, 287.34964f),
        line("ください。", 353.16977f, 286.45975f, 357.7907f, 646.8934f, 268.60663f, 648.03674f, 263.9857f, 287.60318f),
        line("お願いします。」", 839.71533f, 292.8403f, 919.6597f, 292.8403f, 919.6597f, 885.2847f, 839.71533f, 885.2847f),
        line("「明日もよろしく", 960.0421f, 322.54214f, 1039.9579f, 322.54214f, 1039.9579f, 908.7078f, 960.0421f, 908.7078f),
    )

    private fun line(text: String, vararg coordinates: Float) = TextLine(
        coordinates.toList().chunked(2).map { Pt(it[0], it[1]) }, 0.91f,
    ).apply { direction = "v"; this.text = text }

    private fun rightRegions(): List<TextRegion> = Grouping.group(measuredLines().drop(2))

    @Test fun intentionallyKeptColumnDoesNotSwallowAdjacentValidDialogueInWhiteBalloon() {
        val lines = measuredLines().drop(2) // Two vertical columns inside the right white balloon.
        val validCol = lines[0]
        val excludedCol = lines[1].apply { text = "" }
        val intentionallyKept = setOf(excludedCol)
        val grouped = markIntentionallyKeptForGrouping(Grouping.group(lines), intentionallyKept)
        val refined = TestImage().refine(grouped)
        val selection = selectOcrRegions(refined, intentionallyKept)
        assertEquals(2, refined.size)
        assertEquals(listOf(validCol.text), selection.ready.map { it.sourceText })
        assertEquals(1, selection.intentionallyKept.size)
        assertTrue(selection.pending.isEmpty())

        // Contrast: an unread blank line NOT in intentionallyKept still merges into a pending region.
        val unreadGrouped = markIntentionallyKeptForGrouping(Grouping.group(lines), emptySet())
        val unreadRefined = TestImage().refine(unreadGrouped)
        assertEquals(1, unreadRefined.size)
        assertEquals(1, selectOcrRegions(unreadRefined, emptySet()).pending.size)
    }

    @Test fun joinedRegionSnapsSubThreeDegreeAverageAngleToZeroLikeGrouping() {
        val lines = measuredLines().drop(2)
        // Average of 0f and 3.5f is 1.75f (< 3f deadband), which must snap to 0f so Korean horizontal
        // bubble reflow and punctuation overhang cleanup remain active.
        val regions = listOf(
            TextRegion(listOf(lines[0]), "v", angle = 0f),
            TextRegion(listOf(lines[1]), "v", angle = 3.5f),
        )
        val merged = TestImage().refine(regions)
        assertEquals(1, merged.size)
        assertEquals(0f, merged.single().angle, 0.0f)
    }

    private class TestImage(
        private val open: Boolean = false,
        private val rectangular: Boolean = false,
        private val extraPixel: (Int, Int) -> Int? = { _, _ -> null },
    ) {
        var readPixels = 0L
        var maxRow = 0

        fun refine(regions: List<TextRegion>, budget: VerticalGroupingBudget = VerticalGroupingBudget()) =
            refineVerticalBalloonGroups(regions, 1200, 1600, { x, y, row ->
                readPixels += row.size
                maxRow = maxOf(maxRow, row.size)
                for (i in row.indices) row[i] = pixel(x + i, y)
            }, budget)

        private fun pixel(x: Int, y: Int): Int {
            extraPixel(x, y)?.let { return it }
            if (open) return WHITE
            for (left in listOf(80, 650)) {
                val right = left + 470
                if (x !in left..right || y !in 100..1470) continue
                val radius = if (rectangular) 0 else 50
                val dx = when { x < left + radius -> left + radius - x; x > right - radius -> x - (right - radius); else -> 0 }
                val dy = when { y < 100 + radius -> 100 + radius - y; y > 1470 - radius -> y - (1470 - radius); else -> 0 }
                if (dx * dx + dy * dy > radius * radius) continue
                if (x < left + 4 || x > right - 4 || y < 104 || y > 1466 ||
                    (radius > 0 && dx * dx + dy * dy > (radius - 4) * (radius - 4))
                ) return BLACK
                // Small disconnected glyph-like strokes remain obstacles in the original image.
                if (x in 850..908 && y in 320..850 && y % 78 in 12..36) return BLACK
                if (x in 970..1028 && y in 350..880 && y % 78 in 12..36) return BLACK
                return WHITE
            }
            return GRAY
        }
    }

    companion object {
        private const val WHITE = -1
        private const val BLACK = -0x1000000
        private const val GRAY = -0x3f3f40
        private const val BLUE = -0xffff01
    }
}
