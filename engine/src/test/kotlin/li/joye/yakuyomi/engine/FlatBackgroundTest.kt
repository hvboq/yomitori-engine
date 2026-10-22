package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class FlatBackgroundTest {
    @Test fun whiteBalloonWithMaskedStrokesUsesOriginalWhite() {
        val background = evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> x in 30..65 && y in 30..65 && (x + y) % 4 == 0 },
        ).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
        assertEquals(0f, background.channelStd, 0f)
        assertEquals(255f, background.meanLum, 0.001f)
    }

    @Test fun aFlatColoredBackgroundIsNotWhitewashed() {
        val color = rgb(184, 213, 226)
        assertEquals(color, evidence(color = { _, _ -> color }).classify()!!.color)
        val dark = rgb(23, 28, 31)
        assertEquals(dark, evidence(color = { _, _ -> dark }).classify()!!.color)
    }

    @Test fun sparseAntialiasOutlierDoesNotTintTheMedianFill() {
        val background = evidence(color = { x, y ->
            if (x == 40 && y == 40) rgb(200, 200, 200) else rgb(255, 255, 255)
        }).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
        assertTrue(background.channelStd in 0.5f..1f)
    }

    @Test fun perChannelNoiseBoundaryAllowsTinyCompressionNoiseButRejectsTexture() {
        val accepted = evidence(color = { x, y ->
            val c = if ((x + y) % 2 == 0) 251 else 255
            rgb(c, c, c)
        }).classify()
        assertNotNull(accepted)
        assertEquals(2f, accepted!!.channelStd, 0.0001f)
        assertNull(evidence(color = { x, y ->
            val c = if ((x + y) % 2 == 0) 249 else 255
            rgb(c, c, c)
        }).classify())
    }

    @Test fun similarLuminanceChromaticTextureStillRejectsFlatFill() {
        // Both colors have luminance ~110.6, but the red/green channels vary substantially.
        assertNull(evidence(color = { x, y ->
            if ((x + y) % 2 == 0) rgb(80, 122, 130) else rgb(120, 102, 130)
        }).classify())
    }

    @Test fun aShallowGradientFailsSpatialAgreementEvenWithSmallOverallVariance() {
        assertNull(evidence(color = { x, _ ->
            val c = 248 + x * 4 / 95
            rgb(c, c, c)
        }).classify())
    }

    @Test fun oneWhiteCornerCannotClassifyAMostlyMaskedRegion() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> !(x < 30 && y < 30) },
        ).classify())
    }

    @Test fun denseGlyphsCanUseSubstantialDistributedWhiteEvidence() {
        // 80% interior text coverage is legitimate for dense Japanese glyphs. Every cell still
        // contains dozens of independent background samples, with an entirely supported collar.
        val background = evidence(
            color = { x, y -> if (denseText(x, y, 96, 5)) rgb(0, 0, 0) else rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 96, 5) },
        ).classify()
        assertNotNull(background)
        assertEquals(rgb(255, 255, 255), background!!.color)
    }

    @Test fun nearSolidMaskDoesNotBecomeConfidentFromSparseWhitePinholes() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 96, 20) },
        ).classify())
    }

    @Test fun denseSupportAlsoRequiresEnoughAbsoluteSamplesPerCell() {
        // Same 20% fraction as the accepted dense case, but too few pixels in each small cell.
        assertNull(evidence(
            width = 52,
            height = 52,
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> denseText(x, y, 52, 5) },
        ).classify())
    }

    @Test fun everyInteriorCellNeedsItsOwnNonTextSupport() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { x, y -> x in 26..47 && y in 26..47 },
        ).classify())
    }

    @Test fun allFourCollarsNeedNonTextEvidence() {
        assertNull(evidence(
            color = { _, _ -> rgb(255, 255, 255) },
            text = { _, y -> y < FlatBackgroundEvidence.COLLAR_PIXELS },
        ).classify())
    }

    @Test fun differentColoredCollarDoesNotTurnArtworkIntoAWhitePatch() {
        assertNull(evidence(color = { x, _ ->
            if (x < FlatBackgroundEvidence.COLLAR_PIXELS) rgb(245, 245, 245) else rgb(255, 255, 255)
        }).classify())
    }

    @Test fun tinyAndTransparentInputsAreInconclusive() {
        assertNull(evidence(8, 8, color = { _, _ -> rgb(255, 255, 255) }).classify())
        assertNull(evidence(color = { _, _ -> 0x00FFFFFF }).classify())
        assertNull(evidence(color = { _, _ -> 0xFEFFFFFF.toInt() }).classify())
    }

    @Test fun aFewUnmaskedInkPixelsRejectOtherwiseWhiteArt() {
        assertNull(evidence(color = { x, y ->
            if (x == 40 && y in 20..60) rgb(0, 0, 0) else rgb(255, 255, 255)
        }).classify())
    }

    @Test fun uncertainOverlapAndConflictingFlatColorsTakePrecedence() {
        val white = FlatBackground(rgb(255, 255, 255), 0f, 255f)
        val blue = FlatBackground(rgb(180, 210, 240), 0f, 204f)
        val candidates = listOf(
            FlatBackgroundCandidate(PixelBounds(0, 0, 100, 100), white),
            FlatBackgroundCandidate(PixelBounds(80, 20, 120, 80), null),
            FlatBackgroundCandidate(PixelBounds(30, 90, 70, 130), blue),
            FlatBackgroundCandidate(PixelBounds(5, 5, 20, 20), white),
            FlatBackgroundCandidate(PixelBounds(100, 100, 150, 150), null),
        )
        assertEquals(
            listOf(PixelBounds(80, 20, 100, 80), PixelBounds(30, 90, 70, 100)),
            flatBackgroundBlockers(0, candidates),
        )
        assertEquals(listOf(PixelBounds(30, 90, 70, 100)), flatBackgroundBlockers(2, candidates))
        assertTrue(flatBackgroundBlockers(3, candidates).isEmpty())
    }

    @Test fun halfOpenOverlapDoesNotClaimTheNeighboringPixel() {
        val bounds = PixelBounds(2, 3, 7, 9)
        assertTrue(bounds.containsPixel(2, 3))
        assertTrue(bounds.containsPixel(6, 8))
        assertEquals(false, bounds.containsPixel(7, 8))
        assertEquals(false, bounds.containsPixel(6, 9))
    }

    private fun evidence(
        width: Int = 96,
        height: Int = 96,
        color: (Int, Int) -> Int,
        text: (Int, Int) -> Boolean = { _, _ -> false },
    ): FlatBackgroundEvidence = FlatBackgroundEvidence(width, height).apply {
        for (y in 0 until height) for (x in 0 until width) observe(x, y, color(x, y), text(x, y))
    }

    private fun rgb(r: Int, g: Int, b: Int): Int = (255 shl 24) or (r shl 16) or (g shl 8) or b

    private fun denseText(x: Int, y: Int, size: Int, period: Int): Boolean {
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        return x >= collar && x < size - collar && y >= collar && y < size - collar && (x + y) % period != 0
    }
}
