package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin
import kotlin.random.Random

class AidokuPhase1And2Test {

    private fun line(
        id: Int,
        x0: Double,
        y0: Double,
        x1: Double,
        y1: Double,
        text: String = "テスト",
        conf: Float = 0.95f,
        score: Float = 0.92f,
        vertical: Boolean = (y1 - y0) >= (x1 - x0),
        polygon: List<Pt>? = null,
    ): AidokuLine {
        val r = AidokuRect(x0, y0, x1, y1)
        return AidokuLine(
            id = id,
            polygon = polygon ?: r.corners(),
            bounds = r,
            vertical = vertical,
            detectionScore = score,
            text = text,
            confidence = conf,
        )
    }

    @Test
    fun allFiveNewAidokuV2ResourcesLoadAndLineEndsMatchesJsonForest() {
        AidokuResources.preloadTables()

        val interior = AidokuInteriorModel.sharedModel
        assertNotNull(interior)
        assertEquals(0.7, interior!!.threshold, 1e-12)
        assertEquals(600, interior.joint.trees.size)
        assertEquals(200, interior.gate.trees.size)
        assertTrue(interior.joint.sum(DoubleArray(65)).isFinite())
        assertTrue(interior.gate.sum(DoubleArray(63)).isFinite())

        val peaks = AidokuFillPeakRanker.sharedModel
        assertNotNull(peaks)
        assertEquals(26, peaks!!.features)
        assertEquals(300, peaks.forest.trees.size)
        assertTrue(peaks.score(DoubleArray(26)).isFinite())

        val fontSize = AidokuFontCorrection.sharedModel
        assertNotNull(fontSize)
        assertEquals(12, fontSize!!.cellWeights.size)
        assertEquals(2.0, fontSize.n0, 1e-12)
        assertEquals(0.1, fontSize.maxSpread, 1e-12)
        assertEquals(0.25, fontSize.latin, 1e-12)

        val outline = AidokuOutlineWidthModel.sharedModel
        assertNotNull(outline)
        assertEquals(23, outline!!.grid.size)
        assertEquals(0.02, outline.tie, 1e-12)
        assertEquals(150, outline.hit.trees.size)
        assertEquals(50, outline.centre.trees.size)
        assertEquals(3, AidokuStyleParameters.outlinePage.size)

        val weights = AidokuWeightFile.tables
        assertEquals(120, weights.fillPass1.roots.size)
        assertEquals(1752, weights.fillPass1.feature.size)
        assertEquals(100, weights.fillPass2.roots.size)
        assertEquals(3100, weights.fillPass2.feature.size)
        assertEquals(120, weights.outline.roots.size)
        assertEquals(1728, weights.outline.feature.size)
        val binForest = checkNotNull(weights.lineEnds)
        assertEquals(150, binForest.roots.size)
        assertEquals(4350, binForest.feature.size)

        // Verify PipelineWeights.bin lineEnds matches PipelineLineEndsForest.json exactly.
        val jsonForest = checkNotNull(AidokuRemovalMask.sharedLineEndsForest)
        assertEquals(jsonForest.base, binForest.base, 0.0)
        assertEquals(jsonForest.rate, binForest.rate, 0.0)
        assertEquals(jsonForest.roots.toList(), binForest.roots.toList())
        val rng = Random(42)
        repeat(10) {
            val x = DoubleArray(45) { rng.nextDouble(-2.0, 2.0) }
            assertEquals(jsonForest.logit(x), binForest.logit(x), 1e-12)
        }
    }

    @Test
    fun aidokuRectCoreGraphicsHelpersMatchNullSemantics() {
        val r = AidokuRect(10.0, 20.0, 30.0, 50.0)
        assertEquals(AidokuRect(15.0, 25.0, 35.0, 55.0), r.offsetBy(5.0, 5.0))
        assertEquals(AidokuRect(12.0, 22.0, 28.0, 48.0), r.insetByOrNull(2.0, 2.0))
        assertNull(r.insetByOrNull(11.0, 2.0))
        assertNull(r.insetByOrNull(2.0, 16.0))
        assertTrue(r.containsRect(r.insetByOrNull(1.0, 1.0)))
        assertFalse(r.containsRect(null))
        assertFalse(r.containsRect(r.offsetBy(5.0, 0.0)))
    }

    @Test
    fun imagePixelCapAndTallPageBandsMatchAidokuRules() {
        assertFalse(AidokuImagePixelCap.exceeds(8192, 8192))
        assertTrue(AidokuImagePixelCap.exceeds(8193, 8192))
        val (cw, ch) = AidokuImagePixelCap.cappedSize(10_000, 20_000)
        assertTrue(cw.toLong() * ch.toLong() <= AidokuImagePixelCap.MAX_PIXELS)
        assertEquals(2.0, ch.toDouble() / cw.toDouble(), 0.01)

        // Quiet gutter near target band height should be chosen as the cut.
        val height = 4000
        val band = 1200
        val bands = AidokuTallPage.bands(height, band) { y ->
            if (y in 1180..1220 || y in 2380..2420) 0.0 else 0.5
        }
        assertTrue(bands.size >= 3)
        assertEquals(0, bands.first().first)
        assertEquals(height - 1, bands.last().last)
        assertTrue(bands[0].last + 1 in 1180..1220)
        assertTrue(bands[1].last + 1 in 2380..2420)
    }

    @Test
    fun lineAssemblyParagraphBreakBlocksStaircaseMerge() {
        val balloon = AidokuLayoutRegion(
            kind = AidokuLayoutKind.BALLOON,
            bounds = AidokuRect(60.0, 60.0, 260.0, 420.0),
            score = 0.95f,
        )
        val textReg = AidokuLayoutRegion(
            kind = AidokuLayoutKind.TEXT,
            bounds = AidokuRect(90.0, 80.0, 210.0, 390.0),
            score = 0.90f,
        )
        // Upper piece [150..180, 90..220] and collinear lower piece [150..180, 232..362] (small 12px gap).
        // Adjacent column starts level with the lower piece [110..140, 230..360] -> staircase paragraph break!
        val upper = line(0, 150.0, 90.0, 180.0, 220.0, vertical = true)
        val lower = line(1, 150.0, 232.0, 180.0, 362.0, vertical = true)
        val neighbor = line(2, 110.0, 230.0, 140.0, 360.0, vertical = true)

        val assembledWithNeighbor = AidokuLineAssembly.assemble(
            listOf(upper, lower, neighbor),
            listOf(balloon, textReg),
        )
        assertEquals("Staircase paragraph break must prevent merging upper & lower", 3, assembledWithNeighbor.size)

        val assembledAlone = AidokuLineAssembly.assemble(
            listOf(upper, lower),
            listOf(balloon, textReg),
        )
        assertEquals("Without neighboring offset column, collinear fragments merge", 1, assembledAlone.size)
    }

    @Test
    fun groupingWidthRatioTwoBlocksThickNextToNormalLine() {
        // Two lines inside a balloon with wr = 2.5 (between 2.0 and 3.0) and max relative > 2.0.
        val thin1 = line(0, 100.0, 100.0, 118.0, 260.0, text = "こんにちは", vertical = true)
        val thin2 = line(1, 130.0, 100.0, 148.0, 260.0, text = "元気ですか", vertical = true)
        val thin3 = line(2, 160.0, 100.0, 178.0, 260.0, text = "大丈夫です", vertical = true)
        val thick = line(3, 195.0, 100.0, 240.0, 260.0, text = "わあっ", vertical = true) // w=45 vs 18 => wr=2.5, rel=2.5
        val blocks = AidokuGrouping.group(
            lines = listOf(thin1, thin2, thin3, thick),
            layout = emptyList(),
            pageWidth = 400.0,
            pageHeight = 400.0,
            raster = null,
        )
        assertTrue("Thick line (wr=2.5, rel=2.5) must stay separate from thin lines", blocks.any { it.sourceText == "わあっ" })
    }

    @Test
    fun aidokuRotationConsensusAndInscribedWorkDeterministically() {
        fun rotatedQuad(cx: Double, cy: Double, w: Double, h: Double, rad: Double): List<Pt> {
            val c = cos(rad)
            val s = sin(rad)
            val hw = w / 2.0
            val hh = h / 2.0
            return listOf(
                -hw to -hh,
                hw to -hh,
                hw to hh,
                -hw to hh,
            ).map { (dx, dy) -> Pt((cx + dx * c - dy * s).toFloat(), (cy + dx * s + dy * c).toFloat()) }
        }
        val upright = AidokuBlock(0, listOf(line(0, 10.0, 10.0, 110.0, 30.0)), AidokuRect(10.0, 10.0, 110.0, 30.0), emptyList(), false, 0, "a")
        assertEquals(0.0, AidokuRotation.angle(upright), 1e-9)

        val smallTiltRad = 1.5 * PI / 180.0
        val smallQ = rotatedQuad(100.0, 100.0, 120.0, 24.0, smallTiltRad)
        val smallBlk = AidokuBlock(1, listOf(line(1, 40.0, 88.0, 160.0, 112.0, polygon = smallQ)), AidokuRect(40.0, 88.0, 160.0, 112.0), smallQ, false, 1, "b")
        assertEquals(0.0, AidokuRotation.angle(smallBlk), 1e-9)

        val tiltRad = 12.0 * PI / 180.0
        val q = rotatedQuad(100.0, 100.0, 120.0, 24.0, tiltRad)
        val blk = AidokuBlock(2, listOf(line(2, 40.0, 88.0, 160.0, 112.0, polygon = q)), AidokuRect(40.0, 88.0, 160.0, 112.0), q, false, 2, "c")
        assertEquals(tiltRad, AidokuRotation.angle(blk), 1e-5)

        val ins = AidokuRotation.inscribed(200.0, 100.0, tiltRad)
        assertNotNull(ins)
        val rotated = AidokuRotation.bounds(AidokuRect.fromXYWH(0.0, 0.0, ins!!.first, ins.second), tiltRad)
        assertEquals(200.0, rotated.width, 1e-6)
        assertEquals(100.0, rotated.height, 1e-6)
        assertNull(AidokuRotation.inscribed(20.0, 100.0, tiltRad))
    }

    @Test
    fun aidokuRowSpansNotchBridgingAndManhattanDilation() {
        val spans = AidokuRowSpans(top = 10.0, step = 2.0, centre = 100.0, halfWidths = doubleArrayOf(50.0, 10.0, 48.0, 40.0))
        // Row 1 (10.0 < 0.5 * min(50, 48)) is bridged to 48.0.
        assertEquals(48.0, spans.halfWidth(10.0, 16.0), 1e-9)
        assertEquals(0.0, spans.halfWidth(0.0, 12.0), 1e-9)

        val cells = ByteArray(25)
        cells[12] = 1 // center (2,2) in 5x5
        val dilated = AidokuLearnedInterior.Ink.dilated(cells, 5, 5, 2)
        assertEquals(1, dilated[2].toInt()) // (2,0)
        assertEquals(1, dilated[10].toInt()) // (0,2)
        assertEquals(1, dilated[6].toInt()) // (1,1)
        assertEquals(0, dilated[0].toInt()) // (0,0) corner outside L1 diamond radius 2
        assertEquals(0, dilated[24].toInt()) // (4,4)
    }

    @Test
    fun aidokuInteriorRuleAndLearnedPassesHandleWhiteBalloonAndTonedGround() {
        val w = 300
        val h = 300
        // Black page with white oval balloon centered at (150, 150) rx=80, ry=90.
        val pixels = ByteArray(w * h) { 10 }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val dx = (x - 150.0) / 80.0
                val dy = (y - 150.0) / 90.0
                if (dx * dx + dy * dy <= 1.0) pixels[y * w + x] = 250.toByte()
            }
        }
        val raster = AidokuGrayRaster(pixels, w, h)
        val l0 = line(0, 130.0, 100.0, 150.0, 200.0, text = "こんにちは")
        val l1 = line(1, 155.0, 100.0, 175.0, 200.0, text = "世界ですね")
        val blk = AidokuBlock(
            id = 0,
            lines = listOf(l0, l1),
            bounds = l0.bounds.union(l1.bounds),
            polygon = l0.bounds.union(l1.bounds).corners(),
            vertical = true,
            readingOrder = 0,
            sourceText = "こんにちは世界ですね",
            balloon = AidokuRect(70.0, 60.0, 230.0, 240.0),
        )
        val layout = listOf(
            AidokuLayoutRegion(AidokuLayoutKind.WEAK_BALLOON, AidokuRect(70.0, 60.0, 230.0, 240.0), 0.25f),
            AidokuLayoutRegion(AidokuLayoutKind.FRAME, AidokuRect(20.0, 20.0, 280.0, 280.0), 0.95f),
        )
        val res = AidokuInterior.apply(listOf(blk), raster, w.toDouble(), h.toDouble(), layout).single()
        assertNotNull(res.panel)
        val balloon = checkNotNull(res.balloon)
        assertTrue(balloon.width > blk.bounds.width)
        assertTrue(balloon.height > blk.bounds.height)
    }

    @Test
    fun felzenszwalbEdtMatchesBruteForceAndHandlesLargeDimensionWithoutOverflow() {
        val rng = Random(7)
        val w = 31
        val h = 23
        val target = BooleanArray(w * h) { rng.nextDouble() < 0.08 }
        val fast = AidokuStyleEstimator.squaredDistance(target, w, h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var best = Int.MAX_VALUE
                for (ty in 0 until h) {
                    for (tx in 0 until w) {
                        if (target[ty * w + tx]) {
                            val d = (x - tx) * (x - tx) + (y - ty) * (y - ty)
                            if (d < best) best = d
                        }
                    }
                }
                assertEquals("Mismatch at ($x,$y)", best, fast[y * w + x])
            }
        }
        // Empty mask -> Int.MAX_VALUE
        assertTrue(AidokuStyleEstimator.squaredDistance(BooleanArray(20), 5, 4).all { it == Int.MAX_VALUE })
        // Overflow safety on 1500x1500 crop (two distant pixels in column 0 and 1499).
        val bigW = 1500
        val bigH = 1500
        val big = BooleanArray(bigW * bigH)
        big[0] = true
        big[bigW - 1] = true
        val bigD2 = AidokuStyleEstimator.squaredDistance(big, bigW, bigH)
        val expectedBottom = (bigH - 1).toLong() * (bigH - 1).toLong()
        assertEquals(expectedBottom.toInt(), bigD2[(bigH - 1) * bigW])
    }

    @Test
    fun fontCorrectionAndStyleEstimateRunEndToEndOnSyntheticRgb() {
        val cells = AidokuFontCorrection.cellCount("あいう……!?")
        assertTrue(cells > 2.0)
        assertEquals(
            1.0,
            AidokuFontCorrection.weightedMedian(listOf(1.0 to 2.0, 2.0 to 2.0)),
            1e-9,
        )
        assertEquals(
            1.5,
            AidokuSimpleFont.weightedMedian(listOf(1.0 to 2.0, 2.0 to 2.0)),
            1e-9,
        )

        val w = 160
        val h = 160
        val rgb = ByteArray(w * h * 3) { 255.toByte() }
        // Draw dark black vertical bars inside text line box [65..95, 30..130].
        for (y in 38..122 step 18) {
            for (dy in 0..10) {
                for (x in 72..88) {
                    val off = ((y + dy) * w + x) * 3
                    rgb[off] = 10
                    rgb[off + 1] = 10
                    rgb[off + 2] = 10
                }
            }
        }
        val source = AidokuArrayRgbSource(w, h, rgb)
        val ln = line(0, 65.0, 30.0, 95.0, 130.0, text = "あいうえお")
        val blk = AidokuBlock(0, listOf(ln), ln.bounds, ln.polygon, true, 0, "あいうえお")
        val styled = AidokuStyle.estimate(source, listOf(blk)).single()
        val style = checkNotNull(styled.style)
        assertTrue("Expected fontPixels > 8, got ${style.fontPixels}", style.fontPixels > 8.0)
        assertTrue(
            "Expected dark fill color on white background, got ${style.textColor}",
            style.textColor.r < 80 && style.textColor.g < 80 && style.textColor.b < 80,
        )

        // Style consistency unifies close colors for >=4 char blocks while skipping <4 char blocks.
        val s1 = AidokuBlockStyle(20.0, false, AidokuRGB(10, 10, 10), null, 0.0)
        val s2 = AidokuBlockStyle(22.0, false, AidokuRGB(16, 16, 16), null, 0.0)
        val s3 = AidokuBlockStyle(20.0, false, AidokuRGB(240, 20, 20), null, 0.0)
        val unified = AidokuStyleConsistency.unify(listOf(s1, s2, s3), listOf(5, 5, 2))
        assertEquals(unified[0].textColor, unified[1].textColor)
        assertEquals(AidokuRGB(240, 20, 20), unified[2].textColor)
        assertTrue(AidokuStyleConsistency.distance(s1, s2) <= AidokuStyleConsistency.THRESHOLD)
        assertTrue(AidokuStyleConsistency.deltaE(AidokuRGB.BLACK, AidokuRGB.WHITE) > 90.0)
        assertTrue(abs(min(100.0, AidokuStyleConsistency.deltaE(AidokuRGB.BLACK, AidokuRGB.WHITE)) - 100.0) < 1.0)
    }
}
