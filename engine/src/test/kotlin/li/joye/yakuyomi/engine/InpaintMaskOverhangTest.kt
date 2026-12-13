package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class InpaintMaskOverhangTest {
    private val white = -1
    private val black = 0xFF000000.toInt()

    private fun verticalRegion(x0: Float, y0: Float, x1: Float, y1: Float): TextRegion {
        val line = TextLine(listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)), 1f).apply {
            direction = "v"
        }
        return TextRegion(listOf(line), "v")
    }

    private fun horizontalRegion(x0: Float, y0: Float, x1: Float, y1: Float): TextRegion {
        val line = TextLine(listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)), 1f).apply {
            direction = "h"
        }
        return TextRegion(listOf(line), "h")
    }

    private fun fillRect(buf: IntArray, w: Int, x0: Int, y0: Int, x1: Int, y1: Int, color: Int) {
        for (y in y0 until y1) for (x in x0 until x1) buf[y * w + x] = color
    }

    private fun reader(buf: IntArray, w: Int): (Int, Int, Int, Int, IntArray) -> Unit = { x, y, rw, rh, dst ->
        for (row in 0 until rh) {
            buf.copyInto(dst, row * rw, (y + row) * w + x, (y + row) * w + x + rw)
        }
    }

    @Test
    fun attachedTerminalExclamationBeyondBboxPadIsCapturedForVerticalAndHorizontalLines() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val segV = IntArray(w * h) { black }
        val srcV = IntArray(w * h) { white }
        // Stroke runs from inside allow (y=115..135) and protrudes 10px past bboxPad (y=136..145).
        fillRect(segV, w, 76, 115, 81, 146, white)

        val vOverhangs = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segV, w),
            readSourceRoi = reader(srcV, w),
        )
        val vOverhang = vOverhangs[vRegion]
        assertNotNull(vOverhang)
        assertEquals(PixelBounds(76, 136, 81, 146), vOverhang!!.bounds)
        assertEquals(5 * 10, vOverhang.pixels.size)

        // Horizontal counterpart protruding 10px past x1 + pad = 136.
        val hRegion = horizontalRegion(30f, 60f, 120f, 96f)
        val segH = IntArray(w * h) { black }
        val srcH = IntArray(w * h) { white }
        fillRect(segH, w, 115, 76, 146, 81, white)

        val hOverhangs = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(hRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segH, w),
            readSourceRoi = reader(srcH, w),
        )
        val hOverhang = hOverhangs[hRegion]
        assertNotNull(hOverhang)
        assertEquals(PixelBounds(136, 76, 146, 81), hOverhang!!.bounds)
        assertEquals(10 * 5, hOverhang.pixels.size)
    }

    @Test
    fun detachedExclamationDotWithin10pxIsCapturedWhenUpstreamStrokeExists() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val seg = IntArray(w * h) { black }
        val src = IntArray(w * h) { white }
        // Upstream exclamation stem ends inside allow at y=135; detached 6x6 dot sits 6px below at y=141..146.
        fillRect(seg, w, 75, 110, 81, 136, white)
        fillRect(seg, w, 75, 141, 81, 147, white)

        val overhangs = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(seg, w),
            readSourceRoi = reader(src, w),
        )
        val overhang = overhangs[vRegion]
        assertNotNull(overhang)
        assertEquals(PixelBounds(75, 141, 81, 147), overhang!!.bounds)
        assertEquals(36, overhang.pixels.size)
    }

    @Test
    fun darkBalloonBorderWallBlocksDetachedCapture() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val seg = IntArray(w * h) { black }
        val src = IntArray(w * h) { white }
        fillRect(seg, w, 75, 110, 81, 136, white)
        fillRect(seg, w, 75, 141, 81, 147, white)
        // Unbroken dark balloon border between upstream stroke (135) and detached dot (141).
        fillRect(src, w, 40, 138, 120, 140, 0xFF202020.toInt())

        val overhangs = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(seg, w),
            readSourceRoi = reader(src, w),
        )
        assertTrue(overhangs.isEmpty())
    }

    @Test
    fun transparentSourceCompositesOverWhiteMatchingFlattenedAnalysisRgb() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val seg = IntArray(w * h) { black }
        fillRect(seg, w, 75, 110, 81, 136, white)
        fillRect(seg, w, 75, 141, 81, 147, white)

        // Raw transparent black (0x00000000) composites over white to opaque white (luma=255), NOT a dark wall.
        val rawTransparentSrc = IntArray(w * h) { 0x00000000 }
        val flattenedWhiteSrc = IntArray(w * h) { white }

        val rawResult = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(seg, w),
            readSourceRoi = reader(rawTransparentSrc, w),
        )
        val flatResult = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(seg, w),
            readSourceRoi = reader(flattenedWhiteSrc, w),
        )
        assertNotNull(rawResult[vRegion])
        assertEquals(flatResult[vRegion]!!.bounds, rawResult[vRegion]!!.bounds)
        assertTrue(flatResult[vRegion]!!.pixels.contentEquals(rawResult[vRegion]!!.pixels))
    }

    @Test
    fun longStrokeExceedingMaxReachOrTouchingRoiBoundaryIsRejected() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val src = IntArray(w * h) { white }

        // 25px stroke extending past MAX_REACH_PX = 12 (y=136..160).
        val longSeg = IntArray(w * h) { black }
        fillRect(longSeg, w, 76, 115, 81, 161, white)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(vRegion), emptyList(), null, pad, 12, w, h, reader(longSeg, w), reader(src, w),
            ).isEmpty(),
        )

        // Wide horizontal panel border touching lateral ROI boundaries.
        val wideSeg = IntArray(w * h) { black }
        fillRect(wideSeg, w, 76, 115, 81, 137, white)
        fillRect(wideSeg, w, 40, 137, 130, 141, white)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(vRegion), emptyList(), null, pad, 12, w, h, reader(wideSeg, w), reader(src, w),
            ).isEmpty(),
        )
    }

    @Test
    fun protectedRegionAndForeignBubbleNeverLosePixels() {
        val w = 240
        val h = 240
        val pad = 16
        val vRegion = verticalRegion(60f, 30f, 96f, 120f)
        val seg = IntArray(w * h) { black }
        val src = IntArray(w * h) { white }
        fillRect(seg, w, 76, 115, 81, 144, white)

        // Protected caption sits within dilationRadius (12px) of overhang bottom (144).
        val protectedCaption = PixelBounds(65, 152, 110, 180)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(vRegion), listOf(protectedCaption), null, pad, 12, w, h, reader(seg, w), reader(src, w),
            ).isEmpty(),
        )

        // Foreign unmerged bubble core overlaps overhang pixels (y=140..190).
        val foreignBubble = verticalRegion(60f, 140f, 100f, 190f)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(vRegion, foreignBubble), emptyList(), null, pad, 12, w, h, reader(seg, w), reader(src, w),
            ).isEmpty(),
        )
    }

    @Test
    fun obliqueRegionsAndNoOverhangInputsProduceEmptyMap() {
        val w = 240
        val h = 240
        val pad = 16
        val seg = IntArray(w * h) { black }
        val src = IntArray(w * h) { white }
        val upright = verticalRegion(60f, 30f, 96f, 120f)
        // Stroke stays strictly inside allow (y < 136) -> no overhang.
        fillRect(seg, w, 76, 60, 81, 130, white)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(upright), emptyList(), null, pad, 12, w, h, reader(seg, w), reader(src, w),
            ).isEmpty(),
        )

        // Oblique region (angle != 0) must be skipped even when seg pixels exist beyond pad.
        val axis = 0.70710677f
        val oblique = TextRegion(
            listOf(
                TextLine(RotRect(100f, 100f, axis, -axis, 30f, 80f).corners(), 1f).apply { direction = "v" },
            ),
            "v",
            angle = -45f,
            cx = 100f,
            cy = 100f,
            boxW = 30f,
            boxH = 80f,
        )
        fillRect(seg, w, 60, 130, 140, 180, white)
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(oblique), emptyList(), null, pad, 12, w, h, reader(seg, w), reader(src, w),
            ).isEmpty(),
        )
    }

    @Test
    fun overhangingStemAndDetachedDotChainForVerticalAndHorizontalAndRespectDarkWall() {
        val w = 260
        val h = 260
        val pad = 16

        // Vertical hi-res line (lineCross = 60 -> reachPx = 20, detachedMaxGap = 13).
        // extTop = 136, extBottom = 156. Stem overhangs to y=144 (8px past allow);
        // detached dot sits at y=150..154 (14px below allow end 135 > detachedMaxGap, 5px below stem 144).
        val vRegion = verticalRegion(60f, 30f, 120f, 120f)
        val segV = IntArray(w * h) { black }
        val srcV = IntArray(w * h) { white }
        fillRect(segV, w, 86, 120, 92, 145, white)
        fillRect(segV, w, 86, 150, 92, 155, white)

        val vOverhang = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segV, w),
            readSourceRoi = reader(srcV, w),
        )[vRegion]
        assertNotNull(vOverhang)
        assertEquals(PixelBounds(86, 136, 92, 155), vOverhang!!.bounds)
        assertEquals(6 * 9 + 6 * 5, vOverhang.pixels.size)

        // Dark wall between overhanging stem (y=144) and dot (y=150) keeps stem but blocks dot.
        val walledSrc = srcV.copyOf()
        fillRect(walledSrc, w, 60, 146, 120, 149, 0xFF202020.toInt())
        val walledOverhang = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segV, w),
            readSourceRoi = reader(walledSrc, w),
        )[vRegion]
        assertNotNull(walledOverhang)
        assertEquals(PixelBounds(86, 136, 92, 145), walledOverhang!!.bounds)
        assertEquals(6 * 9, walledOverhang.pixels.size)

        // Horizontal scan-order test: detached dot has y=84 < stem top y=86.
        // Reading-axis-outer (sx outer) must admit overhanging stem (x=136..144) before evaluating dot (x=150..154).
        val hRegion = horizontalRegion(30f, 60f, 120f, 120f)
        val segH = IntArray(w * h) { black }
        val srcH = IntArray(w * h) { white }
        fillRect(segH, w, 120, 86, 145, 92, white)
        fillRect(segH, w, 150, 84, 155, 90, white)

        val hOverhang = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(hRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segH, w),
            readSourceRoi = reader(srcH, w),
        )[hRegion]
        assertNotNull(hOverhang)
        assertEquals(PixelBounds(136, 84, 155, 92), hOverhang!!.bounds)
        assertEquals(9 * 6 + 5 * 6, hOverhang.pixels.size)
    }

    @Test
    fun hiResLargeComponentAboveLegacy600AreaDoesNotCrashAndAdmitsAllPixels() {
        val w = 260
        val h = 260
        val pad = 16
        // lineCross = 64 -> reachPx = 20, maxArea = (64 * 20 * 0.65).toInt() = 832 > 700 > 600.
        val vRegion = verticalRegion(60f, 30f, 124f, 120f)
        val seg = IntArray(w * h) { black }
        val src = IntArray(w * h) { white }
        // Attached component: inside allow y=130..135, outside allow x=67..116 (50px) x y=136..149 (14px) = 700px.
        fillRect(seg, w, 67, 130, 117, 150, white)

        val overhang = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion),
            protectedBounds = emptyList(),
            allowMask = null,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(seg, w),
            readSourceRoi = reader(src, w),
        )[vRegion]
        assertNotNull(overhang)
        assertEquals(PixelBounds(67, 136, 117, 150), overhang!!.bounds)
        assertEquals(700, overhang.pixels.size)
    }

    @Test
    fun hiResReachScalesUpTo20pxWhileLegacy36pxRetains12pxCap() {
        val w = 260
        val h = 260
        val pad = 16
        val src = IntArray(w * h) { white }

        // Legacy lineCross = 36 -> reachPx = 12: 14px overhang rejected.
        val legacyRegion = verticalRegion(60f, 30f, 96f, 120f)
        val segLegacy = IntArray(w * h) { black }
        fillRect(segLegacy, w, 76, 120, 81, 150, white) // y=136..149 = 14px > 12px
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(legacyRegion), emptyList(), null, pad, 12, w, h, reader(segLegacy, w), reader(src, w),
            ).isEmpty(),
        )

        // Hi-res lineCross = 60 -> reachPx = 20: 18px overhang accepted, 25px rejected.
        val hiResRegion = verticalRegion(60f, 30f, 120f, 120f)
        val seg18 = IntArray(w * h) { black }
        fillRect(seg18, w, 86, 120, 92, 154, white) // y=136..153 = 18px <= 20px
        val ok18 = InpaintMaskOverhang.findRegionOverhangs(
            listOf(hiResRegion), emptyList(), null, pad, 12, w, h, reader(seg18, w), reader(src, w),
        )[hiResRegion]
        assertNotNull(ok18)
        assertEquals(PixelBounds(86, 136, 92, 154), ok18!!.bounds)

        val seg25 = IntArray(w * h) { black }
        fillRect(seg25, w, 86, 120, 92, 161, white) // y=136..160 = 25px > 20px
        assertTrue(
            InpaintMaskOverhang.findRegionOverhangs(
                listOf(hiResRegion), emptyList(), null, pad, 12, w, h, reader(seg25, w), reader(src, w),
            ).isEmpty(),
        )
    }

    @Test
    fun aotForeignAllowMaskBlocksBfsBridgingAndDetachedUpstreamSupport() {
        val w = 260
        val h = 260
        val pad = 16
        val src = IntArray(w * h) { white }

        // Subcase A: BFS bridging from vRegion into a foreign region's allow zone (before foreign core) is blocked.
        val vRegion = verticalRegion(60f, 30f, 100f, 120f) // allow y in 14..136
        val foreignBelow = verticalRegion(60f, 160f, 100f, 220f) // allow y in 144..236, core y in 160..220
        val allowA = IntArray(w * h) { black }
        fillRect(allowA, w, 44, 14, 116, 136, white)
        fillRect(allowA, w, 44, 144, 116, 236, white)
        val segA = IntArray(w * h) { black }
        fillRect(segA, w, 78, 120, 83, 146, white) // bridges across y=136..143 into foreign allow y=144..145

        val resultA = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion, foreignBelow),
            protectedBounds = emptyList(),
            allowMask = allowA,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segA, w),
            readSourceRoi = reader(src, w),
        )
        assertTrue("Component bridging into foreign allow zone must be blocked", resultA[vRegion] == null)

        // Subcase B: Detached dot cannot use a foreign region's allowMask stroke as upstream support.
        val foreignSide = verticalRegion(16f, 50f, 50f, 125f) // allow x in 0..66, y in 34..141
        val allowB = IntArray(w * h) { black }
        fillRect(allowB, w, 44, 14, 116, 136, white) // vRegion allow
        fillRect(allowB, w, 0, 34, 66, 141, white) // foreignSide allow overlaps ext at x=56..65, y=136..140
        val segB = IntArray(w * h) { black }
        fillRect(segB, w, 60, 137, 65, 141, white) // stroke strictly in foreignSide allow, outside vRegion allow
        fillRect(segB, w, 60, 143, 65, 148, white) // detached dot 2px below foreign stroke

        val resultB = InpaintMaskOverhang.findRegionOverhangs(
            regions = listOf(vRegion, foreignSide),
            protectedBounds = emptyList(),
            allowMask = allowB,
            pad = pad,
            dilationRadius = 12,
            pageWidth = w,
            pageHeight = h,
            readSegRoi = reader(segB, w),
            readSourceRoi = reader(src, w),
        )
        assertTrue(
            "Detached dot must not accept foreign allowMask stroke as upstream support",
            resultB[vRegion] == null,
        )
    }
}
