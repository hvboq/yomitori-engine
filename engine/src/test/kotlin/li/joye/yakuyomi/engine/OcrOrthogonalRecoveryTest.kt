package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

@OptIn(InternalEngineApi::class)
class OcrOrthogonalRecoveryTest {
    @Test
    fun nearSquareAspectRatioEligibilityAcceptsUpTo165AndRejectsElongatedOrDegenerateQuads() {
        // 1.0x, 1.4x, 1.65x pass for both horizontal-classified and vertical-classified quads.
        for ((w, h, expectFlippedVertical) in listOf(
            Triple(50f, 50f, false), // sortPnts: sx == sy -> isV = true -> flipped = false
            Triple(70f, 50f, true), // 1.4x horizontal -> flipped = true
            Triple(50f, 70f, false), // 1.4x vertical -> flipped = false
            Triple(165f, 100f, true), // exact 1.65x horizontal -> flipped = true
            Triple(100f, 165f, false), // exact 1.65x vertical -> flipped = false
        )) {
            val source = rectangle(cx = 200f, cy = 200f, width = w, height = h, angle = 0.0)
            val plan = buildOrthogonalRecoveryCrop(
                sourceQuad = source,
                configuredStripPad = 0,
                pageWidth = 500,
                pageHeight = 500,
                orderQuad = ::sortPnts,
            )
            assertNotNull("Expected orthogonal plan for ${w}x$h", plan)
            assertEquals("Unexpected flipped orientation for ${w}x$h", expectFlippedVertical, plan!!.isVertical)
            assertEquals(0, plan.stripPad)
        }

        // 1.66x and 2.5x long lines must return null.
        for ((w, h) in listOf(166f to 100f, 100f to 166f, 125f to 50f, 50f to 125f)) {
            val source = rectangle(cx = 200f, cy = 200f, width = w, height = h, angle = 0.0)
            assertNull(
                "Elongated ${w}x$h must not enter orthogonal recovery",
                buildOrthogonalRecoveryCrop(source, 4, 500, 500, ::sortPnts),
            )
        }

        // Degenerate, collinear, non-finite, and invalid-dimension inputs return null.
        val badQuads = listOf(
            emptyList(),
            listOf(Pt(0f, 0f), Pt(10f, 0f), Pt(20f, 0f), Pt(30f, 0f)),
            listOf(Pt(Float.NaN, 0f), Pt(40f, 0f), Pt(40f, 40f), Pt(0f, 40f)),
            listOf(Pt(0f, 0f), Pt(Float.POSITIVE_INFINITY, 0f), Pt(40f, 40f), Pt(0f, 40f)),
        )
        for (quad in badQuads) {
            assertNull(buildOrthogonalRecoveryCrop(quad, 4, 400, 400, ::sortPnts))
        }
        val valid = rectangle(cx = 100f, cy = 100f, width = 50f, height = 50f, angle = 0.0)
        assertNull(buildOrthogonalRecoveryCrop(valid, 4, 0, 400, ::sortPnts))
        assertNull(buildOrthogonalRecoveryCrop(valid, 4, 400, 0, ::sortPnts))
    }

    @Test
    fun cornerMappingPreservesOrderedCornersAndFlipsOrientationAcrossTiltAnglesMinus44ToPlus44() {
        for (angleDeg in -44..44) {
            val angle = Math.toRadians(angleDeg.toDouble())
            for ((w, h) in listOf(64f to 44f, 44f to 64f, 54f to 50f, 50f to 54f)) {
                val source = rectangle(cx = 250f, cy = 250f, width = w, height = h, angle = angle)
                val plan = checkNotNull(
                    buildOrthogonalRecoveryCrop(
                        sourceQuad = source,
                        configuredStripPad = 4,
                        pageWidth = 500,
                        pageHeight = 500,
                        orderQuad = ::sortPnts,
                    ),
                )
                assertEquals(4, plan.stripPad)
                val (expectedOrdered, origIsV) = sortPnts(uniformExpand(source, 4, 500, 500))
                assertEquals("Corners must remain unchanged at angle=$angleDeg", expectedOrdered, plan.orderedQuad)
                assertEquals("Orientation must flip at angle=$angleDeg", !origIsV, plan.isVertical)

                val o = plan.orderedQuad
                val hdx = ((o[1].x - o[0].x) + (o[2].x - o[3].x)) / 2.0
                val vdy = ((o[3].y - o[0].y) + (o[2].y - o[1].y)) / 2.0
                assertTrue("Expected hdx > 0 at angle=$angleDeg (${w}x$h), got $hdx", hdx > 0.0)
                assertTrue("Expected vdy > 0 at angle=$angleDeg (${w}x$h), got $vdy", vdy > 0.0)
            }
        }
    }

    @Test
    fun substantiveTextFilterAcceptsMeaningfulShortTextAndRejectsAmbiguousStrokesAndNoise() {
        val accepted = listOf(
            "え", "えっ", "あ！", "は？", "なに", "待て", "一人", "ノート",
            "！？", "!?", "⁉", "‼", "⁈", "⁇", "‽", "！！", "？？", "OK", "42",
            "안녕", "ｶﾀ",
        )
        for (text in accepted) {
            assertTrue("Expected substantive text: '$text'", isSubstantiveOrthogonalText(text))
        }

        val rejected = listOf(
            "", " ", "\t\n", "_", "\uFF3F", "-", "─", "━", "―", ".", ",", "|", "│",
            "ー", "ｰ", "~", "〜", "---", "...", "!", "?", "！", "？",
            "一", "ノ", "丨", "丿", "丶", "ヽ", "ゝ", "々",
            "I", "l", "1", "O", "0", "!_", "!!_",
        )
        for (text in rejected) {
            assertFalse("Expected non-substantive text: '$text'", isSubstantiveOrthogonalText(text))
        }
    }

    @Test
    fun nearSquareRotationNoiseFilterRejectsRotatedSymbolsOnlyOnNearSquareQuads() {
        val nearSquare74x78 = rectangle(cx = 100f, cy = 100f, width = 74f, height = 78f, angle = 0.0)
        val exactBoundary = rectangle(cx = 200f, cy = 200f, width = 165f, height = 100f, angle = 0.0)
        val elongated = rectangle(cx = 200f, cy = 200f, width = 166f, height = 100f, angle = 0.0)
        val tallElongated = rectangle(cx = 200f, cy = 200f, width = 40f, height = 120f, angle = 0.0)

        for (noise in listOf("%", "％", "/", "／", "|", "｜", "\\", "_", "=", " % ")) {
            assertTrue("Expected noise on 74x78 quad: '$noise'", isNearSquareRotationNoise(noise, nearSquare74x78))
            assertTrue("Expected noise on 1.65x quad: '$noise'", isNearSquareRotationNoise(noise, exactBoundary))
            assertFalse("Elongated 1.66x must not reject '$noise'", isNearSquareRotationNoise(noise, elongated))
            assertFalse("Elongated 3.0x must not reject '$noise'", isNearSquareRotationNoise(noise, tallElongated))
        }

        val preservedTexts = listOf(
            "", "   ", "50%", "OK", "え", "！", "!", "？", "?", "！？", "…", "...", ".", "ー", "ｰ", "-",
            "〜", "～", "~", "—", "―", "。", "、", "・",
        )
        for (text in preservedTexts) {
            assertFalse(
                "Expressive or substantive text must not be flagged as rotation noise: '$text'",
                isNearSquareRotationNoise(text, nearSquare74x78),
            )
        }
    }

    @Test
    fun axisAwareRecoveryRejectsNearSquareRotationNoiseAndLeavesLineUntouched(): Unit = runBlocking {
        val nearSquareQuad = rectangle(cx = 100f, cy = 100f, width = 74f, height = 78f, angle = 0.0)
        val expandedQuad = rectangle(cx = 100f, cy = 100f, width = 78f, height = 140f, angle = 0.0)
        val nearSquareLine = TextLine(nearSquareQuad, 0.9f).apply { direction = "v" }
        assertFalse(
            recoverAxisAwareOcr(nearSquareLine, false, 0.5f) {
                OcrAxisAwareCandidate("%", "v", 0.95f, expandedQuad)
            },
        )
        assertEquals("", nearSquareLine.text)
        assertEquals("v", nearSquareLine.direction)

        // Preserved expressive punctuation still commits on a near-square quad.
        assertTrue(
            recoverAxisAwareOcr(nearSquareLine, false, 0.5f) {
                OcrAxisAwareCandidate("！", "v", 0.95f, expandedQuad)
            },
        )
        assertEquals("！", nearSquareLine.text)

        // Elongated quads do not suppress "%".
        val elongatedQuad = rectangle(cx = 200f, cy = 200f, width = 40f, height = 120f, angle = 0.0)
        val elongatedLine = TextLine(elongatedQuad, 0.9f).apply { direction = "v" }
        assertTrue(
            recoverAxisAwareOcr(elongatedLine, false, 0.5f) {
                OcrAxisAwareCandidate("%", "v", 0.95f, elongatedQuad)
            },
        )
        assertEquals("%", elongatedLine.text)
    }

    @Test
    fun confidenceFloorRequiresAtLeast072AndRespectsHigherUserMinProb() {
        assertTrue(acceptsOrthogonalOcrCandidate(candidate(probability = 0.72f), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = 0.719f), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = 0.75f), 0.80f))
        assertTrue(acceptsOrthogonalOcrCandidate(candidate(probability = 0.80f), 0.80f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = Float.NaN), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = Float.POSITIVE_INFINITY), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = Float.NEGATIVE_INFINITY), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = 0.90f), Float.NaN))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(probability = 0.90f), Float.POSITIVE_INFINITY))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(text = "一", probability = 0.99f), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(text = "   ", probability = 0.99f), 0.5f))
        assertFalse(acceptsOrthogonalOcrCandidate(candidate(direction = "x", probability = 0.95f), 0.5f))
    }

    @Test
    fun rejectedOrthogonalCandidateLeavesLineUntouched(): Unit = runBlocking {
        val rejectedList = listOf(
            null,
            candidate(text = ""),
            candidate(text = "  "),
            candidate(text = "一", probability = 0.99f),
            candidate(probability = 0.71f),
        )
        for (rejected in rejectedList) {
            val line = line().apply { direction = "h" }
            val originalQuad = line.quad
            val originalScoreBits = line.score.toRawBits()
            assertFalse(recoverOrthogonalOcr(line, false, 0.5f) { rejected })
            assertEquals("", line.text)
            assertEquals("h", line.direction)
            assertSame(originalQuad, line.quad)
            assertEquals(originalScoreBits, line.score.toRawBits())
        }
    }

    @Test
    fun ordinaryExistingIgnoredAndAxisAwareSuccessNeverEnterOrthogonalRecovery(): Unit = runBlocking {
        val existing = line().apply { text = "済" }
        assertFalse(
            recoverOrthogonalOcr(existing, false, 0.5f) {
                fail("Existing text must not run orthogonal recovery")
                null
            },
        )
        val ignored = line()
        assertFalse(
            recoverOrthogonalOcr(ignored, true, 0.5f) {
                fail("Intentionally ignored line must not run orthogonal recovery")
                null
            },
        )
        val ordinaryLine = line()
        val kept = recognizeWithRecovery(ordinaryLine, ocrRecoveryAttempts(4, true)) { _, _ ->
            ordinaryLine.text = "読めた"
            false
        }
        assertFalse(
            recoverOrthogonalOcr(ordinaryLine, kept, 0.5f) {
                fail("Ordinary success must not run orthogonal recovery")
                null
            },
        )
        val axisLine = line()
        assertTrue(
            recoverAxisAwareOcr(axisLine, false, 0.5f) {
                OcrAxisAwareCandidate("回復", "v", 0.9f, axisLine.quad)
            },
        )
        assertFalse(
            recoverOrthogonalOcr(axisLine, false, 0.5f) {
                fail("Axis-aware success must not run orthogonal recovery")
                null
            },
        )
        assertEquals("回復", axisLine.text)
    }

    @Test
    fun cancellationCapacityAndNativeFailuresPropagateWithoutCommit(): Unit = runBlocking {
        val failures = listOf(
            CancellationException("stop"),
            OcrInputTooLong(10000),
            IllegalStateException("native failure"),
            AssertionError("fatal"),
        )
        for (failure in failures) {
            val line = line().apply { direction = "h" }
            try {
                recoverOrthogonalOcr(line, false, 0.5f) { throw failure }
                fail("Failures must propagate unmodified")
            } catch (caught: Throwable) {
                assertSame(failure, caught)
            }
            assertEquals("", line.text)
            assertEquals("h", line.direction)
        }

        // Cancellation after prediction prevents commit.
        val line = line().apply { direction = "h" }
        val job = async {
            recoverOrthogonalOcr(line, false, 0.5f) {
                currentCoroutineContext().cancel()
                candidate(text = "えっ", direction = "v", probability = 0.99f)
            }
        }
        try {
            job.await()
            fail("Cancellation before commit must throw")
        } catch (_: CancellationException) {
            assertEquals("", line.text)
            assertEquals("h", line.direction)
        }
    }

    @Test
    fun verticalEhCrossAxisTighteningBracketsInkAndPreservesWinding() {
        val width = 200
        val height = 200
        val pixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        fillRect(pixels, width, height, x0 = 65, y0 = 70, x1 = 95, y1 = 146, argb = 0xFF101010.toInt())
        val ordered = listOf(Pt(35f, 66f), Pt(125f, 66f), Pt(125f, 150f), Pt(35f, 150f))

        val bounds = computeTightenedCrossAxisFractionBounds(
            argbPixels = pixels,
            stride = width,
            offsetX = 0,
            offsetY = 0,
            regionWidth = width,
            regionHeight = height,
            orderedQuad = ordered,
            isVertical = true,
            stripPad = 4,
        )
        assertNotNull("Expected horizontal tightening for vertical-eh geometry", bounds)
        val (u0, u1) = bounds!!
        assertTrue("Expected u0 < u1 inside (0, 1), got ($u0, $u1)", u0 > 0f && u1 < 1f && u0 < u1)
        assertTrue("Expected tightened span <= 0.78, got ${u1 - u0}", u1 - u0 <= 0.78f + 1e-4f)

        val tightened = tightenOrthogonalCrossAxisQuad(
            argbPixels = pixels,
            stride = width,
            offsetX = 0,
            offsetY = 0,
            regionWidth = width,
            regionHeight = height,
            orderedQuad = ordered,
            isVertical = true,
            stripPad = 4,
        )
        assertTrue(nondegenerateCropQuad(tightened))
        // Brackets ink [65..95] with padPx=4 while preserving top/bottom reading-axis bounds and winding.
        assertEquals(66f, tightened[0].y, 1e-4f)
        assertEquals(66f, tightened[1].y, 1e-4f)
        assertEquals(150f, tightened[2].y, 1e-4f)
        assertEquals(150f, tightened[3].y, 1e-4f)
        assertEquals(tightened[0].x, tightened[3].x, 1e-4f)
        assertEquals(tightened[1].x, tightened[2].x, 1e-4f)
        assertTrue("Left edge ${tightened[0].x} should bracket ink with pad", tightened[0].x in 58f..62f)
        assertTrue("Right edge ${tightened[1].x} should bracket ink with pad", tightened[1].x in 97f..101f)
        val newWidth = tightened[1].x - tightened[0].x
        val newHeight = tightened[3].y - tightened[0].y
        assertTrue("Expected vertical aspect after tightening: ${newWidth}x$newHeight", newWidth < newHeight)

        // Cropped sub-region with non-zero offset and padded stride must produce identical coordinates.
        val cropX = 35
        val cropY = 66
        val cropW = 91
        val cropH = 85
        val paddedStride = cropW + 7
        val subPixels = IntArray(paddedStride * cropH) { 0xFF00FF00.toInt() }
        for (y in 0 until cropH) {
            System.arraycopy(pixels, (cropY + y) * width + cropX, subPixels, y * paddedStride, cropW)
        }
        val subTightened = tightenOrthogonalCrossAxisQuad(
            argbPixels = subPixels,
            stride = paddedStride,
            offsetX = cropX,
            offsetY = cropY,
            regionWidth = cropW,
            regionHeight = cropH,
            orderedQuad = ordered,
            isVertical = true,
            stripPad = 4,
        )
        assertEquals(tightened, subTightened)
    }

    @Test
    fun horizontalOkCrossAxisTighteningBracketsInkAndPreservesWinding() {
        val width = 200
        val height = 200
        val pixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        fillRect(pixels, width, height, x0 = 68, y0 = 84, x1 = 132, y1 = 116, argb = 0xFF000000.toInt())
        val ordered = listOf(Pt(59f, 57f), Pt(141f, 57f), Pt(141f, 143f), Pt(59f, 143f))

        val tightened = tightenOrthogonalCrossAxisQuad(
            argbPixels = pixels,
            stride = width,
            offsetX = 0,
            offsetY = 0,
            regionWidth = width,
            regionHeight = height,
            orderedQuad = ordered,
            isVertical = false,
            stripPad = 4,
        )
        assertTrue(nondegenerateCropQuad(tightened))
        assertEquals(59f, tightened[0].x, 1e-4f)
        assertEquals(141f, tightened[1].x, 1e-4f)
        assertEquals(141f, tightened[2].x, 1e-4f)
        assertEquals(59f, tightened[3].x, 1e-4f)
        assertEquals(tightened[0].y, tightened[1].y, 1e-4f)
        assertEquals(tightened[3].y, tightened[2].y, 1e-4f)
        assertTrue("Top edge ${tightened[0].y} should bracket ink with pad", tightened[0].y in 77f..81f)
        assertTrue("Bottom edge ${tightened[3].y} should bracket ink with pad", tightened[3].y in 118f..122f)
        val newWidth = tightened[1].x - tightened[0].x
        val newHeight = tightened[3].y - tightened[0].y
        assertTrue("Expected horizontal aspect after tightening: ${newWidth}x$newHeight", newHeight < newWidth)
    }

    @Test
    fun blankControlAndDarkBackgroundReturnOrderedQuadUnchanged() {
        val width = 200
        val height = 200
        val blank = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        val ordered = listOf(Pt(40f, 40f), Pt(120f, 40f), Pt(120f, 118f), Pt(40f, 118f))

        for (isVertical in listOf(true, false)) {
            assertNull(
                computeTightenedCrossAxisFractionBounds(blank, width, 0, 0, width, height, ordered, isVertical, 4),
            )
            assertSame(
                ordered,
                tightenOrthogonalCrossAxisQuad(blank, width, 0, 0, width, height, ordered, isVertical, 4),
            )
        }

        // Dark background (RGB 30,30,30 -> paperLum < 140) with white text strokes stays untouched.
        val darkBg = IntArray(width * height) { 0xFF1E1E1E.toInt() }
        fillRect(darkBg, width, height, x0 = 76, y0 = 52, x1 = 84, y1 = 104, argb = 0xFFFFFFFF.toInt())
        for (isVertical in listOf(true, false)) {
            assertNull(
                computeTightenedCrossAxisFractionBounds(darkBg, width, 0, 0, width, height, ordered, isVertical, 4),
            )
            assertSame(
                ordered,
                tightenOrthogonalCrossAxisQuad(darkBg, width, 0, 0, width, height, ordered, isVertical, 4),
            )
        }

        // Invalid dimensions and short pixel buffers safely skip tightening.
        assertSame(ordered, tightenOrthogonalCrossAxisQuad(IntArray(10), width, 0, 0, width, height, ordered, true, 4))
        assertSame(ordered, tightenOrthogonalCrossAxisQuad(blank, width, 0, 0, 1, height, ordered, true, 4))
    }

    @Test
    fun barControlEnforcesMinimumCenteredSpanAndEdgeClamping() {
        val width = 200
        val height = 200
        val pixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        // Thin 6px vertical bar centered at x=80 inside 80x78 box (crossLen=80 -> minSpan=max(28, 33.6)=33.6).
        fillRect(pixels, width, height, x0 = 77, y0 = 52, x1 = 83, y1 = 104, argb = 0xFF000000.toInt())
        val ordered = listOf(Pt(40f, 40f), Pt(120f, 40f), Pt(120f, 118f), Pt(40f, 118f))

        val tightened = tightenOrthogonalCrossAxisQuad(pixels, width, 0, 0, width, height, ordered, true, 4)
        val span = tightened[1].x - tightened[0].x
        val center = (tightened[0].x + tightened[1].x) * 0.5f
        assertEquals(0.42f * 80f, span, 1e-3f)
        assertTrue("Min-span interval should remain centered near x=80, got $center", abs(center - 80f) <= 1.5f)

        // Smaller box where 28f > 0.42f * crossLen (crossLen=50 -> minSpan=28f).
        val smallPixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        fillRect(smallPixels, width, height, x0 = 73, y0 = 55, x1 = 77, y1 = 95, argb = 0xFF000000.toInt())
        val smallOrdered = listOf(Pt(50f, 50f), Pt(100f, 50f), Pt(100f, 98f), Pt(50f, 98f))
        val smallTightened = tightenOrthogonalCrossAxisQuad(
            argbPixels = smallPixels,
            stride = width,
            offsetX = 0,
            offsetY = 0,
            regionWidth = width,
            regionHeight = height,
            orderedQuad = smallOrdered,
            isVertical = true,
            stripPad = 4,
        )
        assertEquals(28f, smallTightened[1].x - smallTightened[0].x, 1e-3f)

        // Bar flush against left edge shifts back inside [0, crossLen] preserving full minSpan.
        val edgePixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
        fillRect(edgePixels, width, height, x0 = 40, y0 = 52, x1 = 46, y1 = 104, argb = 0xFF000000.toInt())
        val edgeTightened = tightenOrthogonalCrossAxisQuad(edgePixels, width, 0, 0, width, height, ordered, true, 4)
        assertEquals(40f, edgeTightened[0].x, 1e-3f)
        assertEquals(0.42f * 80f, edgeTightened[1].x - edgeTightened[0].x, 1e-3f)
    }

    @Test
    fun tiltedQuadsTightenSymmetricallyAlongRotatedCrossAxis() {
        val width = 300
        val height = 300
        val cx = 150f
        val cy = 150f
        for (angleDeg in listOf(-20, 20)) {
            val angle = Math.toRadians(angleDeg.toDouble())
            for ((boxW, boxH, targetVertical) in listOf(
                Triple(90f, 84f, true),
                Triple(84f, 90f, false),
            )) {
                val raw = rectangle(cx = cx, cy = cy, width = boxW, height = boxH, angle = angle)
                val (ordered, _) = sortPnts(raw)
                val p0 = ordered[0]
                val p1 = ordered[1]
                val p2 = ordered[2]
                val p3 = ordered[3]
                val crossDx = if (targetVertical) {
                    ((p1.x - p0.x) + (p2.x - p3.x)) * 0.5
                } else {
                    ((p3.x - p0.x) + (p2.x - p1.x)) * 0.5
                }
                val crossDy = if (targetVertical) {
                    ((p1.y - p0.y) + (p2.y - p3.y)) * 0.5
                } else {
                    ((p3.y - p0.y) + (p2.y - p1.y)) * 0.5
                }
                val readDx = if (targetVertical) {
                    ((p3.x - p0.x) + (p2.x - p1.x)) * 0.5
                } else {
                    ((p1.x - p0.x) + (p2.x - p3.x)) * 0.5
                }
                val readDy = if (targetVertical) {
                    ((p3.y - p0.y) + (p2.y - p1.y)) * 0.5
                } else {
                    ((p1.y - p0.y) + (p2.y - p3.y)) * 0.5
                }
                val origCrossLen = hypot(crossDx, crossDy)
                val origReadLen = hypot(readDx, readDy)
                val cux = crossDx / origCrossLen
                val cuy = crossDy / origCrossLen
                val rux = readDx / origReadLen
                val ruy = readDy / origReadLen

                val pixels = IntArray(width * height) { 0xFFFFFFFF.toInt() }
                for (y in 0 until height) {
                    for (x in 0 until width) {
                        val dx = x - cx
                        val dy = y - cy
                        val projCross = dx * cux + dy * cuy
                        val projRead = dx * rux + dy * ruy
                        if (abs(projCross) <= 13.0 && abs(projRead) <= 34.0) {
                            pixels[y * width + x] = 0xFF000000.toInt()
                        }
                    }
                }

                val bounds = checkNotNull(
                    computeTightenedCrossAxisFractionBounds(
                        argbPixels = pixels,
                        stride = width,
                        offsetX = 0,
                        offsetY = 0,
                        regionWidth = width,
                        regionHeight = height,
                        orderedQuad = ordered,
                        isVertical = targetVertical,
                        stripPad = 4,
                    ),
                )
                assertTrue(
                    "Expected symmetric bounds at angle=$angleDeg isV=$targetVertical, got $bounds",
                    abs(bounds.first - (1f - bounds.second)) <= 0.03f,
                )

                val tightened = tightenOrthogonalCrossAxisQuad(
                    argbPixels = pixels,
                    stride = width,
                    offsetX = 0,
                    offsetY = 0,
                    regionWidth = width,
                    regionHeight = height,
                    orderedQuad = ordered,
                    isVertical = targetVertical,
                    stripPad = 4,
                )
                assertTrue(nondegenerateCropQuad(tightened))
                val newCenterX = tightened.sumOf { it.x.toDouble() } / 4.0
                val newCenterY = tightened.sumOf { it.y.toDouble() } / 4.0
                assertTrue(
                    "Tightened center drifted at angle=$angleDeg isV=$targetVertical",
                    hypot(newCenterX - cx, newCenterY - cy) <= 1.5,
                )
                val t0 = tightened[0]
                val t1 = tightened[1]
                val t2 = tightened[2]
                val t3 = tightened[3]
                val newCrossDx = if (targetVertical) {
                    ((t1.x - t0.x) + (t2.x - t3.x)) * 0.5
                } else {
                    ((t3.x - t0.x) + (t2.x - t1.x)) * 0.5
                }
                val newCrossDy = if (targetVertical) {
                    ((t1.y - t0.y) + (t2.y - t3.y)) * 0.5
                } else {
                    ((t3.y - t0.y) + (t2.y - t1.y)) * 0.5
                }
                val readEdgeA = if (targetVertical) edgeLen(t0, t3) else edgeLen(t0, t1)
                val readEdgeB = if (targetVertical) edgeLen(t1, t2) else edgeLen(t3, t2)
                val newReadLen = (readEdgeA + readEdgeB) * 0.5
                val newCrossLen = hypot(newCrossDx, newCrossDy)
                assertEquals(origReadLen, newReadLen, 1e-3)
                assertTrue(newCrossLen <= 0.78 * origCrossLen + 1e-3)
                assertTrue(newCrossLen >= maxOf(28.0, 0.42 * origCrossLen) - 1e-3)
                val cosSim = (newCrossDx * cux + newCrossDy * cuy) / newCrossLen
                assertTrue("Cross axis direction rotated at angle=$angleDeg: cos=$cosSim", cosSim > 0.9999)
            }
        }
    }

    private fun edgeLen(a: Pt, b: Pt): Double = hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble())

    private fun fillRect(pixels: IntArray, width: Int, height: Int, x0: Int, y0: Int, x1: Int, y1: Int, argb: Int) {
        val sx = x0.coerceIn(0, width)
        val sy = y0.coerceIn(0, height)
        val ex = x1.coerceIn(0, width)
        val ey = y1.coerceIn(0, height)
        for (y in sy until ey) {
            val row = y * width
            for (x in sx until ex) {
                pixels[row + x] = argb
            }
        }
    }

    private fun candidate(
        text: String = "えっ",
        direction: String = "v",
        probability: Float = 0.85f,
    ) = OcrOrthogonalCandidate(
        text = text,
        direction = direction,
        probability = probability,
        sourceQuad = listOf(Pt(10f, 10f), Pt(68f, 10f), Pt(68f, 60f), Pt(10f, 60f)),
    )

    private fun line() = TextLine(listOf(Pt(10f, 10f), Pt(68f, 10f), Pt(68f, 60f), Pt(10f, 60f)), 0.9f)

    private fun rectangle(cx: Float, cy: Float, width: Float, height: Float, angle: Double): List<Pt> {
        val ux = cos(angle).toFloat()
        val uy = sin(angle).toFloat()
        fun pt(x: Float, y: Float) = Pt(cx + x * ux - y * uy, cy + x * uy + y * ux)
        return listOf(
            pt(-width / 2f, -height / 2f),
            pt(width / 2f, -height / 2f),
            pt(width / 2f, height / 2f),
            pt(-width / 2f, height / 2f),
        )
    }

    private fun uniformExpand(source: List<Pt>, pad: Int, width: Int, height: Int): List<Pt> {
        val rect = Geometry.minAreaRect(source) ?: return source
        return rect.expand(pad.toFloat()).corners().map {
            Pt(it.x.coerceIn(0f, (width - 1).toFloat()), it.y.coerceIn(0f, (height - 1).toFloat()))
        }
    }

    private fun sortPnts(quad: List<Pt>): Pair<List<Pt>, Boolean> {
        val n = quad.size
        val norms = FloatArray(n * n)
        for (i in 0 until n) for (j in 0 until n) {
            val vx = quad[i].x - quad[j].x
            val vy = quad[i].y - quad[j].y
            norms[i * n + j] = hypot(vx.toDouble(), vy.toDouble()).toFloat()
        }
        val order = (0 until n * n).sortedBy { norms[it] }
        val best0 = order[8]
        val best1 = order[10]
        var l0x = quad[best0 / n].x - quad[best0 % n].x
        var l0y = quad[best0 / n].y - quad[best0 % n].y
        val l1x = quad[best1 / n].x - quad[best1 % n].x
        val l1y = quad[best1 / n].y - quad[best1 % n].y
        if (l0x * l1x + l0y * l1y < 0f) {
            l0x = -l0x
            l0y = -l0y
        }
        val sx = abs((l0x + l1x) / 2f)
        val sy = abs((l0y + l1y) / 2f)
        val isV = sx <= sy
        return if (isV) {
            val byY = quad.sortedBy { it.y }
            val first2 = listOf(byY[0], byY[1]).sortedBy { it.x }
            val last2 = listOf(byY[2], byY[3]).sortedBy { it.x }
            listOf(first2[0], first2[1], last2[1], last2[0]) to true
        } else {
            val byX = quad.sortedBy { it.x }
            val ls = listOf(byX[0], byX[1]).sortedBy { it.y }
            val rs = listOf(byX[2], byX[3]).sortedBy { it.y }
            listOf(ls[0], rs[0], rs[1], ls[1]) to false
        }
    }
}
