package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

@OptIn(InternalEngineApi::class)
class AidokuInferenceCoreStagesTest {

    @Test
    fun readingQuadOrdersHorizontalAndVerticalBoxesDeterministically() {
        val horizontal = listOf(
            Pt(120f, 52f),
            Pt(20f, 50f),
            Pt(20f, 20f),
            Pt(120f, 22f),
        )
        val orderedH = AidokuDirectionGeometry.readingQuad(horizontal)
        assertNotNull(orderedH)
        assertEquals(20f, orderedH!![0].x, 1e-3f)
        assertEquals(20f, orderedH[0].y, 1e-3f)
        assertEquals(120f, orderedH[1].x, 1e-3f)
        assertEquals(120f, orderedH[2].x, 1e-3f)
        assertEquals(20f, orderedH[3].x, 1e-3f)

        val vertical = listOf(
            Pt(40f, 180f),
            Pt(70f, 180f),
            Pt(70f, 30f),
            Pt(40f, 30f),
        )
        val orderedV = AidokuDirectionGeometry.readingQuad(vertical)
        assertNotNull(orderedV)
        // Vertical readingQuad orders [TL, TR, BR, BL].
        assertEquals(40f, orderedV!![0].x, 1e-3f)
        assertEquals(30f, orderedV[0].y, 1e-3f)
        assertEquals(70f, orderedV[1].x, 1e-3f)
        assertEquals(30f, orderedV[1].y, 1e-3f)
        assertEquals(70f, orderedV[2].x, 1e-3f)
        assertEquals(180f, orderedV[2].y, 1e-3f)
    }

    @Test
    fun aidokuDbPostprocessorDecodesUnclippedBoxesFromProbabilityMap() {
        val mapW = 128
        val mapH = 128
        val prob = FloatArray(mapW * mapH) { 0.02f }
        for (y in 40 until 54) {
            for (x in 20 until 96) {
                prob[y * mapW + x] = 0.94f
            }
        }
        val lines = AidokuDbPostprocessor.decode(
            prob = prob,
            mapWidth = mapW,
            mapHeight = mapH,
            mapStride = mapW,
            sourceWidth = 256,
            sourceHeight = 256,
            threshold = 0.3,
            boxThreshold = 0.6,
            unclipRatio = 1.5,
        )
        assertEquals(1, lines.size)
        assertTrue(lines[0].score > 0.9f)
        assertEquals("h", lines[0].direction)
        val minX = lines[0].quad.minOf { it.x }
        val maxX = lines[0].quad.maxOf { it.x }
        val minY = lines[0].quad.minOf { it.y }
        val maxY = lines[0].quad.maxOf { it.y }
        // Source coordinates are 2x map coordinates with unclip expansion beyond [40..192, 80..108].
        assertTrue("Expected unclipped minX < 40, got $minX", minX < 40f)
        assertTrue("Expected unclipped maxX > 190, got $maxX", maxX > 190f)
        assertTrue("Expected unclipped minY < 80, got $minY", minY < 80f)
        assertTrue("Expected unclipped maxY > 106, got $maxY", maxY > 106f)
    }

    @Test
    fun aidokuLayoutDetectorDecodesTopQueriesAndWeakBalloons() {
        val numQueries = 300
        val numClasses = 5
        val boxes = FloatArray(numQueries * 4) { 0.5f }
        val logits = FloatArray(numQueries * numClasses) { -8.0f }

        // Query 7: strong balloon (class index 2 -> BALLOON, score ~ 0.95)
        boxes[7 * 4 + 0] = 0.5f
        boxes[7 * 4 + 1] = 0.25f
        boxes[7 * 4 + 2] = 0.25f
        boxes[7 * 4 + 3] = 0.25f
        logits[7 * numClasses + 2] = 3.0f

        // Query 19: weak balloon (class index 2, sigmoid(-1.5) ≈ 0.182 < 0.40 -> WEAK_BALLOON)
        boxes[19 * 4 + 0] = 0.25f
        boxes[19 * 4 + 1] = 0.75f
        boxes[19 * 4 + 2] = 0.15f
        boxes[19 * 4 + 3] = 0.2f
        logits[19 * numClasses + 2] = -1.5f

        // Query 42: strong text (class index 0 -> TEXT)
        boxes[42 * 4 + 0] = 0.6f
        boxes[42 * 4 + 1] = 0.6f
        boxes[42 * 4 + 2] = 0.1f
        boxes[42 * 4 + 3] = 0.25f
        logits[42 * numClasses + 0] = 2.5f

        val regions = AidokuLayoutDetector.decode(
            boxes = boxes,
            logits = logits,
            width = 1000,
            height = 2000,
        )
        assertEquals(3, regions.size)
        val strongBalloon = regions.first { it.kind == AidokuLayoutKind.BALLOON }
        assertEquals(375.0, strongBalloon.bounds.minX, 1e-3)
        assertEquals(250.0, strongBalloon.bounds.minY, 1e-3)
        assertEquals(625.0, strongBalloon.bounds.maxX, 1e-3)
        assertEquals(750.0, strongBalloon.bounds.maxY, 1e-3)

        val weakBalloon = regions.first { it.kind == AidokuLayoutKind.WEAK_BALLOON }
        assertTrue(weakBalloon.score in 0.05f..0.40f)

        val textRegion = regions.first { it.kind == AidokuLayoutKind.TEXT }
        assertTrue(textRegion.score > 0.9f)
    }

    @Test
    fun ppocrResizeDimensionsRespectMaxSideLimitAndStride32Canvas() {
        val dims = ImageOps.ppocrResizeDimensions(1600, 2400, 1120)
        assertEquals(1120, dims.resizedH)
        assertEquals(768, dims.resizedW)
        assertEquals(1120, dims.canvasH)
        assertEquals(768, dims.canvasW)
        assertEquals(0, dims.canvasW % 32)
        assertEquals(0, dims.canvasH % 32)

        val small = ImageOps.ppocrResizeDimensions(750, 1000, 1120)
        assertEquals(750, small.resizedW)
        assertEquals(1000, small.resizedH)
        assertEquals(768, small.canvasW)
        assertEquals(1024, small.canvasH)

        val i0 = IntArray(50)
        val i1 = IntArray(50)
        val t = FloatArray(50)
        ImageOps.bilinearAxisRamp(100, 50, i0, i1, t)
        // align_corners=false: dst 0 -> (0.5 * 2.0) - 0.5 = 0.5 -> i0=0, i1=1, t=0.5
        assertEquals(0, i0[0])
        assertEquals(1, i1[0])
        assertTrue(abs(t[0] - 0.5f) < 1e-5f)
    }
}
