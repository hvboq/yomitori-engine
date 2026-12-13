package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import kotlin.random.Random

@OptIn(InternalEngineApi::class)
class Cycle2InferenceCoreParityTest {

    @Test
    fun minAreaRectFromPackedMatchesMinAreaRectBitForBitAcrossDegenerateAndRandomSets() {
        assertNull(Geometry.minAreaRectFromPacked(IntArray(0), 0))
        assertNull(Geometry.minAreaRectFromPacked(intArrayOf((5 shl 16) or 7), 1))

        // 2-point component (unsorted ascending and descending)
        for (pair in listOf(listOf(10 to 20, 40 to 65), listOf(40 to 65, 10 to 20), listOf(15 to 15, 15 to 80))) {
            val pts = pair.map { (x, y) -> Pt(x.toFloat(), y.toFloat()) }
            val packed = IntArray(pair.size) { i -> (pair[i].first shl 16) or pair[i].second }
            val expected = checkNotNull(Geometry.minAreaRect(pts))
            val actual = checkNotNull(Geometry.minAreaRectFromPacked(packed, pair.size))
            assertRotRectBitExact(expected, actual)
        }

        // Random point clouds including duplicates, collinear clusters, and large coordinates up to 4096
        val rng = Random(20261212)
        repeat(80) { trial ->
            val count = rng.nextInt(3, 250)
            val baseX = rng.nextInt(0, 3000)
            val baseY = rng.nextInt(0, 3000)
            val coords = List(count) {
                val dx = if (trial % 7 == 0) it % 19 else rng.nextInt(0, 220)
                val dy = if (trial % 7 == 0) (it % 19) * 2 else rng.nextInt(0, 220)
                (baseX + dx) to (baseY + dy)
            }
            val pts = coords.map { (x, y) -> Pt(x.toFloat(), y.toFloat()) }
            val packed = IntArray(count) { i -> (coords[i].first shl 16) or coords[i].second }
            val expected = Geometry.minAreaRect(pts)
            val actual = Geometry.minAreaRectFromPacked(packed, count)
            if (expected == null) {
                assertNull(actual)
            } else {
                assertNotNull(actual)
                assertRotRectBitExact(expected, actual!!)
            }
        }
    }

    @Test
    fun linesFromProbMapPackedMatchesReferenceDfsSumAndQuadsBitForBit() {
        val method = Detector.Companion::class.java.getDeclaredMethod(
            "linesFromProbMap",
            DetectorConfig::class.java,
            FloatArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
        ).apply { isAccessible = true }

        val gridW = 96
        val gridH = 80
        val prob = FloatArray(gridW * gridH)
        val rng = Random(424242)
        // Component 1: touching top-left border
        for (y in 0..14) for (x in 0..28) {
            prob[y * gridW + x] = 0.65f + rng.nextFloat() * 0.30f
        }
        // Component 2: diagonal tilted ribbon with interior hole
        for (t in 0..35) {
            val cx = 20 + t
            val cy = 25 + t
            for (dy in -4..4) for (dx in -4..4) {
                if (t in 14..18 && dx in -1..1 && dy in -1..1) continue
                val x = (cx + dx).coerceIn(0, gridW - 1)
                val y = (cy + dy).coerceIn(0, gridH - 1)
                prob[y * gridW + x] = 0.70f + rng.nextFloat() * 0.28f
            }
        }
        // Component 3: touching right/bottom border
        for (y in 60 until gridH) for (x in 72 until gridW) {
            prob[y * gridW + x] = 0.80f + rng.nextFloat() * 0.15f
        }

        val cfg = DetectorConfig(dbBinThreshold = 0.5f, dbBoxThreshold = 0.7f, dbUnclipRatio = 2.3f)
        @Suppress("UNCHECKED_CAST")
        val actual = method.invoke(
            Detector.Companion,
            cfg,
            prob,
            gridW,
            gridH,
            0.5f,
            gridW * 2,
            gridH * 2,
            cfg.dbBinThreshold,
            cfg.dbBoxThreshold,
            cfg.dbUnclipRatio,
        ) as List<TextLine>

        val expected = referenceLinesFromProbMap(
            cfg,
            prob,
            gridW,
            gridH,
            0.5f,
            gridW * 2,
            gridH * 2,
            cfg.dbBinThreshold,
            cfg.dbBoxThreshold,
            cfg.dbUnclipRatio,
        )

        assertEquals(3, actual.size)
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) {
            assertEquals(expected[i].score.toRawBits(), actual[i].score.toRawBits())
            for (corner in 0 until 4) {
                assertEquals(expected[i].quad[corner].x.toRawBits(), actual[i].quad[corner].x.toRawBits())
                assertEquals(expected[i].quad[corner].y.toRawBits(), actual[i].quad[corner].y.toRawBits())
            }
        }
    }

    private fun assertRotRectBitExact(expected: RotRect, actual: RotRect) {
        assertEquals(expected.cx.toRawBits(), actual.cx.toRawBits())
        assertEquals(expected.cy.toRawBits(), actual.cy.toRawBits())
        assertEquals(expected.ux.toRawBits(), actual.ux.toRawBits())
        assertEquals(expected.uy.toRawBits(), actual.uy.toRawBits())
        assertEquals(expected.w.toRawBits(), actual.w.toRawBits())
        assertEquals(expected.h.toRawBits(), actual.h.toRawBits())
        val ec = expected.corners()
        val ac = actual.corners()
        for (i in ec.indices) {
            assertEquals(ec[i].x.toRawBits(), ac[i].x.toRawBits())
            assertEquals(ec[i].y.toRawBits(), ac[i].y.toRawBits())
        }
    }

    private fun referenceLinesFromProbMap(
        cfg: DetectorConfig,
        prob: FloatArray,
        gridW: Int,
        gridH: Int,
        ratio: Float,
        origW: Int,
        origH: Int,
        binThresh: Float,
        scoreThresh: Float,
        unclip: Float,
    ): List<TextLine> {
        val area = gridW * gridH
        val visited = BooleanArray(area)
        var stack = IntArray(minOf(area, 4096))
        val out = ArrayList<TextLine>()
        val boundary = ArrayList<Pt>()
        for (seed in 0 until area) {
            if (visited[seed] || !(prob[seed] > binThresh)) continue
            var sp = 0
            stack[sp++] = seed
            visited[seed] = true
            boundary.clear()
            var sum = 0f
            var cnt = 0
            while (sp > 0) {
                val idx = stack[--sp]
                val x = idx % gridW
                val y = idx / gridW
                sum += prob[idx]
                cnt++
                var isBoundary = false
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        if (dx == 0 && dy == 0) continue
                        val nx = x + dx
                        val ny = y + dy
                        if (nx in 0 until gridW && ny in 0 until gridH) {
                            val nidx = ny * gridW + nx
                            if (prob[nidx] > binThresh) {
                                if (!visited[nidx]) {
                                    visited[nidx] = true
                                    if (sp == stack.size) stack = stack.copyOf(minOf(area, stack.size * 2))
                                    stack[sp++] = nidx
                                }
                            } else if (dx == 0 || dy == 0) {
                                isBoundary = true
                            }
                        } else if (dx == 0 || dy == 0) {
                            isBoundary = true
                        }
                    }
                }
                if (isBoundary) boundary.add(Pt(x.toFloat(), y.toFloat()))
            }
            val score = if (cnt > 0) sum / cnt else 0f
            if (score < scoreThresh) continue
            val rect = Geometry.minAreaRect(boundary) ?: continue
            if (kotlin.math.min(rect.w, rect.h) < cfg.minSide) continue
            val quad = rect.unclip(unclip).corners().map {
                Pt((it.x / ratio).coerceIn(0f, origW.toFloat()), (it.y / ratio).coerceIn(0f, origH.toFloat()))
            }
            out.add(TextLine(quad, score))
        }
        return out
    }

    @Test
    fun inpaintAotRetainsFiveArgCompatAndUnserializedLockOption() {
        val compat = NcnnBackend::class.java.getDeclaredMethod(
            "inpaintAot",
            Long::class.javaPrimitiveType,
            FloatArray::class.java,
            FloatArray::class.java,
            Int::class.javaPrimitiveType,
            FloatArray::class.java,
        )
        val unserialized = NcnnBackend::class.java.getDeclaredMethod(
            "inpaintAot",
            Long::class.javaPrimitiveType,
            FloatArray::class.java,
            FloatArray::class.java,
            Int::class.javaPrimitiveType,
            FloatArray::class.java,
            Boolean::class.javaPrimitiveType,
        )
        assertNotNull(compat)
        assertNotNull(unserialized)
        assertEquals(false, NcnnBackend.forward(serialize = false, lowPriority = false, hook = null) { NcnnBackend.holdsNcnnLock() })
        assertEquals(true, NcnnBackend.forward(serialize = true, lowPriority = false, hook = null) { NcnnBackend.holdsNcnnLock() })
    }
}
