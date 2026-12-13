package li.joye.yakuyomi.engine

import kotlin.math.exp
import kotlin.math.ln
import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.lang.reflect.InvocationTargetException

class DetectorProbMapParityTest {

    private val sigmoidMethod = Detector.Companion::class.java.getDeclaredMethod(
        "sigmoidForThreshold",
        FloatArray::class.java,
        FloatArray::class.java,
        Int::class.javaPrimitiveType,
        Float::class.javaPrimitiveType,
    ).apply { isAccessible = true }

    private val linesMethod = Detector.Companion::class.java.getDeclaredMethod(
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

    private fun invokeSigmoid(src: FloatArray, dst: FloatArray, area: Int, thresh: Float) {
        sigmoidMethod.invoke(Detector.Companion, src, dst, area, thresh)
    }

    @Suppress("UNCHECKED_CAST")
    private fun invokeLinesFromProbMap(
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
    ): List<TextLine> = linesMethod.invoke(
        Detector.Companion,
        cfg,
        prob,
        gridW,
        gridH,
        ratio,
        origW,
        origH,
        binThresh,
        scoreThresh,
        unclip,
    ) as List<TextLine>

    @Test
    fun sigmoidForThresholdMatchesNaiveAtEdgeThresholdsBoundariesAndNonFiniteLogits() {
        val thresholds = floatArrayOf(0f, 1e-5f, 0.3f, 0.5f, 0.9999f, 1f, -0.25f, 1.25f, Float.NaN)
        for (thresh in thresholds) {
            val samples = mutableListOf(
                Float.NaN,
                Float.NEGATIVE_INFINITY,
                Float.POSITIVE_INFINITY,
                -0.0f,
                0.0f,
                -50f,
                -15f,
                -10f,
                -2f,
                -1f,
                -0.1f,
                0.1f,
                1f,
                2f,
                10f,
                50f,
            )
            if (thresh in 1e-5f..0.9999f) {
                val exactLogit = ln(thresh.toDouble() / (1.0 - thresh.toDouble())).toFloat()
                val logitLo = exactLogit - 0.05f
                for (anchor in floatArrayOf(exactLogit, logitLo)) {
                    var down = anchor
                    var up = anchor
                    samples += anchor
                    for (step in intArrayOf(1, 2, 5, 100)) {
                        down = Math.nextDown(down)
                        up = Math.nextUp(up)
                        samples += down
                        samples += up
                        samples += anchor - step * 1e-4f
                        samples += anchor + step * 1e-4f
                    }
                }
            }
            val src = samples.toFloatArray()
            val srcSnapshot = IntArray(src.size) { src[it].toRawBits() }
            val naive = FloatArray(src.size) { i -> 1f / (1f + exp(-src[i])) }

            // Out-of-place check (must never mutate src).
            val outOfPlace = FloatArray(src.size)
            invokeSigmoid(src, outOfPlace, src.size, thresh)
            assertArrayEquals(
                "Out-of-place sigmoid must not mutate src for thresh=$thresh",
                srcSnapshot,
                IntArray(src.size) { src[it].toRawBits() },
            )

            // In-place check.
            val inPlace = src.copyOf()
            invokeSigmoid(inPlace, inPlace, inPlace.size, thresh)

            for (i in src.indices) {
                assertEquals(
                    "In-place vs out-of-place mismatch at thresh=$thresh idx=$i raw=${src[i]}",
                    outOfPlace[i].toRawBits(),
                    inPlace[i].toRawBits(),
                )
                assertEquals(
                    "Threshold predicate mismatch at thresh=$thresh idx=$i raw=${src[i]}",
                    naive[i] > thresh,
                    outOfPlace[i] > thresh,
                )
                if (naive[i] > thresh) {
                    assertEquals(
                        "Above-threshold raw bits must match naive at thresh=$thresh idx=$i raw=${src[i]}",
                        naive[i].toRawBits(),
                        outOfPlace[i].toRawBits(),
                    )
                } else if (thresh !in 1e-5f..0.9999f) {
                    if (naive[i].isNaN()) {
                        assertTrue(outOfPlace[i].isNaN())
                    } else {
                        assertEquals(naive[i].toRawBits(), outOfPlace[i].toRawBits())
                    }
                }
            }
        }
    }

    @Test
    fun linesFromProbMapMatchesNaiveReferenceWithLargeComponentStackGrowthAnd2xAreaBuffer() {
        val gridW = 128
        val gridH = 128
        val area = gridW * gridH
        val random = Random(0xDB4E7)
        val cfg = DetectorConfig(dbBinThreshold = 0.5f, dbBoxThreshold = 0.6f, dbUnclipRatio = 2.0f)

        // Allocate 2 * area buffer simulating DBNet ch0 + ch1; fill ch1 tail with high positive logits.
        val dbOrig = FloatArray(2 * area) { idx ->
            if (idx >= area) 10f else -8f + random.nextFloat() * 7.5f
        }
        // Component 1: huge 90x70 block (6300 > 4096 pixels) forcing growable BFS stack expansion.
        for (y in 8 until 78) {
            for (x in 10 until 100) {
                dbOrig[y * gridW + x] = 0.8f + ((x + y) % 5) * 0.4f
            }
        }
        // Component 2: smaller separate rectangle near bottom with borderline logits + NaN/Inf holes.
        for (y in 95 until 115) {
            for (x in 20 until 70) {
                dbOrig[y * gridW + x] = 1.5f
            }
        }
        dbOrig[2 * gridW + 2] = Float.NaN
        dbOrig[2 * gridW + 3] = Float.NEGATIVE_INFINITY
        dbOrig[96 * gridW + 25] = Float.POSITIVE_INFINITY

        val tailBefore = IntArray(area) { dbOrig[area + it].toRawBits() }

        // Independent naive reference: full area FloatArray sigmoid.
        val naiveProb = FloatArray(area) { i -> 1f / (1f + exp(-dbOrig[i])) }
        val expected = invokeLinesFromProbMap(
            cfg, naiveProb, gridW, gridH, 0.5f, 256, 256,
            cfg.dbBinThreshold, cfg.dbBoxThreshold, cfg.dbUnclipRatio,
        )

        // Optimized in-place path on the 2 * area buffer.
        val dbInPlace = dbOrig.copyOf()
        invokeSigmoid(dbInPlace, dbInPlace, area, cfg.dbBinThreshold)
        val actual = invokeLinesFromProbMap(
            cfg, dbInPlace, gridW, gridH, 0.5f, 256, 256,
            cfg.dbBinThreshold, cfg.dbBoxThreshold, cfg.dbUnclipRatio,
        )

        assertEquals("Expected two detected components including >4096px block", 2, expected.size)
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) {
            assertEquals(
                "score raw bits mismatch at line=$i",
                expected[i].score.toRawBits(),
                actual[i].score.toRawBits(),
            )
            assertEquals(expected[i].quad.size, actual[i].quad.size)
            for (p in expected[i].quad.indices) {
                assertEquals(expected[i].quad[p].x.toRawBits(), actual[i].quad[p].x.toRawBits())
                assertEquals(expected[i].quad[p].y.toRawBits(), actual[i].quad[p].y.toRawBits())
            }
        }
        // Verify ch1 tail was never touched or scanned.
        assertArrayEquals(tailBefore, IntArray(area) { dbInPlace[area + it].toRawBits() })
    }

    @Test
    fun linesFromProbMapRejectsInvalidDimensionsAndLongOverflow() {
        val cfg = DetectorConfig()
        val prob = FloatArray(16)
        val invalidShapes = listOf(
            0 to 4,
            4 to 0,
            -2 to 4,
            5 to 4,
            Int.MAX_VALUE to 2,
        )
        for ((w, h) in invalidShapes) {
            try {
                invokeLinesFromProbMap(cfg, prob, w, h, 1f, 16, 16, 0.5f, 0.7f, 2.0f)
                fail("Expected IllegalArgumentException for grid ${w}x$h")
            } catch (e: InvocationTargetException) {
                assertTrue(
                    "Expected IllegalArgumentException for ${w}x$h, got ${e.targetException}",
                    e.targetException is IllegalArgumentException,
                )
            }
        }
    }

    @Test
    fun postprocessDoesNotMutateCallerOwnedDbArray() {
        val input = DetectorInput(FloatArray(0), ratio = 0.5f, w = 8, h = 8)
        val db = FloatArray(2 * 64) { i -> -3f + (i % 13) * 0.75f }
        val mask = FloatArray(64) { 0f }
        val expectedDbBits = IntArray(db.size) { db[it].toRawBits() }
        val cfg = DetectorConfig()

        // On pure JVM without Android Bitmap runtime, postprocess runs sigmoidForThreshold +
        // linesFromProbMap and then hits Android's stubbed Bitmap.createBitmap in segToMask.
        repeat(2) {
            try {
                Detector.postprocess(db, mask, 8, 8, input, 16, 16, cfg)
            } catch (e: RuntimeException) {
                assertTrue(
                    "Unexpected runtime exception before segToMask Bitmap stub: ${e.message}",
                    e.message?.contains("not mocked") == true,
                )
            }
            assertArrayEquals(
                "Detector.postprocess must never mutate caller-owned db",
                expectedDbBits,
                IntArray(db.size) { db[it].toRawBits() },
            )
        }
    }

    @Test
    fun dbnetLutMatchesExactScalarFormulaForAll256ChannelValues() {
        val lutField = ImageOps::class.java.getDeclaredField("DBNET_LUT").apply { isAccessible = true }
        val lut = lutField.get(ImageOps) as FloatArray
        assertEquals(256, lut.size)
        for (v in 0..255) {
            assertEquals("DBNET_LUT mismatch at $v", ((v / 127.5f) - 1f).toRawBits(), lut[v].toRawBits())
        }
    }
}
