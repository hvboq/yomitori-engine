package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random

class OcrHotPathParityTest {

    private fun allocateBareOcr(): Ocr {
        val unsafeClass = Class.forName("sun.misc.Unsafe")
        val theUnsafe = unsafeClass.getDeclaredField("theUnsafe").apply { isAccessible = true }.get(null)
        val allocateInstance = unsafeClass.getMethod("allocateInstance", Class::class.java)
        return allocateInstance.invoke(theUnsafe, Ocr::class.java) as Ocr
    }

    @Test
    fun ocrReflectionInvariantsHaveNoOverloadedDiagnosticMethods() {
        val methodsByName = Ocr::class.java.declaredMethods.groupBy { it.name }
        for (name in listOf(
            "pickParam",
            "expandQuad",
            "sortPnts",
            "transformedRegion",
            "unsharp",
            "stripToChwWithMargin",
            "infer",
        )) {
            val matches = methodsByName[name].orEmpty()
            assertEquals("Ocr.$name must not be overloaded (OcrDiagnosticProbe reflection invariant)", 1, matches.size)
        }
        assertNotNull(Ocr::class.java.getDeclaredField("ncnnHandle"))
        assertNotNull(Ocr::class.java.getDeclaredField("threads"))
        assertNotNull(Ocr::class.java.getDeclaredField("PE\$delegate"))
        val chwClass = Class.forName("li.joye.yakuyomi.engine.Ocr\$Chw")
        assertNotNull(chwClass.getDeclaredField("chw"))
        assertNotNull(chwClass.getDeclaredField("w"))
        assertNotNull(chwClass.getDeclaredField("h"))
    }

    @Test
    fun bicubicSampleIsBitIdenticalToScalarOracleAcrossFractionalEdgeAndZeroCases() {
        val ocr = allocateBareOcr()
        val bicubicSample = Ocr::class.java.getDeclaredMethod(
            "bicubicSample",
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
            Float::class.javaPrimitiveType,
        ).apply { isAccessible = true }

        val random = Random(20261208)
        for ((cw, ch) in listOf(2 to 2, 3 to 5, 16 to 12, 48 to 48)) {
            val px = IntArray(cw * ch) { (0xFF shl 24) or (random.nextInt() and 0x00FFFFFF) }
            val coords = mutableListOf(
                -2.5f to -1.25f,
                -0.01f to 0f,
                0f to 0f,
                0.5f to 0.5f,
                (cw - 1).toFloat() to (ch - 1).toFloat(),
                cw + 1.3f to ch + 0.7f,
            )
            repeat(200) {
                coords += (random.nextFloat() * (cw + 4) - 2f) to (random.nextFloat() * (ch + 4) - 2f)
            }
            for ((sx, sy) in coords) {
                val expected = scalarBicubicSample(px, cw, ch, sx, sy)
                val actual = bicubicSample.invoke(ocr, px, cw, ch, sx, sy) as Int
                assertEquals("bicubicSample mismatch (${cw}x$ch @ $sx,$sy)", expected, actual)
            }
        }

        // Explicit signed-zero normalization check: all-zero RGB with negative outer cubic weights.
        val zeros = IntArray(16) { 0xFF000000.toInt() }
        for (sx in listOf(0.1f, 0.25f, 0.5f, 0.75f, 1.33f, 2.9f)) {
            for (sy in listOf(0.1f, 0.5f, 1.66f, 2.2f)) {
                val expected = scalarBicubicSample(zeros, 4, 4, sx, sy)
                val actual = bicubicSample.invoke(ocr, zeros, 4, 4, sx, sy) as Int
                assertEquals("zero-pixel bicubic mismatch ($sx,$sy)", expected, actual)
            }
        }
    }

    @Test
    fun unsharpIsBitIdenticalToUnsplitReferenceAcrossBorderAndInteriorDimensions() {
        val ocr = allocateBareOcr()
        val unsharp = Ocr::class.java.getDeclaredMethod(
            "unsharp",
            IntArray::class.java,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        ).apply { isAccessible = true }

        val random = Random(991122)
        val widths = listOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 48, 317)
        val heights = listOf(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 48)
        for (w in widths) {
            for (h in heights) {
                if (w > 48 && h > 9 && h != 48) continue
                val input = IntArray(w * h) { random.nextInt() }
                val expected = originalUnsharp(input.copyOf(), w, h)
                val actual = input.copyOf()
                unsharp.invoke(ocr, actual, w, h)
                assertArrayEquals("unsharp mismatch for ${w}x$h", expected, actual)
            }
        }
    }

    @Test
    fun ocrNormLutMatchesExactRawFloatBitsForAll256ByteValues() {
        val field = Ocr::class.java.getDeclaredField("OCR_NORM_LUT").apply { isAccessible = true }
        val lut = field.get(null) as FloatArray
        assertEquals(256, lut.size)
        for (v in 0..255) {
            val expected = (v - 127.5f) / 127.5f
            assertEquals("OCR_NORM_LUT[$v] raw bits mismatch", expected.toRawBits(), lut[v].toRawBits())
        }
    }

    @Test
    fun punctuationVerifiersMatchExpectedBehaviorAcrossSeededVariations() {
        val random = Random(774411)
        val white = -1
        val black = 0xFF000000.toInt()

        // 1. Horizontal terminal circle parity across varying circle sizes, gaps, and random noise outside circle.
        for (trial in 0 until 24) {
            val width = 140 + trial * 4
            val height = 48
            val px = IntArray(width * height) { white }
            for (x in 12..88 step 14) {
                for (y in 8..39) for (dx in 0..3) px[y * width + x + dx] = black
            }
            val cx = 104 + (trial % 5)
            val cy = 34 + (trial % 3)
            val r = 4 + (trial % 2)
            for (y in cy - r..cy + r) {
                for (x in cx - r..cx + r) {
                    val d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy)
                    if (d2 in ((r - 1) * (r - 1) + 1)..(r * r + 1)) {
                        px[y * width + x] = black
                    }
                }
            }
            val found = OcrTerminalPunctuation.findCircle(px, width, height)
            assertNotNull("Expected terminal circle on trial $trial", found)
            val circle = checkNotNull(found)
            assertTrue(circle.left in (cx - r - 1)..(cx - r + 1))
            assertTrue(circle.right in (cx + r - 1)..(cx + r + 1))
            val erased = OcrTerminalPunctuation.withoutCircle(px, circle)
            for (idx in circle.componentPixels) assertEquals(white, erased[idx])
        }

        // 2. Stemmed ring context verifier parity across shifted stem/ring positions and negative controls.
        for (shift in 0..5) {
            val width = 160
            val height = 48
            val px = IntArray(width * height) { white }
            for (x in listOf(14, 30, 52, 74)) {
                for (y in 8..40) for (dx in 0..3) px[y * width + x + dx] = black
            }
            val ringLeft = 92 + shift * 2
            val ringTop = 28
            val ringRight = ringLeft + 10
            val ringBottom = 39
            for (x in ringLeft..ringRight) {
                px[ringTop * width + x] = black
                px[ringBottom * width + x] = black
            }
            for (y in ringTop..ringBottom) {
                px[y * width + ringLeft] = black
                px[y * width + ringRight] = black
            }
            // Thin upper shaft attached to right edge of ring.
            for (y in 6..ringTop) {
                px[y * width + ringRight] = black
                px[y * width + ringRight - 1] = black
            }
            assertTrue(
                "Expected stemmed ring at shift=$shift",
                hasLowerTerminalRingWithUpperStem(px, width, height),
            )
            // Break the shaft into a wide block -> must reject.
            for (y in 6..18) for (x in ringLeft..ringRight) px[y * width + x] = black
            assertTrue(
                "Wide upper block must reject at shift=$shift",
                !hasLowerTerminalRingWithUpperStem(px, width, height),
            )
        }

        // 3. Vertical wave-dash fuzz over random valid S-wave parameters and random off-white paper.
        for (trial in 0 until 20) {
            val width = 170
            val height = 48
            val paper = 246 + random.nextInt(10)
            val bg = (0xFF shl 24) or (paper shl 16) or (paper shl 8) or paper
            val px = IntArray(width * height) { bg }
            for (x in listOf(12, 30, 52, 76, 94)) {
                for (y in 6..41) for (dx in 0..3) px[y * width + x + dx] = black
            }
            val waveLeft = 106 + random.nextInt(12)
            val span = 24 + random.nextInt(12)
            val amp = 3.8 + random.nextDouble() * 2.5
            for (i in 0 until span) {
                val t = i.toDouble() / (span - 1)
                val cy = (24.0 + amp * sin(2.0 * Math.PI * t)).roundToInt()
                for (dy in -1..1) px[(cy + dy) * width + waveLeft + i] = black
            }
            val wave = OcrVerticalPunctuation.findTrailingWaveDash(px, width, height)
            assertNotNull("Expected vertical S-wave on fuzz trial $trial (paper=$paper)", wave)
        }
    }

    private fun scalarBicubicSample(px: IntArray, cw: Int, ch: Int, sx: Float, sy: Float): Int {
        val a = -0.75f
        val fx = floor(sx).toInt()
        val fy = floor(sy).toInt()
        var r = 0f
        var g = 0f
        var b = 0f
        for (my in -1..2) {
            val wy = scalarCubicW(sy - (fy + my), a)
            val rowBase = (fy + my).coerceIn(0, ch - 1) * cw
            var rr = 0f
            var gg = 0f
            var bb = 0f
            for (mx in -1..2) {
                val wx = scalarCubicW(sx - (fx + mx), a)
                val p = px[rowBase + (fx + mx).coerceIn(0, cw - 1)]
                rr += wx * ((p shr 16) and 0xFF)
                gg += wx * ((p shr 8) and 0xFF)
                bb += wx * (p and 0xFF)
            }
            r += wy * rr
            g += wy * gg
            b += wy * bb
        }
        return (0xFF shl 24) or
            (r.roundToInt().coerceIn(0, 255) shl 16) or
            (g.roundToInt().coerceIn(0, 255) shl 8) or
            b.roundToInt().coerceIn(0, 255)
    }

    private fun scalarCubicW(t: Float, a: Float): Float {
        val x = abs(t)
        return when {
            x <= 1f -> ((a + 2f) * x - (a + 3f)) * x * x + 1f
            x < 2f -> ((a * x - 5f * a) * x + 8f * a) * x - 4f * a
            else -> 0f
        }
    }

    private fun originalUnsharp(px: IntArray, w: Int, h: Int): IntArray {
        val n = w * h
        if (n == 0) return px
        val amount = 1.6f
        val k0 = 0.3434f
        val k1 = 0.2428f
        val k2 = 0.0855f
        for (shift in intArrayOf(16, 8, 0)) {
            val ch = FloatArray(n)
            for (i in 0 until n) ch[i] = ((px[i] shr shift) and 0xFF).toFloat()
            val tmp = FloatArray(n)
            for (y in 0 until h) {
                val row = y * w
                for (x in 0 until w) {
                    tmp[row + x] = k2 * ch[row + max(0, x - 2)] + k1 * ch[row + max(0, x - 1)] +
                        k0 * ch[row + x] + k1 * ch[row + min(w - 1, x + 1)] + k2 * ch[row + min(w - 1, x + 2)]
                }
            }
            for (y in 0 until h) {
                val row = y * w
                val rm2 = max(0, y - 2) * w
                val rm1 = max(0, y - 1) * w
                val rp1 = min(h - 1, y + 1) * w
                val rp2 = min(h - 1, y + 2) * w
                for (x in 0 until w) {
                    val blur = k2 * tmp[rm2 + x] + k1 * tmp[rm1 + x] + k0 * tmp[row + x] +
                        k1 * tmp[rp1 + x] + k2 * tmp[rp2 + x]
                    val orig = ch[row + x]
                    val v = (orig + amount * (orig - blur)).coerceIn(0f, 255f).toInt()
                    val i = row + x
                    px[i] = (px[i] and (0xFF shl shift).inv()) or (v shl shift)
                }
            }
        }
        return px
    }
}
