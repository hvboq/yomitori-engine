package li.joye.yakuyomi.engine

import kotlin.math.roundToInt
import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Test

class ImageOpsMemoryParityTest {
    @Test
    fun reusedScratchPlanesMatchOriginalUnsharpIncludingAlphaAndPadding() {
        val random = Random(481)
        for ((w, h) in listOf(1 to 1, 1 to 17, 19 to 1, 3 to 5, 31 to 27)) {
            val stride = w + 7
            for (amount in listOf(0f, 0.5f, 1.5f, 3f)) {
                val input = IntArray(stride * (h + 3)) { random.nextInt() }
                val expected = originalUnsharp(input.copyOf(), stride, w, h, amount)
                val actual = input.copyOf()
                val method = ImageOps::class.java.getDeclaredMethod(
                    "unsharp", IntArray::class.java, Int::class.javaPrimitiveType,
                    Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Float::class.javaPrimitiveType,
                ).apply { isAccessible = true }
                method.invoke(ImageOps, actual, stride, w, h, amount)
                assertArrayEquals("${w}x$h amount=$amount", expected, actual)
            }
        }
    }

    // Independent snapshot of the previous three-plane/channel implementation. This checks exact
    // pixel parity, including edge replication, Float rounding, alpha and unused padded rows/columns.
    private fun originalUnsharp(px: IntArray, stride: Int, nw: Int, nh: Int, amount: Float): IntArray {
        val weights = floatArrayOf(0.02763f, 0.06630f, 0.12383f, 0.18018f, 0.20416f, 0.18018f, 0.12383f, 0.06630f, 0.02763f)
        for (shift in listOf(16, 8, 0)) {
            val orig = FloatArray(nw * nh)
            val tmp = FloatArray(nw * nh)
            val blur = FloatArray(nw * nh)
            for (y in 0 until nh) for (x in 0 until nw) orig[y * nw + x] = ((px[y * stride + x] shr shift) and 0xFF).toFloat()
            for (y in 0 until nh) for (x in 0 until nw) {
                var sum = 0f
                for (k in -4..4) sum += orig[y * nw + (x + k).coerceIn(0, nw - 1)] * weights[k + 4]
                tmp[y * nw + x] = sum
            }
            for (y in 0 until nh) for (x in 0 until nw) {
                var sum = 0f
                for (k in -4..4) sum += tmp[(y + k).coerceIn(0, nh - 1) * nw + x] * weights[k + 4]
                blur[y * nw + x] = sum
            }
            for (y in 0 until nh) for (x in 0 until nw) {
                val i = y * nw + x
                val value = (orig[i] + amount * (orig[i] - blur[i])).roundToInt().coerceIn(0, 255)
                val dest = y * stride + x
                px[dest] = (px[dest] and (0xFF shl shift).inv()) or (value shl shift)
            }
        }
        return px
    }
}
