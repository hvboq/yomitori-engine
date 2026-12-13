package li.joye.yakuyomi.engine

import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class BinaryMaskDilationTest {
    @Test
    fun `all small binary masks match an independent square neighborhood oracle`() {
        for (width in 1..3) {
            for (height in 1..3) {
                val area = width * height
                for (bits in 0 until (1 shl area)) {
                    val pixels = IntArray(area) { index ->
                        if (((bits ushr index) and 1) != 0) 0x000000FF else 0x7FFF0000
                    }
                    for (radius in intArrayOf(-1, 0, 1, 2, 4, Int.MAX_VALUE)) {
                        assertMatchesOracle(pixels, width, height, radius)
                    }
                }
            }
        }
    }

    @Test
    fun `threshold uses only the low byte and positive dilation normalizes opacity`() {
        val pixels = intArrayOf(
            0x0000007F, 0x00000080, 0x7FFFFFFF, 0x7FFF0000,
            0x0000FF00, 0x00000000, 0x7F00007E, 0x7FFF0080,
            0x000000FF, 0x7FFF007F, 0x7F00FF00, 0x7F000081,
        )
        for (radius in intArrayOf(1, 2, 8, Int.MAX_VALUE)) {
            assertMatchesOracle(pixels, 4, 3, radius)
        }
    }

    @Test
    fun `single rows columns and huge radii keep clipped borders exact`() {
        val shapes = listOf(1 to 1, 1 to 17, 19 to 1, 2 to 11, 13 to 2, 7 to 9)
        for ((width, height) in shapes) {
            val area = width * height
            for (position in listOf(0, area / 2, area - 1)) {
                val pixels = IntArray(area) { OPAQUE_BLACK }
                pixels[position] = 0x00000080
                for (radius in intArrayOf(1, 2, 12, maxOf(width, height), Int.MAX_VALUE)) {
                    assertMatchesOracle(pixels, width, height, radius)
                }
            }
            assertMatchesOracle(IntArray(area) { OPAQUE_BLACK }, width, height, Int.MAX_VALUE)
        }
    }

    @Test
    fun `seeded sparse and dense masks match the full two dimensional oracle`() {
        val random = Random(0x42696E)
        for ((width, height) in listOf(129 to 191, 257 to 389)) {
            for (dense in listOf(false, true)) {
                val pixels = IntArray(width * height) {
                    val on = if (dense) random.nextInt(4) != 0 else random.nextInt(97) == 0
                    val blue = if (on) random.nextInt(128, 256) else random.nextInt(128)
                    (random.nextInt() and -256) or blue
                }
                for (radius in intArrayOf(1, 3, 12, 24)) {
                    assertMatchesOracle(pixels, width, height, radius)
                }
            }
        }
    }

    @Test
    fun `trailing pixels and every pixel of a nonpositive radius stay untouched`() {
        val pixels = intArrayOf(0x0000007F, 0x00000080, OPAQUE_BLACK, 0x7F000001, 0x7FFFFFFF, 0x12345678)
        for (radius in intArrayOf(1, 3, Int.MAX_VALUE)) {
            val result = assertMatchesOracle(pixels, 2, 2, radius)
            assertArrayEquals(pixels.copyOfRange(4, 6), result.copyOfRange(4, 6))
        }
        for (radius in intArrayOf(Int.MIN_VALUE, -1, 0)) {
            val result = pixels.copyOf()
            dilateBinaryMask(result, 2, 2, radius)
            assertArrayEquals(pixels, result)
            // The original no-op returned before looking at dimensions.
            dilateBinaryMask(result, Int.MAX_VALUE, Int.MAX_VALUE, radius)
            assertArrayEquals(pixels, result)
        }
    }

    @Test
    fun `positive radius validates the active extent before allocating scratch`() {
        val pixels = intArrayOf(0x12345678)
        for ((width, height) in listOf(0 to 1, 1 to 0, -1 to 1, 2 to 1, Int.MAX_VALUE to Int.MAX_VALUE)) {
            assertThrows(IllegalArgumentException::class.java) { dilateBinaryMask(pixels, width, height, 1) }
            assertEquals(0x12345678, pixels.single())
        }
    }

    @Test
    fun `ring buffer wrap boundaries match the independent oracle`() {
        val random = Random(0x52494E47)
        val width = 23
        for (radius in intArrayOf(1, 2, 5, 12)) {
            for (height in intArrayOf(2 * radius, 2 * radius + 1, 2 * radius + 2, 4 * radius + 3)) {
                val pixels = IntArray(width * height) { index ->
                    val on = random.nextInt(19) == 0
                    val blue = if (on) random.nextInt(128, 256) else random.nextInt(128)
                    (random.nextInt() and -256) or blue
                }
                // Force impulses right on ring wrap rows and border rows.
                for (row in intArrayOf(0, radius, 2 * radius - 1, height - 1)) {
                    if (row in 0 until height) {
                        pixels[row * width + (row % width)] = 0x000000FF
                    }
                }
                assertMatchesOracle(pixels, width, height, radius)
            }
        }
    }

    @Test
    fun `realistic 1200x1600 page impulses match analytical dilated rectangles`() {
        val width = 1200
        val height = 1600
        val radius = 12
        val impulses = listOf(
            0 to 0,
            width - 1 to 0,
            0 to height - 1,
            width - 1 to height - 1,
            600 to 0,
            0 to 800,
            width - 1 to 800,
            600 to height - 1,
            317 to 24,
            419 to 25,
            521 to 26,
            623 to 50,
            731 to 800,
        )
        val pixels = IntArray(width * height) { OPAQUE_BLACK }
        for ((ix, iy) in impulses) {
            pixels[iy * width + ix] = 0x00000080
        }
        dilateBinaryMask(pixels, width, height, radius)
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                var expectedOn = false
                for ((ix, iy) in impulses) {
                    if (kotlin.math.abs(x - ix) <= radius && kotlin.math.abs(y - iy) <= radius) {
                        expectedOn = true
                        break
                    }
                }
                val expected = if (expectedOn) OPAQUE_WHITE else OPAQUE_BLACK
                if (pixels[row + x] != expected) {
                    assertEquals("Mismatch at ($x, $y)", expected, pixels[row + x])
                }
            }
        }
    }

    private fun assertMatchesOracle(pixels: IntArray, width: Int, height: Int, radius: Int): IntArray {
        val expected = squareNeighborhoodOracle(pixels, width, height, radius)
        val actual = pixels.copyOf()
        dilateBinaryMask(actual, width, height, radius)
        assertArrayEquals("width=$width height=$height radius=$radius", expected, actual)
        if (radius > 0) {
            assertTrue((0 until width * height).all { actual[it] == OPAQUE_WHITE || actual[it] == OPAQUE_BLACK })
        }
        return actual
    }

    /** Direct two-dimensional search, independent of separable passes and rolling counts. */
    private fun squareNeighborhoodOracle(pixels: IntArray, width: Int, height: Int, radius: Int): IntArray {
        val output = pixels.copyOf()
        if (radius <= 0) return output
        val reach = radius.toLong()
        for (y in 0 until height) {
            val top = maxOf(0L, y.toLong() - reach).toInt()
            val bottom = minOf(height - 1L, y.toLong() + reach).toInt()
            for (x in 0 until width) {
                val left = maxOf(0L, x.toLong() - reach).toInt()
                val right = minOf(width - 1L, x.toLong() + reach).toInt()
                var on = false
                search@ for (sourceY in top..bottom) {
                    for (sourceX in left..right) {
                        if ((pixels[sourceY * width + sourceX] and 0xFF) > 127) {
                            on = true
                            break@search
                        }
                    }
                }
                output[y * width + x] = if (on) OPAQUE_WHITE else OPAQUE_BLACK
            }
        }
        return output
    }

    private companion object {
        const val OPAQUE_WHITE = -1
        const val OPAQUE_BLACK = -0x1000000
    }
}
