package li.joye.yakuyomi.engine

import java.util.concurrent.CancellationException
import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test

class AotInputPreparationTest {
    @Test
    fun `all channel values thresholds and alpha combinations preserve scalar float bits`() {
        for (alpha in intArrayOf(0, 1, 127, 255)) {
            val image = IntArray(256) { value ->
                (alpha shl 24) or (value shl 16) or ((255 - value) shl 8) or (value xor 0x55)
            }
            for (maskBlue in intArrayOf(0, 1, 127, 128, 254, 255)) {
                val mask = IntArray(image.size) { i ->
                    ((255 - alpha) shl 24) or ((i xor 0x5A) shl 16) or (i shl 8) or maskBlue
                }
                assertPacked(16, image, mask)
            }
        }
    }

    @Test
    fun `holes retain positive zero while transparent unmasked pixels retain their RGB`() {
        val image = intArrayOf(0, 0x00FFFFFF, Int.MIN_VALUE, 0x12345678)
        val mask = intArrayOf(0, 127, 128, 255)
        val inputs = assertPacked(2, image, mask)
        for (channel in 0..2) {
            assertEquals((-1f).toRawBits(), inputs.imageChw[channel * 4].toRawBits())
            assertEquals(1f.toRawBits(), inputs.imageChw[channel * 4 + 1].toRawBits())
            assertEquals(0, inputs.imageChw[channel * 4 + 2].toRawBits())
            assertEquals(0, inputs.imageChw[channel * 4 + 3].toRawBits())
        }
        assertEquals("AotInputs(redacted)", inputs.toString())
    }

    @Test
    fun `seeded square inputs preserve scalar bits and caller pixels at representative sizes`() {
        val random = Random(0x414F54)
        for (side in intArrayOf(1, 2, 7, 31, 64, 768)) {
            val image = IntArray(side * side) { random.nextInt() }
            val mask = IntArray(image.size) { random.nextInt() }
            assertPacked(side, image, mask)
        }
    }

    @Test
    fun `readers run once in order and each preparation owns its output arrays`() {
        val image = intArrayOf(0, 0x12345678, 0x7FFFFFFF, -1)
        val mask = intArrayOf(127, 128, 0, 255)
        val events = mutableListOf<String>()
        var imageReadback: IntArray? = null
        var maskReadback: IntArray? = null
        fun prepare(): AotInputs = prepareAotInputs(
            side = 2,
            readImagePixels = { target ->
                events += "image"
                assertEquals(4, target.size)
                imageReadback = target
                image.copyInto(target)
            },
            readMaskPixels = { target ->
                events += "mask"
                assertEquals(4, target.size)
                maskReadback = target
                mask.copyInto(target)
            },
        )
        val first = prepare()
        assertEquals(listOf("image", "mask"), events)
        assertNotSame(imageReadback, maskReadback)
        assertArrayEquals(image, imageReadback)
        assertArrayEquals(mask, maskReadback)
        val second = prepare()
        assertEquals(listOf("image", "mask", "image", "mask"), events)
        assertNotSame(first.imageChw, second.imageChw)
        assertNotSame(first.mask, second.mask)
        val secondImage = rawBits(second.imageChw)
        val secondMask = rawBits(second.mask)
        first.imageChw.fill(Float.NaN)
        first.mask.fill(Float.NaN)
        assertArrayEquals(secondImage, rawBits(second.imageChw))
        assertArrayEquals(secondMask, rawBits(second.mask))
        assertArrayEquals(image, imageReadback)
        assertArrayEquals(mask, maskReadback)
    }

    @Test
    fun `reader failures preserve exception identity and do not invoke later readers`() {
        val failures = listOf(
            IllegalStateException("fixture read failure"),
            CancellationException("fixture read cancellation"),
            OutOfMemoryError("fixture read fatal error"),
        )
        for (expected in failures) {
            for (failingReader in listOf("image", "mask")) {
                val events = mutableListOf<String>()
                val actual = try {
                    prepareAotInputs(
                        side = 1,
                        readImagePixels = {
                            events += "image"
                            if (failingReader == "image") throw expected
                            it[0] = -1
                        },
                        readMaskPixels = {
                            events += "mask"
                            throw expected
                        },
                    )
                    null
                } catch (failure: Throwable) {
                    failure
                }
                assertSame(expected, actual)
                assertEquals(if (failingReader == "image") listOf("image") else listOf("image", "mask"), events)
            }
        }
    }

    @Test
    fun `invalid sides are rejected before either pixel reader runs`() {
        for (side in intArrayOf(Int.MIN_VALUE, -1, 0, 26755, 46341, Int.MAX_VALUE)) {
            var readerCalls = 0
            assertThrows(IllegalArgumentException::class.java) {
                prepareAotInputs(side, { readerCalls++ }, { readerCalls++ })
            }
            assertEquals(0, readerCalls)
        }
    }

    private fun assertPacked(side: Int, image: IntArray, mask: IntArray): AotInputs {
        val originalImage = image.copyOf()
        val originalMask = mask.copyOf()
        var imageReads = 0
        var maskReads = 0
        val actual = prepareAotInputs(
            side,
            readImagePixels = { target -> imageReads++; image.copyInto(target) },
            readMaskPixels = { target -> maskReads++; mask.copyInto(target) },
        )
        assertEquals(1, imageReads)
        assertEquals(1, maskReads)
        val area = side * side
        assertEquals(3 * area, actual.imageChw.size)
        assertEquals(area, actual.mask.size)
        // An independent plane-major lookup oracle uses a fixed scalar table, not the packer's loop.
        val expectedImage = IntArray(3 * area)
        for (channel in 0..2) {
            val shift = 16 - 8 * channel
            for (pixel in image.indices) {
                expectedImage[channel * area + pixel] = if ((mask[pixel] and 255) > 127) {
                    0
                } else {
                    CHANNEL_BITS[(image[pixel] ushr shift) and 255]
                }
            }
        }
        val expectedMask = IntArray(area) { if ((mask[it] and 255) > 127) 1f.toRawBits() else 0 }
        assertArrayEquals("side=$side image", expectedImage, rawBits(actual.imageChw))
        assertArrayEquals("side=$side mask", expectedMask, rawBits(actual.mask))
        assertArrayEquals(originalImage, image)
        assertArrayEquals(originalMask, mask)
        return actual
    }

    private fun rawBits(values: FloatArray) = IntArray(values.size) { values[it].toRawBits() }

    private companion object {
        val CHANNEL_BITS = IntArray(256) { (it / 127.5f - 1f).toRawBits() }
    }
}
