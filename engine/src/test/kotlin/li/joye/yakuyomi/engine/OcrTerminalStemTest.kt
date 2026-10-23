package li.joye.yakuyomi.engine

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OcrTerminalStemTest {
    private val width = 150
    private val height = 48
    private val black = 0xff000000.toInt()

    private fun page() = IntArray(width * height) { -1 }.also { pixels ->
        for (x in listOf(6, 20, 40, 70, 100)) rect(pixels, x, 7, x + 3, 40)
    }

    private fun rect(pixels: IntArray, x0: Int, y0: Int, x1: Int, y1: Int, color: Int = black) {
        for (y in y0..y1) for (x in x0..x1) pixels[y * width + x] = color
    }

    private fun ring(pixels: IntArray, x: Int = 120, y: Int = 31, color: Int = black) {
        for (dy in 0..10) for (dx in 0..10) {
            val r2 = (dx - 5) * (dx - 5) + (dy - 5) * (dy - 5)
            if (r2 in 12..30) pixels[(y + dy) * width + x + dx] = color
        }
    }

    private fun stemmed(pixels: IntArray = page()) = pixels.also {
        ring(it)
        rect(it, 129, 7, 130, 36)
    }

    @Test fun independentLowClosedRingWithLongThinUpperShaftIsAmbiguous() {
        val pixels = stemmed()
        val before = pixels.copyOf()
        assertTrue(hasLowerTerminalRingWithUpperStem(pixels, width, height))
        assertTrue(before.contentEquals(pixels))
    }

    @Test fun ordinaryJapaneseFullStopsCommasAndUpperHandakutenDoNotSelectFallback() {
        assertFalse(hasLowerTerminalRingWithUpperStem(page().also { ring(it) }, width, height))
        assertFalse(hasLowerTerminalRingWithUpperStem(page().also { rect(it, 120, 32, 125, 40) }, width, height))
        assertFalse(hasLowerTerminalRingWithUpperStem(page().also { ring(it, y = 7) }, width, height))
        val upperRingWithLowerStem = page().also { ring(it, y = 7); rect(it, 129, 12, 130, 40) }
        assertFalse(hasLowerTerminalRingWithUpperStem(upperRingWithLowerStem, width, height))
    }

    @Test fun aFullHeightKanaLoopWithCrossStrokesIsNotAThinStemmedDecoration() {
        val pixels = page()
        ring(pixels, 120)
        rect(pixels, 129, 7, 130, 36)
        rect(pixels, 117, 16, 130, 18)
        assertFalse(hasLowerTerminalRingWithUpperStem(pixels, width, height))
    }

    @Test fun brokenColoredClippedDistantOrBodyConnectedShapesDoNotProvideEvidence() {
        val broken = stemmed().also { rect(it, 124, 31, 126, 36, -1) }
        assertFalse(hasLowerTerminalRingWithUpperStem(broken, width, height))
        val colored = page().also {
            ring(it, color = 0xff600000.toInt())
            rect(it, 129, 7, 130, 36, 0xff600000.toInt())
        }
        assertFalse(hasLowerTerminalRingWithUpperStem(colored, width, height))
        val clipped = page().also { ring(it, x = 139); rect(it, 148, 7, 149, 36) }
        assertFalse(hasLowerTerminalRingWithUpperStem(clipped, width, height))
        val distant = page().also { ring(it, x = 136); rect(it, 145, 7, 146, 36) }
        assertFalse(hasLowerTerminalRingWithUpperStem(distant, width, height))
        val connected = stemmed().also { rect(it, 103, 36, 120, 37) }
        assertFalse(hasLowerTerminalRingWithUpperStem(connected, width, height))
    }

    @Test fun paleBridgesOtherBodyInkAndGrayBackgroundCannotBeHiddenByTheGuard() {
        val pale = stemmed().also { rect(it, 103, 36, 120, 36, 0xffdddddd.toInt()) }
        assertFalse(hasLowerTerminalRingWithUpperStem(pale, width, height))
        val overlap = stemmed().also { rect(it, 120, 9, 122, 15) }
        assertFalse(hasLowerTerminalRingWithUpperStem(overlap, width, height))
        val gray = stemmed().map { if (it == -1) 0xffcccccc.toInt() else it }.toIntArray()
        assertFalse(hasLowerTerminalRingWithUpperStem(gray, width, height))
    }

    @Test fun aSingleFullHeightCharacterStillSuppliesIndependentBodyEvidence() {
        val pixels = IntArray(width * height) { -1 }
        rect(pixels, 80, 7, 100, 40)
        stemmed(pixels)
        assertTrue(hasLowerTerminalRingWithUpperStem(pixels, width, height))
        val noBody = IntArray(width * height) { -1 }.also { stemmed(it) }
        assertFalse(hasLowerTerminalRingWithUpperStem(noBody, width, height))
    }

    @Test fun aShortCropDoesNotNeedSeveralCharactersToSupplyBodyEvidence() {
        val original = IntArray(width * height) { -1 }
        rect(original, 80, 7, 100, 40)
        stemmed(original)
        val cropLeft = 72
        val cropWidth = 70
        val crop = IntArray(cropWidth * height) { index ->
            original[index / cropWidth * width + cropLeft + index % cropWidth]
        }
        assertTrue(hasLowerTerminalRingWithUpperStem(crop, cropWidth, height))
    }

    @Test fun invalidSizesAndLargeOrOverlappingComponentsAreBoundedAndUncertain() {
        assertFalse(hasLowerTerminalRingWithUpperStem(IntArray(1), Int.MAX_VALUE, 48))
        assertFalse(hasLowerTerminalRingWithUpperStem(IntArray(1), 1, 1))
        assertFalse(hasLowerTerminalRingWithUpperStem(IntArray(width * height), width, height))
        val solid = stemmed().also { rect(it, 120, 7, 130, 40) }
        assertFalse(hasLowerTerminalRingWithUpperStem(solid, width, height))
    }
}
