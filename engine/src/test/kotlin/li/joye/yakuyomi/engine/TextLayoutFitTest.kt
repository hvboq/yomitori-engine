package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class TextLayoutFitTest {
    @Test fun selectsLargestFittingSizeThenAppliesScale() {
        assertEquals(16, fittingFontSize(9, 60, 0.8f) { it <= 20 })
    }

    @Test fun rejectsOverflowAtMinimumSize() {
        assertThrows(IllegalStateException::class.java) { fittingFontSize(9, 60, 1f) { false } }
    }

    @Test fun rejectsRegionSmallerThanMinimumSize() {
        assertThrows(IllegalStateException::class.java) { fittingFontSize(9, 8, 1f) { true } }
    }

    @Test fun doesNotAllowScaleToReintroduceOverflow() {
        assertEquals(10, fittingFontSize(9, 60, 1.1f) { it <= 10 })
    }

    @Test fun rejectsInvalidScale() {
        assertThrows(IllegalArgumentException::class.java) { fittingFontSize(9, 60, Float.NaN) { true } }
    }
}
