package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CancellationException

class CharSegmenterWarmUpTest {
    @Test fun warmUpRecyclesBitmapAndStopsUnionOnFailure() {
        for (failure in listOf(OutOfMemoryError("warm-up"), CancellationException("cancelled"))) {
            lateinit var blank: Bitmap
            var calls = 0
            val part = object : CharSegmenter {
                override fun segment(page: Bitmap): BooleanArray {
                    blank = page
                    calls++
                    throw failure
                }
                override fun close() = Unit
            }
            val union = UnionCharSegmenter(listOf(part, part))
            assertSame(failure, assertThrows(Throwable::class.java) { union.warmUp() })
            assertEquals(1, calls)
            assertTrue(blank.isRecycled)
        }
    }
}
