package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `ReaderTranslationTallPage.swift`:
 * splits tall pages (`height > 2.5 * width`, e.g. webtoon strips) into page-shaped row bands
 * (~`1.5 * width` tall) cut along the quietest gutter rows so balloons are rarely sliced.
 */
internal object AidokuTallPage {
    const val MINIMUM_ASPECT = 2.5
    const val BAND_ASPECT = 1.5
    private const val BUSY_SAMPLE_WIDTH = 128
    private const val INK_DELTA = 40
    private const val CHUNK_ROWS = 64

    fun bands(bitmap: Bitmap, checkActive: () -> Unit = {}): List<IntRange> {
        val width = bitmap.width
        val height = bitmap.height
        if (width <= 0 || height <= 0 || height.toDouble() <= MINIMUM_ASPECT * width.toDouble()) {
            return listOf(0 until height)
        }
        val busy = computeRowBusy(bitmap, checkActive)
        return bands(height = height, band = (BAND_ASPECT * width.toDouble()).toInt(), rowBusy = busy)
    }

    /**
     * Each cut is the least busy row in `[start + 0.6*band, min(height - 0.4*band, start + 1.2*band)]`
     * (nearest `start + band` on ties); any remainder `> 1.4*band` is split again so the last band
     * is `0.4..1.4` bands tall.
     */
    internal fun bands(height: Int, band: Int, rowBusy: (Int) -> Double): List<IntRange> {
        if (band <= 0 || height <= 0) return listOf(0 until max(0, height))
        val cuts = ArrayList<Int>()
        cuts.add(0)
        while ((height - cuts.last()).toDouble() > 1.4 * band.toDouble()) {
            val start = cuts.last()
            val low = start + (0.6 * band.toDouble()).toInt()
            val high = min(height - (0.4 * band.toDouble()).toInt(), start + (1.2 * band.toDouble()).toInt())
            val hiBound = max(low, high)
            var bestCut = low
            var bestBusy = rowBusy(low)
            var bestDist = abs(low - start - band)
            for (y in (low + 1)..hiBound) {
                val b = rowBusy(y)
                val d = abs(y - start - band)
                if (b < bestBusy || (b == bestBusy && d < bestDist)) {
                    bestCut = y
                    bestBusy = b
                    bestDist = d
                }
            }
            if (bestCut <= start) break
            cuts.add(bestCut)
        }
        cuts.add(height)
        val out = ArrayList<IntRange>(cuts.size - 1)
        for (i in 0 until cuts.size - 1) {
            out.add(cuts[i] until cuts[i + 1])
        }
        return out
    }

    private fun computeRowBusy(bitmap: Bitmap, checkActive: () -> Unit): (Int) -> Double {
        val srcW = bitmap.width
        val srcH = bitmap.height
        val dstW = BUSY_SAMPLE_WIDTH
        val dstH = max(1, srcH / 2)
        val ink = DoubleArray(dstH)

        val xStarts = IntArray(dstW) { dx -> ((dx.toLong() * srcW) / dstW).toInt().coerceIn(0, srcW - 1) }
        val xEnds = IntArray(dstW) { dx ->
            max(xStarts[dx] + 1, (((dx + 1L) * srcW + dstW - 1) / dstW).toInt().coerceIn(1, srcW))
        }
        val chunkCap = max(CHUNK_ROWS, (srcH + dstH - 1) / dstH + 2)
        val rowBuf = IntArray(srcW * min(srcH, chunkCap))
        val samples = IntArray(dstW)
        var cachedY0 = -1
        var cachedRows = 0

        for (dy in 0 until dstH) {
            if ((dy and 31) == 0) checkActive()
            val sy0 = ((dy.toLong() * srcH) / dstH).toInt().coerceIn(0, srcH - 1)
            val sy1 = max(sy0 + 1, (((dy + 1L) * srcH + dstH - 1) / dstH).toInt().coerceIn(1, srcH))
            if (cachedY0 < 0 || sy0 < cachedY0 || sy1 > cachedY0 + cachedRows) {
                cachedY0 = sy0
                cachedRows = min(srcH - sy0, max(sy1 - sy0, min(CHUNK_ROWS, srcH - sy0)))
                bitmap.getPixels(rowBuf, 0, srcW, 0, cachedY0, srcW, cachedRows)
            }
            val spanY = sy1 - sy0
            for (dx in 0 until dstW) {
                val sx0 = xStarts[dx]
                val sx1 = xEnds[dx]
                var sum = 0
                for (sy in sy0 until sy1) {
                    val bufOff = (sy - cachedY0) * srcW
                    for (sx in sx0 until sx1) {
                        val px = rowBuf[bufOff + sx]
                        val r = (px ushr 16) and 0xFF
                        val g = (px ushr 8) and 0xFF
                        val b = px and 0xFF
                        sum += (77 * r + 150 * g + 29 * b + 128) ushr 8
                    }
                }
                val cnt = spanY * (sx1 - sx0)
                samples[dx] = (sum + cnt / 2) / cnt
            }
            val sorted = samples.copyOf()
            sorted.sort()
            val med = sorted[dstW / 2]
            var dark = 0
            for (v in samples) {
                if (abs(v - med) > INK_DELTA) dark++
            }
            ink[dy] = dark.toDouble() / dstW.toDouble()
        }

        val busy = DoubleArray(dstH) { row ->
            var m = ink[row]
            if (row > 0 && ink[row - 1] > m) m = ink[row - 1]
            if (row + 1 < dstH && ink[row + 1] > m) m = ink[row + 1]
            m
        }
        val scale = dstH.toDouble() / srcH.toDouble()
        return { y -> busy[min(dstH - 1, max(0, (y.toDouble() * scale).toInt()))] }
    }
}
