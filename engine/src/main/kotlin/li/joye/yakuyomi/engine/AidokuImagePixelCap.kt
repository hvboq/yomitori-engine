package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Port of Aidoku V2 `ImagePixelCap.swift`:
 * hard ceiling on decoded page pixels (64 MiPx = 256 MiB RGBA8) at Stage S0 entry.
 * Larger pages are downscaled aspect-preservingly instead of allocating 400+ MB per copy.
 */
internal object AidokuImagePixelCap {
    const val MAX_PIXELS: Long = 64L * 1024L * 1024L

    fun exceeds(width: Int, height: Int, maxPixels: Long = MAX_PIXELS): Boolean {
        if (width <= 0 || height <= 0) return false
        return width.toLong() * height.toLong() > maxPixels
    }

    fun cappedSize(width: Int, height: Int, maxPixels: Long = MAX_PIXELS): Pair<Int, Int> {
        if (maxPixels <= 0L || !exceeds(width, height, maxPixels)) return width to height
        val scale = sqrt(maxPixels.toDouble() / (width.toDouble() * height.toDouble()))
        var cw = max(1, min(width, floor(width.toDouble() * scale).toInt()))
        var ch = max(1, min(height, floor(height.toDouble() * scale).toInt()))
        if (cw.toLong() * ch.toLong() > maxPixels) {
            if (cw >= ch) {
                cw = max(1, (maxPixels / ch.toLong()).toInt())
            } else {
                ch = max(1, (maxPixels / cw.toLong()).toInt())
            }
        }
        return cw to ch
    }

    /** Returns [bitmap] unchanged when within [maxPixels]; else a filtered scaled copy preserving density. */
    fun downscaled(bitmap: Bitmap, maxPixels: Long = MAX_PIXELS): Bitmap {
        if (!exceeds(bitmap.width, bitmap.height, maxPixels)) return bitmap
        val (cw, ch) = cappedSize(bitmap.width, bitmap.height, maxPixels)
        return Bitmap.createScaledBitmap(bitmap, cw, ch, true).also { scaled ->
            scaled.density = bitmap.density
        }
    }
}
