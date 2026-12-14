package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Reading direction used by Aidoku V2 S4 panel/band ordering. */
enum class AidokuReadingDirection {
    RIGHT_TO_LEFT,
    LEFT_TO_RIGHT,
    TOP_TO_BOTTOM,
}

/** Semantic block role assigned by Aidoku V2 S4 pre-LLM and post-LLM role filters. */
enum class AidokuRole {
    DIALOGUE,
    SFX,
    BACKGROUND,
    NARRATION,
}

/** Aidoku V2 pipeline line representation across S2 -> S2b -> S3 -> S4 -> S6. */
data class AidokuLine(
    val id: Int,
    val polygon: List<Pt>,
    val bounds: AidokuRect,
    val vertical: Boolean,
    val detectionScore: Float,
    val text: String = "",
    val confidence: Float = 0f,
    val measure: List<Pt>? = null,
) {
    companion object {
        fun fromTextLine(id: Int, line: TextLine): AidokuLine {
            val bounds = AidokuRect.fromPoints(line.quad)
            val isVertical = when (line.direction) {
                "v" -> true
                "h" -> false
                else -> bounds.height > bounds.width * 1.15
            }
            return AidokuLine(
                id = id,
                polygon = line.quad,
                bounds = bounds,
                vertical = isVertical,
                detectionScore = line.score,
                text = line.text,
                confidence = if (line.text.isNotEmpty()) 1f else 0f,
            )
        }
    }
}

/** Aidoku V2 pipeline paragraph/balloon block across S4 -> S5 -> S6 -> S7 -> Renderer. */
data class AidokuBlock(
    val id: Int,
    val lines: List<AidokuLine>,
    val bounds: AidokuRect,
    val polygon: List<Pt>,
    val vertical: Boolean,
    val readingOrder: Int,
    val sourceText: String,
    val role: AidokuRole = AidokuRole.DIALOGUE,
    val translation: String? = null,
    val balloon: AidokuRect? = null,
    val measureBounds: AidokuRect? = null,
    val detectedBalloon: AidokuRect? = null,
    val readingLines: List<AidokuLine> = emptyList(),
    val readings: List<String> = emptyList(),
) {
    val erasableLines: List<AidokuLine>
        get() = if (readingLines.isEmpty()) lines else lines + readingLines
}

/**
 * Downsampled 8-bit grayscale page (<= 768 px on the longer side) built from [AnalysisRgb]
 * using explicit pixel coordinates (never affected by Bitmap.density).
 * Used by S3refine ([AidokuLineBoxes]) and S4 panel-gutter reading order ([AidokuGrouping]).
 */
class AidokuGrayRaster(
    /** Unsigned 8-bit luminance stored in ByteArray (read via `pixels[i].toInt() and 0xFF`). */
    val pixels: ByteArray,
    val width: Int,
    val height: Int,
) {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height) {
            "Invalid AidokuGrayRaster dimensions ${width}x$height size=${pixels.size}"
        }
    }

    fun grayAt(index: Int): Int = pixels[index].toInt() and 0xFF

    fun mirrored(): AidokuGrayRaster {
        if (width <= 1) return this
        val out = ByteArray(pixels.size)
        for (row in 0 until height) {
            val start = row * width
            for (col in 0 until width) {
                out[start + col] = pixels[start + width - 1 - col]
            }
        }
        return AidokuGrayRaster(out, width, height)
    }

    companion object {
        private const val MAX_SIDE = 768
        private const val CHUNK_ROWS = 64

        /** Builds a <= 768 px 8-bit gray raster from the white-composited [AnalysisRgb] view. */
        fun fromAnalysisRgb(
            input: AnalysisRgb,
            checkActive: () -> Unit = {},
        ): AidokuGrayRaster = fromBitmap(input.bitmap, checkActive)

        fun fromBitmap(
            bitmap: Bitmap,
            checkActive: () -> Unit = {},
        ): AidokuGrayRaster {
            val srcW = bitmap.width
            val srcH = bitmap.height
            require(srcW > 0 && srcH > 0) { "Invalid page dimensions ${srcW}x$srcH" }
            val scale = min(1.0, MAX_SIDE.toDouble() / max(srcW, srcH).toDouble())
            val dstW = max(1, (srcW * scale).toInt())
            val dstH = max(1, (srcH * scale).toInt())
            val out = ByteArray(dstW * dstH)

            if (dstW == srcW && dstH == srcH) {
                val buf = IntArray(srcW * min(CHUNK_ROWS, srcH))
                for (y0 in 0 until srcH step CHUNK_ROWS) {
                    checkActive()
                    val rows = min(CHUNK_ROWS, srcH - y0)
                    bitmap.getPixels(buf, 0, srcW, 0, y0, srcW, rows)
                    for (dy in 0 until rows) {
                        val srcRow = dy * srcW
                        val dstRow = (y0 + dy) * dstW
                        for (x in 0 until srcW) {
                            val px = buf[srcRow + x]
                            val r = (px ushr 16) and 0xFF
                            val g = (px ushr 8) and 0xFF
                            val b = px and 0xFF
                            out[dstRow + x] = ((77 * r + 150 * g + 29 * b + 128) ushr 8).toByte()
                        }
                    }
                }
                return AidokuGrayRaster(out, dstW, dstH)
            }

            // Box-area downsample in explicit pixel coordinates: no Canvas/Bitmap.density involvement.
            val xStarts = IntArray(dstW) { dx -> ((dx.toLong() * srcW) / dstW).toInt().coerceIn(0, srcW - 1) }
            val xEnds = IntArray(dstW) { dx ->
                max(xStarts[dx] + 1, (((dx + 1L) * srcW + dstW - 1) / dstW).toInt().coerceIn(1, srcW))
            }
            var cachedStartY = -1
            var cachedRows = 0
            val chunkCap = max(CHUNK_ROWS, (srcH + dstH - 1) / dstH + 2)
            val rowBuf = IntArray(srcW * min(srcH, chunkCap))

            for (dy in 0 until dstH) {
                if ((dy and 31) == 0) checkActive()
                val sy0 = ((dy.toLong() * srcH) / dstH).toInt().coerceIn(0, srcH - 1)
                val sy1 = max(sy0 + 1, (((dy + 1L) * srcH + dstH - 1) / dstH).toInt().coerceIn(1, srcH))
                if (cachedStartY < 0 || sy0 < cachedStartY || sy1 > cachedStartY + cachedRows) {
                    cachedStartY = sy0
                    cachedRows = min(srcH - sy0, max(sy1 - sy0, min(CHUNK_ROWS, srcH - sy0)))
                    bitmap.getPixels(rowBuf, 0, srcW, 0, cachedStartY, srcW, cachedRows)
                }
                val dstRow = dy * dstW
                val spanY = sy1 - sy0
                for (dx in 0 until dstW) {
                    val sx0 = xStarts[dx]
                    val sx1 = xEnds[dx]
                    var sum = 0
                    for (sy in sy0 until sy1) {
                        val bufRow = (sy - cachedStartY) * srcW
                        for (sx in sx0 until sx1) {
                            val px = rowBuf[bufRow + sx]
                            val r = (px ushr 16) and 0xFF
                            val g = (px ushr 8) and 0xFF
                            val b = px and 0xFF
                            sum += (77 * r + 150 * g + 29 * b + 128) ushr 8
                        }
                    }
                    val count = spanY * (sx1 - sx0)
                    out[dstRow + dx] = ((sum + count / 2) / count).coerceIn(0, 255).toByte()
                }
            }
            return AidokuGrayRaster(out, dstW, dstH)
        }

        /** Pixel-free stand-in painting detected panel frames black on white. */
        fun fromFrames(frames: List<AidokuRect>, pageWidth: Double, pageHeight: Double): AidokuGrayRaster? {
            if (frames.isEmpty() || pageWidth <= 0.0 || pageHeight <= 0.0) return null
            val scale = min(1.0, MAX_SIDE.toDouble() / max(pageWidth, pageHeight))
            val w = max(1, (pageWidth * scale).toInt())
            val h = max(1, (pageHeight * scale).toInt())
            val pixels = ByteArray(w * h) { 0xFF.toByte() }
            for (frame in frames) {
                if (frame.isEmpty || !frame.isFinite) continue
                if (abs(frame.minX) >= 1e9 || abs(frame.minY) >= 1e9 ||
                    abs(frame.maxX) >= 1e9 || abs(frame.maxY) >= 1e9
                ) {
                    continue
                }
                val x0 = max(0, floor(frame.minX * scale).toInt())
                val x1 = min(w, ceil(frame.maxX * scale).toInt())
                val y0 = max(0, floor(frame.minY * scale).toInt())
                val y1 = min(h, ceil(frame.maxY * scale).toInt())
                if (x0 >= x1 || y0 >= y1) continue
                for (y in y0 until y1) {
                    val row = y * w
                    for (x in x0 until x1) pixels[row + x] = 0
                }
            }
            return AidokuGrayRaster(pixels, w, h)
        }
    }
}
