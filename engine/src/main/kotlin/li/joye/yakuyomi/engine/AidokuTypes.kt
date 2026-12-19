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

/** 8-bit sRGB color (0..255 per channel), mirroring Aidoku `PipelineRGB`. */
data class AidokuRGB(
    val r: Int,
    val g: Int,
    val b: Int,
) {
    init {
        require(r in 0..255 && g in 0..255 && b in 0..255) {
            "AidokuRGB channels must be in 0..255: ($r, $g, $b)"
        }
    }

    fun toArgb(): Int = (0xFF shl 24) or (r shl 16) or (g shl 8) or b

    companion object {
        val BLACK = AidokuRGB(0, 0, 0)
        val WHITE = AidokuRGB(255, 255, 255)
    }
}

/** Source lettering style produced by S8 (`AidokuStyle`), mirroring Aidoku `PipelineStyle`. */
data class AidokuBlockStyle(
    val fontPixels: Double,
    val bold: Boolean,
    val textColor: AidokuRGB,
    val strokeColor: AidokuRGB?,
    val strokeWidth: Double,
)

/**
 * Symmetric clean spans about [centre] (page x) for rows `top + i * step` (page px),
 * mirroring Aidoku `PipelineRowSpans`.
 */
data class AidokuRowSpans(
    val top: Double,
    val step: Double,
    val centre: Double,
    val halfWidths: DoubleArray,
) {
    val bottom: Double get() = top + halfWidths.size * step

    /**
     * Narrowest half-width over rows touched by `[y0, y1)`; `0.0` outside spans.
     * A 1-row notch `< 0.5 * min(prev, next)` is bridged to `min(prev, next)`.
     */
    fun halfWidth(y0: Double, y1: Double): Double {
        if (step <= 0.0 || y0 < top - 0.01 || y1 > bottom + 0.01 || y1 <= y0) return 0.0
        val first = max(0, floor((y0 - top) / step).toInt())
        val last = min(halfWidths.size - 1, ceil((y1 - top) / step).toInt() - 1)
        if (first > last) return 0.0
        var best = Double.POSITIVE_INFINITY
        for (row in first..last) {
            val w = if (row > 0 && row < halfWidths.size - 1) {
                val side = min(halfWidths[row - 1], halfWidths[row + 1])
                if (halfWidths[row] < 0.5 * side) side else halfWidths[row]
            } else {
                halfWidths[row]
            }
            if (w < best) best = w
        }
        return if (best.isFinite()) best else 0.0
    }

    override fun equals(other: Any?): Boolean =
        this === other || (
            other is AidokuRowSpans &&
                top == other.top &&
                step == other.step &&
                centre == other.centre &&
                halfWidths.contentEquals(other.halfWidths)
            )

    override fun hashCode(): Int {
        var h = top.hashCode()
        h = 31 * h + step.hashCode()
        h = 31 * h + centre.hashCode()
        return 31 * h + halfWidths.contentHashCode()
    }
}

/** Placed block output from S9 (`AidokuLayout`), mirroring Aidoku `PipelinePlacedText`. */
data class AidokuPlacedText(
    val blockID: Int,
    val frame: AidokuRect,
    val fontPixels: Double,
    val vertical: Boolean,
    val lines: List<String>,
    val angle: Double? = null,
    val leading: Boolean? = null,
) {
    val bounds: AidokuRect
        get() = AidokuRotation.bounds(frame, angle ?: 0.0)
}

/** Paint record emitted by S10 (`AidokuPainter`), mirroring Aidoku `PipelinePaintRecord`. */
data class AidokuPaintRecord(
    val blockID: Int,
    val fill: AidokuRGB,
    val stroke: AidokuRGB?,
    val strokeWidth: Double,
    val background: AidokuRGB? = null,
)

/** Immutable S9/S10 tuning constants mirroring Aidoku `PipelineTuning.swift`. */
data class AidokuLayoutTuning(
    val layoutBalloonInset: Double = 0.02,
    val layoutBalloonCap: Double = 1.35,
    val layoutWholeWordRatio: Double = 0.68,
    val layoutTallWidth: Double = 1.7,
    val layoutFamilyShare: Double = 1.0,
    val layoutSpanWhole: Double = 0.9,
    val layoutOneLine: Double = 0.0,
    val layoutFrameGap: Double = 0.5,
    val layoutGrow: Boolean = true,
    val layoutBalloonSpill: Double = 1.0,
    val layoutBalloonWide: Boolean = true,
    val layoutBalloonCentre: Boolean = true,
    val layoutConfine: Boolean = true,
    val paintContrast: Double = 3.0,
    val paintOutlineKeep: Double = 2.0,
)

/**
 * Read-only RGB page source for S8 (`AidokuStyle` + `AidokuFontCorrection`) and S9 art avoidance.
 * Backed by `AnalysisRgb.bitmap` on Android and by an in-memory `ByteArray` in pure-JVM tests.
 */
internal interface AidokuRgbSource {
    val width: Int
    val height: Int

    /**
     * Reads crop `[x0, x1) x [y0, y1)` resized to `dstW x dstH` as packed 3-byte RGB (`dstW * dstH * 3`).
     * Caller guarantees `0 <= x0 < x1 <= width`, `0 <= y0 < y1 <= height`, `dstW >= 1`, `dstH >= 1`.
     */
    fun readRgbCrop(x0: Int, y0: Int, x1: Int, y1: Int, dstW: Int, dstH: Int): ByteArray?

    /**
     * ITU-R 601 integer-rounded luma `(r * 19595 + g * 38470 + b * 7471 + 0x8000) ushr 16`
     * for `[x0, x0 + w) x [y0, y0 + h)` (1 byte/pixel unsigned).
     */
    fun readGrayPlane(x0: Int, y0: Int, w: Int, h: Int): ByteArray?
}

internal class AidokuBitmapRgbSource(private val bitmap: Bitmap) : AidokuRgbSource {
    override val width: Int get() = bitmap.width
    override val height: Int get() = bitmap.height

    override fun readRgbCrop(x0: Int, y0: Int, x1: Int, y1: Int, dstW: Int, dstH: Int): ByteArray? {
        val srcW = x1 - x0
        val srcH = y1 - y0
        if (x0 < 0 || y0 < 0 || x1 > width || y1 > height || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) {
            return null
        }
        val out = ByteArray(dstW * dstH * 3)
        if (dstW == srcW && dstH == srcH) {
            val chunkRows = min(64, srcH)
            val buf = IntArray(srcW * chunkRows)
            var dy = 0
            while (dy < srcH) {
                val rows = min(chunkRows, srcH - dy)
                bitmap.getPixels(buf, 0, srcW, x0, y0 + dy, srcW, rows)
                var dstIdx = dy * srcW * 3
                val count = rows * srcW
                for (i in 0 until count) {
                    val px = buf[i]
                    out[dstIdx++] = ((px ushr 16) and 0xFF).toByte()
                    out[dstIdx++] = ((px ushr 8) and 0xFF).toByte()
                    out[dstIdx++] = (px and 0xFF).toByte()
                }
                dy += rows
            }
            return out
        }
        // Explicit pixel-space box-area downsample (no Canvas/density scaling).
        val xStarts = IntArray(dstW) { dx -> ((dx.toLong() * srcW) / dstW).toInt().coerceIn(0, srcW - 1) }
        val xEnds = IntArray(dstW) { dx ->
            max(xStarts[dx] + 1, (((dx + 1L) * srcW + dstW - 1) / dstW).toInt().coerceIn(1, srcW))
        }
        var cachedY0 = -1
        var cachedRows = 0
        val chunkCap = max(64, (srcH + dstH - 1) / dstH + 2)
        val buf = IntArray(srcW * min(srcH, chunkCap))
        for (dy in 0 until dstH) {
            val sy0 = ((dy.toLong() * srcH) / dstH).toInt().coerceIn(0, srcH - 1)
            val sy1 = max(sy0 + 1, (((dy + 1L) * srcH + dstH - 1) / dstH).toInt().coerceIn(1, srcH))
            if (cachedY0 < 0 || sy0 < cachedY0 || sy1 > cachedY0 + cachedRows) {
                cachedY0 = sy0
                cachedRows = min(srcH - sy0, max(sy1 - sy0, min(chunkCap, srcH - sy0)))
                bitmap.getPixels(buf, 0, srcW, x0, y0 + cachedY0, srcW, cachedRows)
            }
            val spanY = sy1 - sy0
            var dstIdx = dy * dstW * 3
            for (dx in 0 until dstW) {
                val sx0 = xStarts[dx]
                val sx1 = xEnds[dx]
                var sr = 0
                var sg = 0
                var sb = 0
                for (sy in sy0 until sy1) {
                    val rowOff = (sy - cachedY0) * srcW
                    for (sx in sx0 until sx1) {
                        val px = buf[rowOff + sx]
                        sr += (px ushr 16) and 0xFF
                        sg += (px ushr 8) and 0xFF
                        sb += px and 0xFF
                    }
                }
                val cnt = spanY * (sx1 - sx0)
                val half = cnt / 2
                out[dstIdx++] = ((sr + half) / cnt).coerceIn(0, 255).toByte()
                out[dstIdx++] = ((sg + half) / cnt).coerceIn(0, 255).toByte()
                out[dstIdx++] = ((sb + half) / cnt).coerceIn(0, 255).toByte()
            }
        }
        return out
    }

    override fun readGrayPlane(x0: Int, y0: Int, w: Int, h: Int): ByteArray? {
        if (x0 < 0 || y0 < 0 || w <= 0 || h <= 0 || x0 + w > width || y0 + h > height) return null
        val out = ByteArray(w * h)
        val chunkRows = min(64, h)
        val buf = IntArray(w * chunkRows)
        var dy = 0
        while (dy < h) {
            val rows = min(chunkRows, h - dy)
            bitmap.getPixels(buf, 0, w, x0, y0 + dy, w, rows)
            val dstOff = dy * w
            val count = rows * w
            for (i in 0 until count) {
                val px = buf[i]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                out[dstOff + i] = ((r * 19595 + g * 38470 + b * 7471 + 0x8000) ushr 16).toByte()
            }
            dy += rows
        }
        return out
    }
}

internal class AidokuArrayRgbSource(
    override val width: Int,
    override val height: Int,
    private val rgb: ByteArray,
) : AidokuRgbSource {
    init {
        require(width > 0 && height > 0 && rgb.size == width * height * 3) {
            "Invalid AidokuArrayRgbSource dimensions ${width}x$height size=${rgb.size}"
        }
    }

    override fun readRgbCrop(x0: Int, y0: Int, x1: Int, y1: Int, dstW: Int, dstH: Int): ByteArray? {
        val srcW = x1 - x0
        val srcH = y1 - y0
        if (x0 < 0 || y0 < 0 || x1 > width || y1 > height || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0) {
            return null
        }
        val out = ByteArray(dstW * dstH * 3)
        if (dstW == srcW && dstH == srcH) {
            for (dy in 0 until srcH) {
                val srcOff = ((y0 + dy) * width + x0) * 3
                val dstOff = dy * srcW * 3
                System.arraycopy(rgb, srcOff, out, dstOff, srcW * 3)
            }
            return out
        }
        for (dy in 0 until dstH) {
            val sy0 = y0 + ((dy.toLong() * srcH) / dstH).toInt().coerceIn(0, srcH - 1)
            val sy1 = y0 + max((sy0 - y0) + 1, (((dy + 1L) * srcH + dstH - 1) / dstH).toInt().coerceIn(1, srcH))
            for (dx in 0 until dstW) {
                val sx0 = x0 + ((dx.toLong() * srcW) / dstW).toInt().coerceIn(0, srcW - 1)
                val sx1 = x0 + max((sx0 - x0) + 1, (((dx + 1L) * srcW + dstW - 1) / dstW).toInt().coerceIn(1, srcW))
                var sr = 0
                var sg = 0
                var sb = 0
                var cnt = 0
                for (sy in sy0 until sy1) {
                    val rowOff = (sy * width + sx0) * 3
                    var off = rowOff
                    for (sx in sx0 until sx1) {
                        sr += rgb[off].toInt() and 0xFF
                        sg += rgb[off + 1].toInt() and 0xFF
                        sb += rgb[off + 2].toInt() and 0xFF
                        off += 3
                        cnt++
                    }
                }
                val half = cnt / 2
                val dstOff = (dy * dstW + dx) * 3
                out[dstOff] = ((sr + half) / cnt).coerceIn(0, 255).toByte()
                out[dstOff + 1] = ((sg + half) / cnt).coerceIn(0, 255).toByte()
                out[dstOff + 2] = ((sb + half) / cnt).coerceIn(0, 255).toByte()
            }
        }
        return out
    }

    override fun readGrayPlane(x0: Int, y0: Int, w: Int, h: Int): ByteArray? {
        if (x0 < 0 || y0 < 0 || w <= 0 || h <= 0 || x0 + w > width || y0 + h > height) return null
        val out = ByteArray(w * h)
        for (dy in 0 until h) {
            var srcOff = ((y0 + dy) * width + x0) * 3
            val dstOff = dy * w
            for (dx in 0 until w) {
                val r = rgb[srcOff].toInt() and 0xFF
                val g = rgb[srcOff + 1].toInt() and 0xFF
                val b = rgb[srcOff + 2].toInt() and 0xFF
                srcOff += 3
                out[dstOff + dx] = ((r * 19595 + g * 38470 + b * 7471 + 0x8000) ushr 16).toByte()
            }
        }
        return out
    }
}

/** Aidoku V2 pipeline paragraph/balloon block across S4 -> S4b -> S5 -> S6 -> S7 -> S8 -> S9 -> S10. */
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
    val rows: AidokuRowSpans? = null,
    val ground: AidokuRect? = null,
    val panel: AidokuRect? = null,
    val style: AidokuBlockStyle? = null,
    val rotation: Double? = null,
    val keepsColumn: Boolean? = null,
) {
    val erasableLines: List<AidokuLine>
        get() = if (readingLines.isEmpty()) lines else lines + readingLines

    /** Block with lines' pre-refine polygons/bounds for S8 font sizing (`PipelineBlock.sizingGeometry`). */
    fun sizingGeometry(): AidokuBlock {
        val mb = measureBounds ?: return this
        return copy(
            bounds = mb,
            lines = lines.map { line ->
                val m = line.measure ?: return@map line
                line.copy(polygon = m, bounds = AidokuRect.fromPoints(m))
            },
        )
    }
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
