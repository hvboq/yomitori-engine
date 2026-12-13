package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Rect
import android.os.Build
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 前處理 helper（CLAUDE.md §5 ImageOps：第三層，重寫）。
 */
internal object ImageOps {

    private val DBNET_LUT = FloatArray(256) { (it / 127.5f) - 1f }
    private const val CHUNK_ROWS = 64

    /** NCNN 偵測前處理結果：裸 NCHW FloatArray ＋ 縮放比例（原圖座標 ×ratio→模型空間；反算 ÷ratio）＋ 模型輸入 w/h（DBNet resize_aspect＝矩形）。 */
    class DetectorInputArray(val chw: FloatArray, val ratio: Float, val w: Int, val h: Int)

    /** Aidoku V2 PP-OCRv6-Manga-Det stride-32 動態畫布前處理輸出（保留未補邊的 resizedW x resizedH 供 DB 後處理對齊原圖）。 */
    class PpocrDetectorInputArray(
        val chw: FloatArray,
        val canvasW: Int,
        val canvasH: Int,
        val resizedW: Int,
        val resizedH: Int,
    )

    internal data class PpocrCanvasSpec(
        val canvasW: Int,
        val canvasH: Int,
        val resizedW: Int,
        val resizedH: Int,
    )

    internal fun ppocrResizeDimensions(sourceWidth: Int, sourceHeight: Int, maxSide: Int): PpocrCanvasSpec {
        require(sourceWidth > 0 && sourceHeight > 0 && maxSide > 0) {
            "Invalid PP-OCRv6 detector dimensions: src=${sourceWidth}x$sourceHeight maxSide=$maxSide"
        }
        val alignedMaxSide = max(32, min(2_000, maxSide) / 32 * 32)
        val sourceMaxSide = max(sourceWidth, sourceHeight)
        val scale = if (sourceMaxSide > alignedMaxSide) {
            alignedMaxSide.toDouble() / sourceMaxSide.toDouble()
        } else {
            1.0
        }
        val canvasW = min(alignedMaxSide, max(32, ceil(sourceWidth.toDouble() * scale / 32.0).toInt() * 32))
        val canvasH = min(alignedMaxSide, max(32, ceil(sourceHeight.toDouble() * scale / 32.0).toInt() * 32))
        return PpocrCanvasSpec(
            canvasW = canvasW,
            canvasH = canvasH,
            resizedW = min(sourceWidth, canvasW),
            resizedH = min(sourceHeight, canvasH),
        )
    }

    internal fun bilinearAxisRamp(sourceLength: Int, targetLength: Int, outNear: IntArray, outFar: IntArray, outWeight: FloatArray) {
        if (sourceLength == targetLength) {
            for (i in 0 until targetLength) {
                outNear[i] = i
                outFar[i] = i
                outWeight[i] = 0f
            }
            return
        }
        val ratio = sourceLength.toDouble() / targetLength.toDouble()
        val last = sourceLength - 1
        for (i in 0 until targetLength) {
            val coord = (i.toDouble() + 0.5) * ratio - 0.5
            when {
                coord <= 0.0 -> {
                    outNear[i] = 0
                    outFar[i] = 0
                    outWeight[i] = 0f
                }
                coord >= last.toDouble() -> {
                    outNear[i] = last
                    outFar[i] = last
                    outWeight[i] = 0f
                }
                else -> {
                    val lower = floor(coord).toInt().coerceIn(0, last)
                    outNear[i] = lower
                    outFar[i] = min(lower + 1, last)
                    outWeight[i] = (coord - lower.toDouble()).toFloat()
                }
            }
        }
    }

    /**
     * Aidoku V2 `NativeCoreMLDetectionPreprocessor` exact port:
     *  - Stride-32 upward-aligned canvas (`<= alignedMaxSide`), content `resizedW = min(srcW, canvasW)`, `resizedH = min(srcH, canvasH)`,
     *  - Bilinear `align_corners = false` resize,
     *  - BGR planar ImageNet normalization (`plane 0 = (B/255 - 0.485)/0.229`, `plane 1 = (G/255 - 0.456)/0.224`, `plane 2 = (R/255 - 0.406)/0.225`),
     *  - Right / bottom padding zero-filled (`0.0f`).
     */
    fun detectorChwPpocrv6(input: AnalysisRgb, maxSide: Int, sharpen: Boolean): PpocrDetectorInputArray {
        val page = input.bitmap
        val srcW = page.width
        val srcH = page.height
        val spec = ppocrResizeDimensions(srcW, srcH, maxSide)
        val canvasW = spec.canvasW
        val canvasH = spec.canvasH
        val rw = spec.resizedW
        val rh = spec.resizedH
        val plane = canvasW * canvasH
        val plane2 = 2 * plane
        val chw = FloatArray(3 * plane) // zero-initialized: right/bottom margin stays 0f

        if (sharpen) {
            val scaled = Bitmap.createScaledBitmap(page, rw, rh, true)
            try {
                val px = IntArray(rw * rh)
                scaled.getPixels(px, 0, rw, 0, 0, rw, rh)
                unsharp(px, rw, rw, rh, 1.5f)
                for (y in 0 until rh) {
                    val sRow = y * rw
                    val dRow = y * canvasW
                    for (x in 0 until rw) {
                        val p = px[sRow + x]
                        val r = ((p ushr 16) and 0xFF).toFloat()
                        val g = ((p ushr 8) and 0xFF).toFloat()
                        val b = (p and 0xFF).toFloat()
                        val dst = dRow + x
                        chw[dst] = (b / 255f - 0.485f) / 0.229f
                        chw[plane + dst] = (g / 255f - 0.456f) / 0.224f
                        chw[plane2 + dst] = (r / 255f - 0.406f) / 0.225f
                    }
                }
            } finally {
                if (scaled !== page) scaled.recycle()
            }
            return PpocrDetectorInputArray(chw, canvasW, canvasH, rw, rh)
        }

        val x0s = IntArray(rw)
        val x1s = IntArray(rw)
        val fxs = FloatArray(rw)
        bilinearAxisRamp(srcW, rw, x0s, x1s, fxs)

        val y0s = IntArray(rh)
        val y1s = IntArray(rh)
        val fys = FloatArray(rh)
        bilinearAxisRamp(srcH, rh, y0s, y1s, fys)

        var cachedTopY = -1
        var cachedBotY = -1
        var rowTop = IntArray(srcW)
        var rowBot = IntArray(srcW)

        for (y in 0 until rh) {
            val y0 = y0s[y]
            val y1 = y1s[y]
            if (y0 != cachedTopY) {
                if (y0 == cachedBotY) {
                    val tmp = rowTop
                    rowTop = rowBot
                    rowBot = tmp
                    cachedTopY = y0
                    cachedBotY = -1
                } else {
                    page.getPixels(rowTop, 0, srcW, 0, y0, srcW, 1)
                    cachedTopY = y0
                }
            }
            if (y1 == y0) {
                val dRow = y * canvasW
                for (x in 0 until rw) {
                    val x0 = x0s[x]
                    val x1 = x1s[x]
                    val fx = fxs[x]
                    val pA = rowTop[x0]
                    val pB = rowTop[x1]
                    val aR = ((pA ushr 16) and 0xFF).toFloat()
                    val aG = ((pA ushr 8) and 0xFF).toFloat()
                    val aB = (pA and 0xFF).toFloat()
                    val bR = ((pB ushr 16) and 0xFF).toFloat()
                    val bG = ((pB ushr 8) and 0xFF).toFloat()
                    val bB = (pB and 0xFF).toFloat()
                    val r = aR + (bR - aR) * fx
                    val g = aG + (bG - aG) * fx
                    val b = aB + (bB - aB) * fx
                    val dst = dRow + x
                    chw[dst] = (b / 255f - 0.485f) / 0.229f
                    chw[plane + dst] = (g / 255f - 0.456f) / 0.224f
                    chw[plane2 + dst] = (r / 255f - 0.406f) / 0.225f
                }
            } else {
                if (y1 != cachedBotY) {
                    page.getPixels(rowBot, 0, srcW, 0, y1, srcW, 1)
                    cachedBotY = y1
                }
                val fy = fys[y]
                val wy0 = 1f - fy
                val dRow = y * canvasW
                for (x in 0 until rw) {
                    val x0 = x0s[x]
                    val x1 = x1s[x]
                    val fx = fxs[x]
                    val pA = rowTop[x0]
                    val pB = rowTop[x1]
                    val pC = rowBot[x0]
                    val pD = rowBot[x1]
                    val aR = ((pA ushr 16) and 0xFF).toFloat()
                    val aG = ((pA ushr 8) and 0xFF).toFloat()
                    val aB = (pA and 0xFF).toFloat()
                    val bR = ((pB ushr 16) and 0xFF).toFloat()
                    val bG = ((pB ushr 8) and 0xFF).toFloat()
                    val bB = (pB and 0xFF).toFloat()
                    val cR = ((pC ushr 16) and 0xFF).toFloat()
                    val cG = ((pC ushr 8) and 0xFF).toFloat()
                    val cB = (pC and 0xFF).toFloat()
                    val dR = ((pD ushr 16) and 0xFF).toFloat()
                    val dG = ((pD ushr 8) and 0xFF).toFloat()
                    val dB = (pD and 0xFF).toFloat()
                    val r = (aR + (bR - aR) * fx) * wy0 + (cR + (dR - cR) * fx) * fy
                    val g = (aG + (bG - aG) * fx) * wy0 + (cG + (dG - cG) * fx) * fy
                    val b = (aB + (bB - aB) * fx) * wy0 + (cB + (dB - cB) * fx) * fy
                    val dst = dRow + x
                    chw[dst] = (b / 255f - 0.485f) / 0.229f
                    chw[plane + dst] = (g / 255f - 0.456f) / 0.224f
                    chw[plane2 + dst] = (r / 255f - 0.406f) / 0.225f
                }
            }
        }
        return PpocrDetectorInputArray(chw, canvasW, canvasH, rw, rh)
    }

    /**
     * DBNet（m-i-t default 偵測器）前處理：resize_aspect_ratio（矩形、pad 到 MULT=256 倍數）+ 正規化 /127.5-1（[-1,1]，非 ctd /255）+ 可選銳利化。
     * ported from manga_translator/detection/default.py:_infer + default_utils/imgproc.py:resize_aspect_ratio @ d5a3eee
     * ★★ 為何 resize_aspect 而非正方形 letterbox：**ncnn 對正方形 832-992 尺寸帶有 heap corruption bug（malloc crash，x86+arm64 同）**。
     *   pad 到 256 倍數 → 輸入維度永遠是 256 倍數（768/1024/1280）、永不落 crash 帶。這也正是 m-i-t 這樣設計的原因。
     *   long 邊縮到 [size]、按比例縮 short 邊，兩邊各 pad 右/下到 256 倍數（origin 左上）；ratio=size/max(H,W)，座標反算 ÷ratio。
     */
    fun detectorChwDbnet(input: AnalysisRgb, size: Int, sharpen: Boolean): DetectorInputArray {
        require(size > 0) { "Detector input size must be positive: $size" }
        val page = input.bitmap
        val mult = 256
        val ratio = size.toFloat() / max(page.width, page.height) // target_ratio（long 邊縮到 size）
        val tw = (page.width * ratio).roundToInt().coerceAtLeast(1)
        val th = (page.height * ratio).roundToInt().coerceAtLeast(1)
        val inW = tw + (mult - tw % mult) % mult // pad 右到 256 倍數
        val inH = th + (mult - th % mult) % mult // pad 下到 256 倍數

        val scaled = Bitmap.createScaledBitmap(page, tw, th, true)
        var canvas: Bitmap? = null
        return try {
            val area = inW * inH
            val area2 = 2 * area
            val lut = DBNET_LUT
            val chw = FloatArray(3 * area)
            val isSrgb = Build.VERSION.SDK_INT < Build.VERSION_CODES.O ||
                scaled.colorSpace == null ||
                scaled.colorSpace!!.isSrgb
            val canReadDirectly = scaled.config == Bitmap.Config.ARGB_8888 && isSrgb
            if (canReadDirectly) {
                if (!sharpen) {
                    val chunkRows = minOf(CHUNK_ROWS, th)
                    val buf = IntArray(tw * chunkRows)
                    for (y0 in 0 until th step CHUNK_ROWS) {
                        val rows = minOf(CHUNK_ROWS, th - y0)
                        scaled.getPixels(buf, 0, tw, 0, y0, tw, rows)
                        for (dy in 0 until rows) {
                            val srcRow = dy * tw
                            val dstRow = (y0 + dy) * inW
                            for (x in 0 until tw) {
                                val p = buf[srcRow + x]
                                val dst = dstRow + x
                                chw[dst] = lut[(p shr 16) and 0xFF]
                                chw[area + dst] = lut[(p shr 8) and 0xFF]
                                chw[area2 + dst] = lut[p and 0xFF]
                            }
                            if (tw < inW) {
                                chw.fill(-1f, dstRow + tw, dstRow + inW)
                                chw.fill(-1f, area + dstRow + tw, area + dstRow + inW)
                                chw.fill(-1f, area2 + dstRow + tw, area2 + dstRow + inW)
                            }
                        }
                    }
                } else {
                    val pixels = IntArray(tw * th)
                    scaled.getPixels(pixels, 0, tw, 0, 0, tw, th)
                    unsharp(pixels, tw, tw, th, 1.5f) // 只銳化有效區 [0:th,0:tw]
                    for (y in 0 until th) {
                        val srcRow = y * tw
                        val dstRow = y * inW
                        for (x in 0 until tw) {
                            val p = pixels[srcRow + x]
                            val dst = dstRow + x
                            chw[dst] = lut[(p shr 16) and 0xFF]
                            chw[area + dst] = lut[(p shr 8) and 0xFF]
                            chw[area2 + dst] = lut[p and 0xFF]
                        }
                        if (tw < inW) {
                            chw.fill(-1f, dstRow + tw, dstRow + inW)
                            chw.fill(-1f, area + dstRow + tw, area + dstRow + inW)
                            chw.fill(-1f, area2 + dstRow + tw, area2 + dstRow + inW)
                        }
                    }
                }
                if (th < inH) {
                    val padStart = th * inW
                    chw.fill(-1f, padStart, area)
                    chw.fill(-1f, area + padStart, area2)
                    chw.fill(-1f, area2 + padStart, 3 * area)
                }
            } else {
                canvas = Bitmap.createBitmap(inW, inH, Bitmap.Config.ARGB_8888) // pad 區＝黑(RGB0)
                // Model geometry is in pixels; a density-aware float draw would rescale it again.
                Canvas(canvas).drawBitmap(scaled, null, Rect(0, 0, tw, th), null)
                val pixels = IntArray(area)
                canvas.getPixels(pixels, 0, inW, 0, 0, inW, inH)
                if (sharpen) unsharp(pixels, inW, tw, th, 1.5f) // 只銳化有效區 [0:th,0:tw]
                for (i in 0 until area) {
                    val p = pixels[i]
                    chw[i] = lut[(p shr 16) and 0xFF]
                    chw[area + i] = lut[(p shr 8) and 0xFF]
                    chw[area2 + i] = lut[p and 0xFF]
                }
            }
            DetectorInputArray(chw, ratio, inW, inH)
        } finally {
            if (scaled !== page) scaled.recycle()
            canvas?.recycle()
        }
    }

    // unsharp mask（separable Gaussian σ≈2 的 9-tap + amount，比照桌面 sharp960.py 的 GaussianBlur+addWeighted）。
    // 只處理 letterbox 有效區 [0:nh,0:nw]（黑邊不動）；per-channel（R/G/B），alpha 保留。
    private val GK = floatArrayOf(0.02763f, 0.06630f, 0.12383f, 0.18018f, 0.20416f, 0.18018f, 0.12383f, 0.06630f, 0.02763f)

    private fun unsharp(px: IntArray, stride: Int, nw: Int, nh: Int, amount: Float) {
        val rad = 4
        // Channels are processed serially; retain just two scratch planes for the whole operation.
        val orig = FloatArray(nw * nh)
        val tmp = FloatArray(nw * nh)
        fun channel(shift: Int) {
            for (y in 0 until nh) for (x in 0 until nw) orig[y * nw + x] = ((px[y * stride + x] shr shift) and 0xFF).toFloat()
            for (y in 0 until nh) for (x in 0 until nw) {
                var s = 0f
                for (k in -rad..rad) s += orig[y * nw + (x + k).coerceIn(0, nw - 1)] * GK[k + rad]
                tmp[y * nw + x] = s
            }
            for (y in 0 until nh) for (x in 0 until nw) {
                var s = 0f
                for (k in -rad..rad) s += tmp[(y + k).coerceIn(0, nh - 1) * nw + x] * GK[k + rad]
                // The vertical pass can commit directly; orig/tmp never read the modified pixels.
                val i = y * nw + x
                val v = (orig[i] + amount * (orig[i] - s)).roundToInt().coerceIn(0, 255)
                val di = y * stride + x
                px[di] = (px[di] and (0xFF shl shift).inv()) or (v shl shift)
            }
        }
        channel(16); channel(8); channel(0)
    }
}
