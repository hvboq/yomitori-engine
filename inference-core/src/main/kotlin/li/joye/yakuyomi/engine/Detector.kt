package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.util.Log
import java.io.File
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * DBNet 文字行偵測器（m-i-t default detector，ResNet34+DB head；純 NCNN，產品 arm64 NCNN 必在）。
 * 讀對率贏退役的 comic-text-detector 1.6–2.5×（真機定案，見 memory dbnet-detector-ncnn）。
 *
 * ported from manga_translator/detection/default_utils/ @ d5a3eee
 *   db logits → sigmoid → 二值化 → 連通元件 → minAreaRect → unclip 膨脹 → 旋轉四邊形。
 * 參數由 [DetectorConfig] 提供（§5 第一層）。
 */
class Detector(
    modelPath: String,
    private val cfg: DetectorConfig = DetectorConfig(),
    /** Net 的建法與推論路徑；翻譯用預設，夜讀依是否讓路選 [NcnnFlavor.NIGHT_LOCKED]／[NcnnFlavor.NIGHT_FREE]。 */
    flavor: NcnnFlavor = NcnnFlavor.DEFAULT,
) : AutoCloseable {

    // The default multi-threaded Net can produce different out1 masks for identical input on ARM64.
    private val flavor = if (flavor.numThreads > 0) flavor else flavor.copy(numThreads = 1)

    @Volatile
    private var ncnnHandle: Long = 0L
    private val handleLock = ReentrantReadWriteLock()
    private val dualOutputLegacyDbnet: Boolean
    /** 實際生效的後端；無 adb 時由呼叫端寫進 log/圖確認。 */
    val ep: String = "NCNN-CPU"

    init {
        check(modelPath.endsWith(".param")) { "偵測需 NCNN `.param` 模型：$modelPath" }
        check(NcnnBackend.available) { "NCNN 原生庫未載入，無法偵測" }
        dualOutputLegacyDbnet = hasOut1Blob(modelPath)
        val bin = modelPath.removeSuffix(".param") + ".bin"
        ncnnHandle = NcnnBackend.createNet(modelPath, bin, this.flavor)
        check(ncnnHandle != 0L) { "NCNN 偵測模型載入失敗：$modelPath" }
        Log.i(TAG, "NCNN detector loaded $modelPath (legacyDual=$dualOutputLegacyDbnet) ${this.flavor}")
    }

    /** Read only while the caller owns an idle lifetime lease; never resolves or reloads a model. */
    @EngineRuntimeDiagnosticsApi
    fun runtimeDiagnostics(): DetectorRuntimeSnapshot = handleLock.readLock().withLock {
        DetectorRuntimeSnapshot(
            configuration = cfg.configurationDiagnostics(),
            requestedThreads = detectorRuntimeThreadRequest(flavor),
            serializeInference = flavor.serialize,
            lowPriority = flavor.lowPriority,
            net = observeRuntimeNet(ncnnHandle),
        )
    }

    /**
     * out0=db（2ch，ch0=raw logits→Kotlin 補 sigmoid）、out1=mask（1ch，半/全解析度平台不定、已 sigmoid）。
     * 後處理＝[linesFromProbMap]（連通元件+minAreaRect+unclip；score=component-mean prob＝DB box_score_fast）。
     */
    fun detect(page: Bitmap): Detection = AnalysisRgb.acquire(page).use(::detectAnalysis)

    @InternalEngineApi
    fun isLegacyDualOutput(): Boolean = dualOutputLegacyDbnet

    /** Borrow one page-owned RGB view; the caller keeps it alive through this synchronous call. */
    fun detectAnalysis(input: AnalysisRgb): Detection {
        if (!dualOutputLegacyDbnet) {
            return detectPpocrAnalysis(input)
        }
        val page = input.bitmap
        val pre = ImageOps.detectorChwDbnet(input, cfg.dbnetInputSize, cfg.detectUnsharp)
        val inW = pre.w
        val inH = pre.h
        val area = inW * inH
        val db = FloatArray(area)
        // ★ mask 尺寸半/全解析平台不定（x86 半解析 inW/2×inH/2、arm64 實測全解析 inW×inH）→ 緩衝配全解析上限、實際尺寸由 rc 回。
        val mask = FloatArray(area)
        val rc = forward(pre.chw, inW, inH, db, mask)
        val mw = rc / 10000 // JNI 回 mask.w*10000+mask.h（實際 mask 尺寸，不假設半/全解析）
        val mh = rc % 10000
        // db ch0 = raw logits → sigmoid → prob（ctd 的 out0 已 sigmoid、DBNet 沒有）；網格＝矩形 inW×inH
        sigmoidForThreshold(db, db, area, cfg.dbBinThreshold)
        val lines = linesFromProbMap(
            cfg, db, inW, inH, pre.ratio, page.width, page.height,
            cfg.dbBinThreshold, cfg.dbBoxThreshold, cfg.dbUnclipRatio,
        )
        // mask（已 sigmoid）→ 原圖尺寸筆畫遮罩。mask 空間 ratio = pre.ratio × mw/inW（半解析=ratio/2、全解析=ratio，動態）。
        val textMask = segToMask(cfg, mask, mw, mh, pre.ratio * mw.toFloat() / inW, page.width, page.height)
        Log.i(TAG, "DBNet 偵測到 ${lines.size} 行（in ${inW}x$inH mask ${mw}x$mh）")
        return Detection(lines, textMask)
    }

    /** Borrow one page-owned RGB view and decode only text lines when S6 supplies the removal mask. */
    @InternalEngineApi
    fun detectLinesOnlyAnalysis(input: AnalysisRgb): List<TextLine> {
        if (dualOutputLegacyDbnet) {
            return detectAnalysis(input).let { det ->
                det.textMask.recycle()
                det.lines
            }
        }
        val page = input.bitmap
        val pre = ImageOps.detectorChwPpocrv6(input, cfg.dbnetInputSize, cfg.detectUnsharp)
        val probCanvas = FloatArray(pre.canvasW * pre.canvasH)
        forwardPpocr(pre.chw, pre.canvasW, pre.canvasH, probCanvas)
        val lines = AidokuDbPostprocessor.decode(
            prob = probCanvas,
            mapWidth = pre.resizedW,
            mapHeight = pre.resizedH,
            mapStride = pre.canvasW,
            sourceWidth = page.width,
            sourceHeight = page.height,
            threshold = cfg.dbBinThreshold.toDouble(),
            boxThreshold = cfg.dbBoxThreshold.toDouble(),
            unclipRatio = cfg.dbUnclipRatio.toDouble(),
            minBoxSide = cfg.minSide.toDouble(),
        )
        Log.i(TAG, "PP-OCRv6-Manga 偵測到 ${lines.size} 行（lines-only, canvas ${pre.canvasW}x${pre.canvasH} map ${pre.resizedW}x${pre.resizedH}）")
        return lines
    }

    private fun detectPpocrAnalysis(input: AnalysisRgb): Detection {
        val page = input.bitmap
        val pre = ImageOps.detectorChwPpocrv6(input, cfg.dbnetInputSize, cfg.detectUnsharp)
        val probCanvas = FloatArray(pre.canvasW * pre.canvasH)
        forwardPpocr(pre.chw, pre.canvasW, pre.canvasH, probCanvas)
        val lines = AidokuDbPostprocessor.decode(
            prob = probCanvas,
            mapWidth = pre.resizedW,
            mapHeight = pre.resizedH,
            mapStride = pre.canvasW,
            sourceWidth = page.width,
            sourceHeight = page.height,
            threshold = cfg.dbBinThreshold.toDouble(),
            boxThreshold = cfg.dbBoxThreshold.toDouble(),
            unclipRatio = cfg.dbUnclipRatio.toDouble(),
            minBoxSide = cfg.minSide.toDouble(),
        )
        val textMask = probWindowToMask(
            cfg = cfg,
            prob = probCanvas,
            stride = pre.canvasW,
            windowW = pre.resizedW,
            windowH = pre.resizedH,
            origW = page.width,
            origH = page.height,
        )
        Log.i(TAG, "PP-OCRv6-Manga 偵測到 ${lines.size} 行（canvas ${pre.canvasW}x${pre.canvasH} map ${pre.resizedW}x${pre.resizedH}）")
        return Detection(lines, textMask)
    }

    private fun forwardPpocr(chw: FloatArray, inW: Int, inH: Int, probOut: FloatArray) {
        val rc = handleLock.readLock().withLock {
            check(ncnnHandle != 0L) { "NCNN detector handle is closed" }
            NcnnBackend.extract(ncnnHandle, chw, inW, inH, 3, PPOCR_OUT_NAMES, arrayOf(probOut), flavor)
        }
        check(rc == 0) { formatForwardFailure(rc, inW, inH) }
    }

    /** Keep page inference and warm-up on the same Net, forward gate and native I/O checks. */
    private fun forward(
        chw: FloatArray,
        inW: Int,
        inH: Int,
        db: FloatArray,
        mask: FloatArray,
    ): Int {
        val rc = handleLock.readLock().withLock {
            NcnnBackend.detectDbnet(ncnnHandle, chw, inW, inH, db, mask, flavor)
        }
        check(rc > 0) { formatForwardFailure(rc, inW, inH) }
        return rc
    }

    /**
     * Warm the existing Net once on the smallest valid detector canvas (`64x64` for PP-OCRv6 stride-32,
     * `256x256` for legacy DBNet).
     */
    fun warmUp() {
        if (!dualOutputLegacyDbnet) {
            val side = PPOCR_WARM_UP_INPUT_SIZE
            val area = side * side
            val whiteChw = FloatArray(3 * area)
            whiteChw.fill((1f - 0.485f) / 0.229f, 0, area)
            whiteChw.fill((1f - 0.456f) / 0.224f, area, 2 * area)
            whiteChw.fill((1f - 0.406f) / 0.225f, 2 * area, 3 * area)
            forwardPpocr(whiteChw, side, side, FloatArray(area))
            return
        }
        val side = WARM_UP_INPUT_SIZE
        val area = side * side
        // The former transparent blank is analyzed over white: RGB255 / 127.5 - 1 == +1.
        forward(FloatArray(3 * area) { 1f }, side, side, FloatArray(area), FloatArray(area))
    }

    /**
     * seg 還原成原圖尺寸的二值文字遮罩。前處理＝圖貼左上、pad 右下（ImageOps.detectorChwDbnet），
     * 故有效區＝seg[0:nh, 0:nw]（nw=round(origW*ratio)、nh=round(origH*ratio)）→ 縮回原圖 → 門檻。
     * 對齊 parity/seg_validate.py（裁 pad → cv2.resize 雙線性 → >segThreshold）。
     */

    override fun close() {
        handleLock.writeLock().withLock {
            val h = ncnnHandle
            if (h == 0L) return
            ncnnHandle = 0L
            NcnnBackend.releaseNet(h)
        }
    }

    companion object {
        private const val TAG = "Detector"
        private const val WARM_UP_INPUT_SIZE = 256
        private const val PPOCR_WARM_UP_INPUT_SIZE = 64
        private const val MASK_ON = 0xFFFFFFFF.toInt()
        private const val MASK_OFF = 0xFF000000.toInt()
        private val PPOCR_OUT_NAMES = arrayOf("out0")

        internal fun hasOut1Blob(paramPath: String): Boolean = runCatching {
            File(paramPath).useLines { lines ->
                lines.drop(2).any { line ->
                    val tokens = line.trim().split(Regex("\\s+"))
                    tokens.size > 4 && "out1" in tokens.subList(4, tokens.size)
                }
            }
        }.getOrDefault(false)

        private fun probWindowToMask(
            cfg: DetectorConfig,
            prob: FloatArray,
            stride: Int,
            windowW: Int,
            windowH: Int,
            origW: Int,
            origH: Int,
        ): Bitmap {
            val nw = windowW.coerceAtLeast(1)
            val nh = windowH.coerceAtLeast(1)
            val th = (cfg.segThreshold * 255f).toInt()
            val gray = IntArray(nw * nh)
            if (nw == origW && nh == origH) {
                for (y in 0 until nh) {
                    val srow = y * stride
                    val drow = y * nw
                    for (x in 0 until nw) {
                        val sample = prob[srow + x]
                        val v = if (sample.isFinite()) (sample * 255f).toInt().coerceIn(0, 255) else 0
                        gray[drow + x] = if (v > th) MASK_ON else MASK_OFF
                    }
                }
                return Bitmap.createBitmap(gray, origW, origH, Bitmap.Config.ARGB_8888)
            }
            for (y in 0 until nh) {
                val srow = y * stride
                val drow = y * nw
                for (x in 0 until nw) {
                    val sample = prob[srow + x]
                    val v = if (sample.isFinite()) (sample * 255f).toInt().coerceIn(0, 255) else 0
                    gray[drow + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
                }
            }
            val small = Bitmap.createBitmap(gray, nw, nh, Bitmap.Config.ARGB_8888)
            val scaled = try {
                Bitmap.createScaledBitmap(small, origW, origH, true)
            } catch (t: Throwable) {
                small.recycle()
                throw t
            }
            if (scaled !== small) small.recycle()
            if (scaled !== small && scaled.isMutable && scaled.config == Bitmap.Config.ARGB_8888) {
                var transferred = false
                return try {
                    val chunkRows = minOf(64, origH)
                    val buf = IntArray(origW * chunkRows)
                    for (y in 0 until origH step chunkRows) {
                        val rows = minOf(chunkRows, origH - y)
                        val count = origW * rows
                        scaled.getPixels(buf, 0, origW, 0, y, origW, rows)
                        for (i in 0 until count) {
                            buf[i] = if ((buf[i] and 0xFF) > th) MASK_ON else MASK_OFF
                        }
                        scaled.setPixels(buf, 0, origW, 0, y, origW, rows)
                    }
                    transferred = true
                    scaled
                } finally {
                    if (!transferred) scaled.recycle()
                }
            }
            val px = try {
                IntArray(origW * origH).also { scaled.getPixels(it, 0, origW, 0, 0, origW, origH) }
            } finally {
                scaled.recycle()
            }
            for (i in px.indices) px[i] = if ((px[i] and 0xFF) > th) MASK_ON else MASK_OFF
            return Bitmap.createBitmap(px, origW, origH, Bitmap.Config.ARGB_8888)
        }

        internal fun formatForwardFailure(rc: Int, inW: Int, inH: Int): String = when (rc) {
            -1 -> "NCNN DBNet 輸出為空／型別不符或 handle 無效 (rc=-1)"
            -2 -> "NCNN DBNet 輸入尺寸或緩衝長度無效 (rc=-2, in=${inW}x$inH)"
            -3 -> "NCNN DBNet extractor input/extract 失敗 (rc=-3)"
            -4 -> "NCNN DBNet 輸出尺寸與輸入 ${inW}x$inH 不符或超出緩衝上限 (rc=-4)"
            -100 -> "NCNN DBNet 原生記憶體不足或 JNI 例外 (rc=-100)"
            else -> "NCNN DBNet forward 失敗 (rc=$rc, in=${inW}x$inH)"
        }

        /**
         * DBNet 的前處理：resize_aspect 到長邊 [size]、pad 到 256 倍數、/127.5−1。
         *
         * 公開出來是為了讓**替代推論後端**（例如 int8 ONNX 走 ORT）走完全相同的前處理——
         * 前處理差一點，後面所有門檻就都歪了。
         */
        fun preprocess(
            page: Bitmap,
            size: Int = DetectorConfig().dbnetInputSize,
            sharpen: Boolean = false,
        ): DetectorInput = AnalysisRgb.acquire(page).use { input ->
            val pre = ImageOps.detectorChwDbnet(input, size, sharpen)
            DetectorInput(pre.chw, pre.ratio, pre.w, pre.h)
        }

        /**
         * 從前向輸出做完整後處理：DB 機率圖 → 文字行四邊形，筆畫遮罩 → 原圖尺寸 Bitmap。
         *
         * [db] 是模型第一個輸出的 **raw logits**（2 通道，只用 ch0，內部補 sigmoid）；
         * [mask] 是第二個輸出（已 sigmoid），尺寸 [mw]×[mh] 可與輸入不同（半／全解析都吃）。
         *
         * 與 [detect] 共用同一套後處理，所以換推論後端不會換行為。
         */
        fun postprocess(
            db: FloatArray,
            mask: FloatArray,
            mw: Int,
            mh: Int,
            input: DetectorInput,
            pageW: Int,
            pageH: Int,
            cfg: DetectorConfig = DetectorConfig(),
        ): Detection {
            require(input.w > 0 && input.h > 0 && input.w.toLong() * input.h <= db.size) {
                "DBNet probability grid ${input.w}x${input.h} exceeds buffer size ${db.size}"
            }
            val area = input.w * input.h
            val prob = FloatArray(area)
            sigmoidForThreshold(db, prob, area, cfg.dbBinThreshold)
            val lines = linesFromProbMap(
                cfg, prob, input.w, input.h, input.ratio, pageW, pageH,
                cfg.dbBinThreshold, cfg.dbBoxThreshold, cfg.dbUnclipRatio,
            )
            val textMask = segToMask(
                cfg, mask, mw, mh, input.ratio * mw.toFloat() / input.w, pageW, pageH,
            )
            return Detection(lines, textMask)
        }

        private fun sigmoidForThreshold(src: FloatArray, dst: FloatArray, area: Int, thresh: Float) {
            if (thresh in 1e-5f..0.9999f) {
                val logitLo = ln(thresh.toDouble() / (1.0 - thresh.toDouble())).toFloat() - 0.05f
                for (i in 0 until area) {
                    val raw = src[i]
                    dst[i] = if (raw > logitLo) 1f / (1f + exp(-raw)) else 0f
                }
            } else {
                for (i in 0 until area) {
                    dst[i] = 1f / (1f + exp(-src[i]))
                }
            }
        }

        private fun segToMask(
            cfg: DetectorConfig,
            s: FloatArray,
            srcW: Int,
            srcH: Int,
            ratio: Float,
            origW: Int,
            origH: Int,
        ): Bitmap {
            val nw = (origW * ratio).roundToInt().coerceIn(1, srcW)
            val nh = (origH * ratio).roundToInt().coerceIn(1, srcH)
            val th = (cfg.segThreshold * 255f).toInt()
            // 有效區轉灰階小圖
            val gray = IntArray(nw * nh)
            if (nw == origW && nh == origH) {
                // Fast path 1: 1:1 resolution needs no intermediate Bitmap or scaling.
                for (y in 0 until nh) {
                    val srow = y * srcW
                    val drow = y * nw
                    for (x in 0 until nw) {
                        val sample = s[srow + x]
                        val v = if (sample.isFinite()) (sample * 255f).toInt().coerceIn(0, 255) else 0
                        gray[drow + x] = if (v > th) MASK_ON else MASK_OFF
                    }
                }
                return Bitmap.createBitmap(gray, origW, origH, Bitmap.Config.ARGB_8888)
            }
            for (y in 0 until nh) {
                val srow = y * srcW
                val drow = y * nw
                for (x in 0 until nw) {
                    val sample = s[srow + x]
                    val v = if (sample.isFinite()) (sample * 255f).toInt().coerceIn(0, 255) else 0
                    gray[drow + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
                }
            }
            val small = Bitmap.createBitmap(gray, nw, nh, Bitmap.Config.ARGB_8888)
            val scaled = try {
                Bitmap.createScaledBitmap(small, origW, origH, true) // 雙線性，比照 cv2.resize
            } catch (t: Throwable) {
                small.recycle()
                throw t
            }
            if (scaled !== small) {
                small.recycle()
            }
            if (scaled !== small && scaled.isMutable && scaled.config == Bitmap.Config.ARGB_8888) {
                // Fast path 2: threshold scaled in-place in 64-row chunks and return it directly.
                var transferred = false
                return try {
                    val chunkRows = minOf(64, origH)
                    val buf = IntArray(origW * chunkRows)
                    for (y in 0 until origH step chunkRows) {
                        val rows = minOf(chunkRows, origH - y)
                        val count = origW * rows
                        scaled.getPixels(buf, 0, origW, 0, y, origW, rows)
                        for (i in 0 until count) {
                            buf[i] = if ((buf[i] and 0xFF) > th) MASK_ON else MASK_OFF
                        }
                        scaled.setPixels(buf, 0, origW, 0, y, origW, rows)
                    }
                    transferred = true
                    scaled
                } finally {
                    if (!transferred) scaled.recycle()
                }
            }
            val px = try {
                IntArray(origW * origH).also { scaled.getPixels(it, 0, origW, 0, 0, origW, origH) }
            } finally {
                scaled.recycle()
            }
            for (i in px.indices) px[i] = if ((px[i] and 0xFF) > th) MASK_ON else MASK_OFF
            return Bitmap.createBitmap(px, origW, origH, Bitmap.Config.ARGB_8888)
        }

        private fun linesFromProbMap(
            cfg: DetectorConfig,
            prob: FloatArray,
            gridW: Int,
            gridH: Int,
            ratio: Float,
            origW: Int,
            origH: Int,
            binThresh: Float,
            scoreThresh: Float,
            unclip: Float,
        ): List<TextLine> {
            require(gridW > 0 && gridH > 0 && gridW.toLong() * gridH <= prob.size) {
                "DBNet probability grid ${gridW}x$gridH exceeds buffer size ${prob.size}"
            }
            val area = gridW * gridH
            val thresh = binThresh
            val visited = BooleanArray(area)
            var stack = IntArray(minOf(area, 4096))
            val out = ArrayList<TextLine>()
            val canPackCoords = gridW <= 32767 && gridH <= 32767
            var boundaryPacked = if (canPackCoords) IntArray(minOf(area, 1024)) else IntArray(0)
            val boundaryFallback = if (canPackCoords) null else ArrayList<Pt>()

            for (seedY in 0 until gridH) {
                val seedRow = seedY * gridW
                for (seedX in 0 until gridW) {
                    val seed = seedRow + seedX
                    if (visited[seed] || !(prob[seed] > thresh)) continue

                    var sp = 0
                    stack[sp++] = if (canPackCoords) (seedY shl 16) or seedX else seed
                    visited[seed] = true
                    var boundaryCount = 0
                    boundaryFallback?.clear()
                    var sum = 0f
                    var cnt = 0

                    while (sp > 0) {
                        val entry = stack[--sp]
                        val x: Int
                        val y: Int
                        val idx: Int
                        if (canPackCoords) {
                            y = entry ushr 16
                            x = entry and 0xFFFF
                            idx = y * gridW + x
                        } else {
                            idx = entry
                            x = idx % gridW
                            y = idx / gridW
                        }
                        sum += prob[idx]
                        cnt++
                        var isBoundary = false

                        var dy = -1
                        while (dy <= 1) {
                            val ny = y + dy
                            val yValid = ny in 0 until gridH
                            val nRow = if (yValid) ny * gridW else 0
                            var dx = -1
                            while (dx <= 1) {
                                if (dx != 0 || dy != 0) {
                                    val nx = x + dx
                                    if (yValid && nx in 0 until gridW) {
                                        val nidx = nRow + nx
                                        if (prob[nidx] > thresh) {
                                            if (!visited[nidx]) {
                                                visited[nidx] = true
                                                if (sp == stack.size) {
                                                    val nextCap = minOf(area.toLong(), stack.size.toLong() * 2L).toInt()
                                                    stack = stack.copyOf(nextCap)
                                                }
                                                stack[sp++] = if (canPackCoords) (ny shl 16) or nx else nidx
                                            }
                                        } else if (dx == 0 || dy == 0) {
                                            isBoundary = true
                                        }
                                    } else if (dx == 0 || dy == 0) {
                                        isBoundary = true
                                    }
                                }
                                dx++
                            }
                            dy++
                        }
                        if (isBoundary) {
                            if (canPackCoords) {
                                if (boundaryCount == boundaryPacked.size) {
                                    val nextCap = minOf(area.toLong(), boundaryPacked.size.toLong() * 2L).toInt()
                                    boundaryPacked = boundaryPacked.copyOf(nextCap)
                                }
                                boundaryPacked[boundaryCount++] = (x shl 16) or y
                            } else {
                                boundaryFallback!!.add(Pt(x.toFloat(), y.toFloat()))
                            }
                        }
                    }

                    val score = if (cnt > 0) sum / cnt else 0f
                    if (score < scoreThresh) continue
                    val rect = if (canPackCoords) {
                        Geometry.minAreaRectFromPacked(boundaryPacked, boundaryCount)
                    } else {
                        Geometry.minAreaRect(boundaryFallback!!)
                    } ?: continue
                    if (min(rect.w, rect.h) < cfg.minSide) continue

                    val quad = rect.unclip(unclip).corners().map {
                        Pt(
                            (it.x / ratio).coerceIn(0f, origW.toFloat()),
                            (it.y / ratio).coerceIn(0f, origH.toFloat()),
                        )
                    }
                    out.add(TextLine(quad, score))
                }
            }
            return out
        }
    }
}

/** 偵測結果：文字行 ＋ 原圖尺寸的細筆畫文字遮罩（去字用，§去字升級）。 */
/** DBNet 的前處理結果，給 [Detector.postprocess] 與替代推論後端用。 */
class DetectorInput(val chw: FloatArray, val ratio: Float, val w: Int, val h: Int)

class Detection(val lines: List<TextLine>, val textMask: Bitmap)
