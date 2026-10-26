package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.Log
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/**
 * 去字（text removal）。真機 A/B 定案＝兩門別，皆純 NCNN（`.param`/`.bin`）：
 *  - **boxfill（快速去字）**：逐區把去字遮罩像素平塗成背景色。瞬間、不跑模型；乾淨白泡完美、壓畫面是平色塊。
 *  - **aot（AI 去字·預設）**：有充分 RGB/空間背景證據的平色區只填既有去字遮罩；不確定區保留 AOT-GAN。
 *    AOT-GAN（m-i-t 漫畫權重）整頁一次縮到 [InpainterConfig.tileSize]（768）重建背景，只貼回不確定區的遮罩。
 *    全卷積 → 任意尺寸；768＝畫質/記憶體/藏在翻譯下（§8 去字‖翻譯重疊）的甜蜜點。
 *
 * AOT I/O 契約（對齊 parity/inpaint_parity.py）：img∈[-1,1] 且洞歸零（m-i-t `img*(1-mask)`）、mask∈{0,1}(1=擦)、輸出∈[-1,1]。
 * LaMa（整頁縮 512 必糊）與 AOT 逐格（原生解析度·CPU 太貴）皆已退役移除；GPU/Vulkan 實測算不對 AOT-GAN（見 memory ncnn-vulkan-fp16）。
 */
class Inpainter(
    modelPath: String,
    private val cfg: InpainterConfig = InpainterConfig(),
) : AutoCloseable {

    private var ncnnHandle: Long = 0L
    /** 實際生效的後端；無 adb 時由呼叫端寫進 log/圖確認。 */
    val ep: String = "NCNN-CPU"

    init {
        check(modelPath.endsWith(".param")) { "去字需 NCNN `.param` 模型（AOT-GAN）：$modelPath" }
        check(NcnnBackend.available) { "NCNN 原生庫未載入，無法去字" }
        val bin = modelPath.removeSuffix(".param") + ".bin"
        // One AOT thread avoids the repeat instability observed with parallel FP16 inference.
        // This workaround does not establish the underlying native cause.
        ncnnHandle = NcnnBackend.createNetEx(
            modelPath,
            bin,
            numThreads = AOT_NCNN_THREADS,
            fp16Storage = true,
            fp16Arith = true,
        )
        check(ncnnHandle != 0L) { "NCNN AOT 模型載入失敗：$modelPath" }
    }

    suspend fun inpaint(page: Bitmap, regions: List<TextRegion>, textMask: Bitmap): Bitmap {
        val context = currentCoroutineContext()
        return AnalysisRgb.acquire(page) { context.ensureActive() }.use { input ->
            inpaintAnalysis(page, input, regions, textMask)
        }
    }

    /** Only RGB model/background input is flattened; output and certainty checks retain original ARGB. */
    internal suspend fun inpaintAnalysis(
        page: Bitmap,
        input: AnalysisRgb,
        regions: List<TextRegion>,
        textMask: Bitmap,
    ): Bitmap {
        val source = input.bitmap
        require(source.width == page.width && source.height == page.height) { "RGB analysis dimensions differ" }
        val w = page.width
        val h = page.height
        currentCoroutineContext().ensureActive()
        val result = page.copy(Bitmap.Config.ARGB_8888, true)
        var transferred = false
        return try {
            val output = coroutineScope {
                currentCoroutineContext().ensureActive()
                // seg 細筆畫遮罩 ∩ 保留區 bbox（外擴 bboxPad）再膨脹：只動筆畫、限制在翻譯過的區（SFX/未譯留原圖，§11）。
                val maskPx = buildSegMask(regions, textMask, w, h)

                if (cfg.method == "boxfill") {
                    // 逐區平塗背景色：白泡乾淨無殘留、忙碌區是平色塊（要品質用 aot）。
                    val px = IntArray(w * h); source.getPixels(px, 0, w, 0, 0, w, h)
                    val tightPx = IntArray(w * h); textMask.getPixels(tightPx, 0, w, 0, 0, w, h)
                    for (r in regions.filterNot { it.preserveOriginal }) {
                        val s = bgStats(px, tightPx, r, w, h)
                        r.onArt = false; r.dbgStd = s.std; r.dbgWhite = s.meanLum // dbg 值給 sandbox 去背比較標框
                        flatFill(result, maskPx, r, s.color, cfg.bboxPad, w, h)
                    }
                    return@coroutineScope result
                }

                // Do not hallucinate colored ink in demonstrably flat balloons. Classification reads
                // original pixels only; a failed/undersampled classification always keeps AOT.
                val radius = (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1)
                val automatic = regions.filterNot { it.preserveOriginal }.mapNotNull { region ->
                    region.onArt = true
                    removalBounds(region, cfg.bboxPad.coerceAtLeast(0) + radius, w, h)?.let { bounds ->
                        val background = flatBackground(page, textMask, bounds) ?: run {
                            // Padding may touch an edge although every pixel to remove has a complete
                            // source collar. Keep prior evidence when valid; otherwise evaluate the
                            // actual mask support with the same strict RGB/spatial requirements.
                            activeMaskBounds(maskPx, w, bounds)?.takeIf { it != bounds }?.let { support ->
                                flatBackground(page, textMask, support)
                            }
                        }
                        if (background != null) {
                            region.dbgStd = background.channelStd
                            region.dbgWhite = background.meanLum
                        }
                        region to FlatBackgroundCandidate(bounds, background)
                    }
                }
                val candidates = automatic.map { it.second }
                automatic.forEachIndexed { index, (region, candidate) ->
                    val background = candidate.background ?: return@forEachIndexed
                    flatFillAutomatic(result, maskPx, candidate.bounds, background.color, flatBackgroundBlockers(index, candidates))
                    // Overlap with an uncertain/different-color region may leave some pixels for AOT.
                    region.onArt = hasMaskPixels(maskPx, w, candidate.bounds)
                }
                if (maskPx.none { (it and 0xFF) > 127 }) {
                    return@coroutineScope result
                }
                val maskBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                try {
                    maskBmp.setPixels(maskPx, 0, w, 0, 0, w, h)
                    val reconstructed = runWholeAot(source, maskBmp, w, h)
                    try {
                        currentCoroutineContext().ensureActive()
                        compositePixels(result, maskPx, reconstructed)
                    } finally {
                        reconstructed.recycle()
                    }
                    result
                } finally {
                    maskBmp.recycle()
                }
            }
            // Scope-completion cancellation must recycle an output that no caller received.
            currentCoroutineContext().ensureActive()
            transferred = true
            output
        } finally {
            // Includes mask creation, background analysis and boxfill failures, not only native AOT.
            if (!transferred) result.recycle()
        }
    }

    /**
     * 暖機：aot 方法對空白小圖跑一次 NCNN AOT session（首次 lazy 初始化在單緒完成）。
     * boxfill 只平塗、不跑該 session → 無需暖（也不會冷撞）。併發翻多頁前先呼叫一次。
     */
    fun warmUp() {
        if (cfg.method == "boxfill") return
        val w = 64
        val h = 64
        val page = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        try {
            runWholeAot(page, mask, w, h).recycle()
        } catch (t: Throwable) {
            Log.w(TAG, "去字暖機失敗：${t.message}")
        } finally {
            page.recycle()
            mask.recycle()
        }
    }

    /** 去字遮罩 Bitmap（白＝要去字）。給重繪素材/視覺化用；與 inpaint 同一份 seg 細遮罩。 */
    fun buildMask(page: Bitmap, regions: List<TextRegion>, textMask: Bitmap): Bitmap {
        val w = page.width; val h = page.height
        val maskPx = buildSegMask(regions, textMask, w, h)
        val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        var transferred = false
        return try {
            mask.setPixels(maskPx, 0, w, 0, 0, w, h)
            transferred = true
            mask
        } finally {
            if (!transferred) mask.recycle()
        }
    }

    /**
     * seg 細遮罩＝seg 細筆畫 ∩ 已保留區的「區域 bbox 矩形（外擴 bboxPad）」（allow），再膨脹。回傳 ARGB 像素（白＝要去字）。
     * ★ 用 bbox 矩形(非緊的文字行框)＝涵蓋漢字旁的注音假名；pad 再外擴涵蓋貼 bbox 邊界的假名（桌面 auto_diag.py 實證）。
     */
    private fun buildSegMask(regions: List<TextRegion>, textMask: Bitmap, w: Int, h: Int): IntArray {
        val pad = cfg.bboxPad
        val allow = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val mask = try {
            Canvas(allow).apply {
                drawColor(Color.BLACK)
                val p = Paint().apply { color = Color.WHITE; style = Paint.Style.FILL }
                for (region in regions.filterNot { it.preserveOriginal }) {
                    drawRect(region.x0 - pad, region.y0 - pad, region.x1 + pad, region.y1 + pad, p)
                }
            }
            IntArray(w * h).also { allow.getPixels(it, 0, w, 0, 0, w, h) }
        } finally {
            allow.recycle()
        }
        // Bound scratch memory while amortizing Bitmap JNI calls over several rows.
        val seg = IntArray(w * minOf(BITMAP_CHUNK_ROWS, h))
        for (y in 0 until h step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, h - y)
            textMask.getPixels(seg, 0, w, 0, y, w, rows)
            val offset = y * w
            for (j in 0 until w * rows) {
                val i = offset + j
                mask[i] = if ((mask[i] and 0xFF) > 127 && (seg[j] and 0xFF) > 127) Color.WHITE else Color.BLACK
            }
        }
        dilate(mask, w, h, (cfg.maskDilate / 2f).roundToInt().coerceAtLeast(1))
        // Padding and dilation may otherwise eat a nearby excluded caption or SFX.
        clearProtectedMask(mask, w, protectedRegionBounds(regions, w, h))
        return mask
    }

    /** 二值遮罩可分離膨脹（先橫後縱 max-filter），radius 像素。覆蓋筆畫抗鋸齒邊緣、給去字餘裕。 */
    private fun dilate(px: IntArray, w: Int, h: Int, radius: Int) {
        if (radius <= 0) return
        val tmp = IntArray(px.size)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var on = false; var k = -radius
                while (k <= radius) { val xx = x + k; if (xx in 0 until w && (px[row + xx] and 0xFF) > 127) { on = true; break }; k++ }
                tmp[row + x] = if (on) Color.WHITE else Color.BLACK
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                var on = false; var k = -radius
                while (k <= radius) { val yy = y + k; if (yy in 0 until h && (tmp[yy * w + x] and 0xFF) > 127) { on = true; break }; k++ }
                px[y * w + x] = if (on) Color.WHITE else Color.BLACK
            }
        }
    }

    private class BgStat(val meanLum: Float, val std: Float, val color: Int)

    /** Covers every possible dilation tail, not only the original bbox + allow padding. */
    private fun removalBounds(region: TextRegion, pad: Int, w: Int, h: Int): PixelBounds? {
        val bounds = PixelBounds(
            (floor(region.x0).toInt() - pad).coerceIn(0, w),
            (floor(region.y0).toInt() - pad).coerceIn(0, h),
            (ceil(region.x1).toInt() + pad).coerceIn(0, w),
            (ceil(region.y1).toInt() + pad).coerceIn(0, h),
        )
        return bounds.takeIf { it.left < it.right && it.top < it.bottom }
    }

    /** Read before any flat fill consumes the mask; candidate ownership/fill bounds stay unchanged. */
    private fun activeMaskBounds(mask: IntArray, width: Int, within: PixelBounds): PixelBounds? {
        var left = within.right
        var top = within.bottom
        var right = within.left
        var bottom = within.top
        for (y in within.top until within.bottom) {
            val row = y * width
            for (x in within.left until within.right) {
                if ((mask[row + x] and 255) <= 127) continue
                left = minOf(left, x)
                top = minOf(top, y)
                right = maxOf(right, x + 1)
                bottom = maxOf(bottom, y + 1)
            }
        }
        return if (left < right && top < bottom) PixelBounds(left, top, right, bottom) else null
    }

    /** Bounded row scratch: no additional page-sized RGB or tight-text IntArrays. */
    private fun flatBackground(page: Bitmap, textMask: Bitmap, removal: PixelBounds): FlatBackground? {
        val collar = FlatBackgroundEvidence.COLLAR_PIXELS
        // A clipped page edge cannot provide evidence about the missing side of a text region.
        if (removal.left < collar || removal.top < collar ||
            removal.right > page.width - collar || removal.bottom > page.height - collar
        ) return null
        val bounds = PixelBounds(
            (removal.left - collar).coerceAtLeast(0),
            (removal.top - collar).coerceAtLeast(0),
            (removal.right + collar).coerceAtMost(page.width),
            (removal.bottom + collar).coerceAtMost(page.height),
        )
        val height = bounds.bottom - bounds.top
        val evidence = FlatBackgroundEvidence(bounds.width, height)
        val pixels = IntArray(bounds.width * minOf(BITMAP_CHUNK_ROWS, height))
        val text = IntArray(pixels.size)
        for (y in 0 until height step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, height - y)
            page.getPixels(pixels, 0, bounds.width, bounds.left, bounds.top + y, bounds.width, rows)
            textMask.getPixels(text, 0, bounds.width, bounds.left, bounds.top + y, bounds.width, rows)
            for (dy in 0 until rows) for (x in 0 until bounds.width) {
                val i = dy * bounds.width + x
                evidence.observe(x, y + dy, pixels[i], (text[i] and 0xFF) > 127)
            }
        }
        return evidence.classify()
    }

    /** Fill only claimed mask pixels; uncertain overlaps and protected mask holes remain untouched. */
    private fun flatFillAutomatic(result: Bitmap, mask: IntArray, bounds: PixelBounds, color: Int, blockers: List<PixelBounds>) {
        val height = bounds.bottom - bounds.top
        val pixels = IntArray(bounds.width * minOf(BITMAP_CHUNK_ROWS, height))
        for (y in bounds.top until bounds.bottom step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, bounds.bottom - y)
            result.getPixels(pixels, 0, bounds.width, bounds.left, y, bounds.width, rows)
            for (dy in 0 until rows) for (x in 0 until bounds.width) {
                val pageX = bounds.left + x
                val pageY = y + dy
                val i = pageY * result.width + pageX
                if ((mask[i] and 0xFF) > 127 && blockers.none { it.containsPixel(pageX, pageY) }) {
                    pixels[dy * bounds.width + x] = color
                    mask[i] = Color.BLACK
                }
            }
            result.setPixels(pixels, 0, bounds.width, bounds.left, y, bounds.width, rows)
        }
    }

    private fun hasMaskPixels(mask: IntArray, width: Int, bounds: PixelBounds): Boolean {
        for (y in bounds.top until bounds.bottom) for (x in bounds.left until bounds.right) {
            if ((mask[y * width + x] and 0xFF) > 127) return true
        }
        return false
    }

    /**
     * 區 bbox 內「非文字(背景)」像素的亮度均值+std+平均色。tightPx＝未膨脹 textMask（量得到筆畫間的白）。
     * boxfill 用 [BgStat.color] 平塗；std/meanLum 只給 sandbox 去背比較標框（對照用）。用行框多邊形局部遮罩避開軸對齊 bbox 角落雜訊。
     */
    private fun bgStats(px: IntArray, tightPx: IntArray, region: TextRegion, w: Int, h: Int): BgStat {
        val x0 = region.x0.toInt().coerceIn(0, w - 1)
        val y0 = region.y0.toInt().coerceIn(0, h - 1)
        val x1 = region.x1.toInt().coerceIn(x0 + 1, w)
        val y1 = region.y1.toInt().coerceIn(y0 + 1, h)
        val bw = x1 - x0; val bh = y1 - y0
        val qmBmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
        val qm = try {
            Canvas(qmBmp).apply {
                drawColor(Color.BLACK)
                val p = Paint().apply { color = Color.WHITE; style = Paint.Style.FILL }
                for (line in region.lines) {
                    val q = line.quad
                    if (q.size < 4) continue
                    val path = android.graphics.Path().apply {
                        moveTo(q[0].x - x0, q[0].y - y0)
                        for (i in 1..3) lineTo(q[i].x - x0, q[i].y - y0)
                        close()
                    }
                    drawPath(path, p)
                }
            }
            IntArray(bw * bh).also { qmBmp.getPixels(it, 0, bw, 0, 0, bw, bh) }
        } finally {
            qmBmp.recycle()
        }
        var n = 0; var sl = 0.0; var sl2 = 0.0; var sr = 0L; var sg = 0L; var sb = 0L
        for (y in 0 until bh) {
            for (x in 0 until bw) {
                if ((qm[y * bw + x] and 0xFF) <= 127) continue
                val gi = (y0 + y) * w + (x0 + x)
                if ((tightPx[gi] and 0xFF) > 127) continue // 文字像素
                val p = px[gi]
                val r = (p shr 16) and 0xFF; val g = (p shr 8) and 0xFF; val b = p and 0xFF
                val lum = 0.299 * r + 0.587 * g + 0.114 * b
                sl += lum; sl2 += lum * lum; sr += r; sg += g; sb += b; n++
            }
        }
        if (n < 16) return BgStat(255f, 0f, Color.WHITE)
        val mean = sl / n
        val std = kotlin.math.sqrt((sl2 / n - mean * mean).coerceAtLeast(0.0))
        return BgStat(mean.toFloat(), std.toFloat(), Color.rgb((sr / n).toInt(), (sg / n).toInt(), (sb / n).toInt()))
    }

    /** 白泡去字＝把區域 bbox(外擴 pad)內的去字遮罩像素直接平塗成背景色。均勻白泡保證無殘留。 */
    private fun flatFill(result: Bitmap, maskPx: IntArray, region: TextRegion, color: Int, pad: Int, w: Int, h: Int) {
        val x0 = (region.x0.toInt() - pad).coerceIn(0, w - 1)
        val y0 = (region.y0.toInt() - pad).coerceIn(0, h - 1)
        val x1 = (region.x1.toInt() + pad).coerceIn(x0 + 1, w)
        val y1 = (region.y1.toInt() + pad).coerceIn(y0 + 1, h)
        val bw = x1 - x0; val bh = y1 - y0
        val sub = IntArray(bw * bh)
        result.getPixels(sub, 0, bw, x0, y0, bw, bh)
        for (y in 0 until bh) {
            val mrow = (y0 + y) * w + x0
            val row = y * bw
            for (x in 0 until bw) if ((maskPx[mrow + x] and 0xFF) > 127) sub[row + x] = color
        }
        result.setPixels(sub, 0, bw, x0, y0, bw, bh)
    }

    /**
     * 整頁跑一次 NCNN AOT-GAN：整張縮到方形 [cfg.tileSize] → 推論 → 放回原尺寸。只讀 page/maskBmp ⇒ 併發安全。
     * NCNN net 固定方形輸入、同尺寸復用安全（跨尺寸 reuse 會崩，故一律整頁 tileSize）。
     */
    private fun runWholeAot(page: Bitmap, maskBmp: Bitmap, w: Int, h: Int): Bitmap {
        val t = cfg.tileSize
        val imgScaled = Bitmap.createScaledBitmap(page, t, t, true)
        var maskScaled: Bitmap? = null
        return try {
            maskScaled = Bitmap.createScaledBitmap(maskBmp, t, t, false)
            val imgChw = aotImageChw(imgScaled, maskScaled, t)
            val maskArr = maskArr(maskScaled, t)
            val out = FloatArray(3 * t * t)
            val rc = NcnnBackend.inpaintAot(ncnnHandle, imgChw, maskArr, t, out)
            check(rc == 0) { "NCNN AOT 推論失敗 rc=$rc" }
            val resScaled = aotArrToBitmap(out, t)
            var transferred = false
            try {
                Bitmap.createScaledBitmap(resScaled, w, h, true).also { transferred = it === resScaled }
            } finally {
                if (!transferred) resScaled.recycle()
            }
        } finally {
            if (imgScaled !== page) imgScaled.recycle()
            maskScaled?.takeIf { it !== maskBmp }?.recycle()
        }
    }

    /** AOT 影像的裸 NCHW 陣列 [3*n*n]：RGB→[-1,1]，遮罩處歸零（m-i-t `img*(1-mask)`）。 */
    private fun aotImageChw(imgBmp: Bitmap, maskBmp: Bitmap, n: Int): FloatArray {
        val area = n * n
        val px = IntArray(area); imgBmp.getPixels(px, 0, n, 0, 0, n, n)
        val mp = IntArray(area); maskBmp.getPixels(mp, 0, n, 0, 0, n, n)
        val chw = FloatArray(3 * area)
        for (i in 0 until area) {
            if ((mp[i] and 0xFF) > 127) continue // 洞＝0
            val p = px[i]
            chw[i] = ((p shr 16) and 0xFF) / 127.5f - 1f
            chw[area + i] = ((p shr 8) and 0xFF) / 127.5f - 1f
            chw[2 * area + i] = (p and 0xFF) / 127.5f - 1f
        }
        return chw
    }

    /** 遮罩的裸陣列 [n*n]（1=擦）。 */
    private fun maskArr(bmp: Bitmap, n: Int): FloatArray {
        val px = IntArray(n * n); bmp.getPixels(px, 0, n, 0, 0, n, n)
        val m = FloatArray(n * n)
        for (i in px.indices) m[i] = if ((px[i] and 0xFF) > 127) 1f else 0f
        return m
    }

    /** AOT 輸出陣列 [3*n*n]∈[-1,1] → Bitmap（(x+1)*127.5）。 */
    private fun aotArrToBitmap(arr: FloatArray, n: Int): Bitmap {
        val area = n * n
        val px = IntArray(area)
        for (i in 0 until area) {
            val r = ((arr[i] + 1f) * 127.5f).toInt().coerceIn(0, 255)
            val g = ((arr[area + i] + 1f) * 127.5f).toInt().coerceIn(0, 255)
            val b = ((arr[2 * area + i] + 1f) * 127.5f).toInt().coerceIn(0, 255)
            px[i] = Color.rgb(r, g, b)
        }
        return Bitmap.createBitmap(px, n, n, Bitmap.Config.ARGB_8888)
    }

    /** 把 AOT 輸出貼回 result，只換遮罩內像素（序列呼叫、寫入安全）。 */
    private fun compositePixels(result: Bitmap, maskPx: IntArray, reconstructed: Bitmap) {
        val w = result.width
        val chunkSize = w * minOf(BITMAP_CHUNK_ROWS, result.height)
        val cur = IntArray(chunkSize)
        val replacement = IntArray(chunkSize)
        for (y in 0 until result.height step BITMAP_CHUNK_ROWS) {
            val rows = minOf(BITMAP_CHUNK_ROWS, result.height - y)
            result.getPixels(cur, 0, w, 0, y, w, rows)
            reconstructed.getPixels(replacement, 0, w, 0, y, w, rows)
            val offset = y * w
            for (i in 0 until w * rows) if ((maskPx[offset + i] and 0xFF) > 127) cur[i] = replacement[i]
            result.setPixels(cur, 0, w, 0, y, w, rows)
        }
    }

    override fun close() {
        if (ncnnHandle != 0L) { NcnnBackend.releaseNet(ncnnHandle); ncnnHandle = 0L }
    }

    companion object {
        private const val AOT_NCNN_THREADS = 1
        private const val BITMAP_CHUNK_ROWS = 64
        private const val TAG = "Inpainter"
    }
}
