package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Typeface
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/**
 * 單頁翻譯結果（§11：成功才覆蓋+marker、略過不覆蓋、失敗不覆蓋待重試）。
 * 引擎只回結果，不碰檔案——覆蓋/marker/resume 由呼叫端（下載 worker）依此處理（§3、§12.6）。
 */
sealed interface PageResult {
    /** 成功：可覆蓋原檔 + 寫「已翻譯」marker。 */
    data class Translated(val page: Bitmap, val stats: PageStats, val analysis: PageAnalysis? = null) : PageResult

    /** 沒東西可翻（偵測不到字 / OCR 全空 / 譯文全被過濾）：保留原圖、標記略過、**不覆蓋**。 */
    data class Skipped(val reason: String, val stats: PageStats) : PageResult

    /** 出錯（網路/429 重試後仍失敗/例外）：保留原圖、**不標記**、之後可重試。 */
    data class Failed(val reason: String) : PageResult
}

/**
 * 重繪素材（給「最低成本切換去字方法」用）：seg 文字遮罩 + regions（含 quad/角度/onArt/源文/譯文）。
 * 原圖由呼叫端持有（translatePage 的輸入）、去字方法由呼叫端決定，故不在此。
 * 序列化/落地（含 mask 轉文字塞 json）由呼叫端（reader）負責。
 */
data class PageAnalysis(val mask: Bitmap, val regions: List<TextRegion>)

/** 逐階段計時與計數（除錯/效能用）。 */
data class PageStats(
    val lines: Int,
    val regions: Int,
    val kept: Int,
    val detectMs: Long,
    val ocrMs: Long,
    val translateMs: Long,
    val inpaintMs: Long,
    val renderMs: Long,
    val wallMs: Long = 0,   // Elapsed time, including orchestration between stages.
    val promptTokens: Int = 0,      // 本頁 LLM 請求的 prompt token（無 LLM/代理不回＝0）。供統計：用量只記、不計價。
    val completionTokens: Int = 0,  // 本頁 LLM 請求的 completion token。
) {
    /** 各階段純計算時間之和（不含重疊修正）；實際耗時看 [wallMs]。 */
    val totalMs: Long get() = detectMs + ocrMs + translateMs + inpaintMs + renderMs
}

/**
 * 引擎主 pipeline：單頁 偵測→OCR→分群→翻譯→過濾→去字→排版。
 * 順序對齊 manga_translator.py 主流程（§5 順序＝第一層）；orchestration＝第二層。
 *
 * A page is committed only after complete translation validation and successful inpainting/rendering.
 * Filtered regions retain their source pixels; only translated regions are erased and rendered.
 * Cancellation propagates to callers. Native inference stops at the next stage boundary.
 *
 * 模型由呼叫端建好傳入；本類不碰檔案、不管跨頁批次與 resume。
 * **生命週期**：[close] 會收掉傳入的 detector/ocr/inpainter 的原生 session ——
 * 走 [Yakuyomi.create] 時這三顆由工廠建、歸本 pipeline 所有，`use { }` 即可。
 * 進階：若你注入「想重用、共享」的元件，請自己管生命週期、別呼叫本 [close]（否則會把共享元件一起關掉）。
 */
class Pipeline(
    private val detector: Detector,
    private val ocr: Ocr,
    private val translator: Translator?, // null＝不翻譯（純偵測/OCR 除錯用）
    private val inpainter: Inpainter,
    private val cfg: EngineConfig = EngineConfig(),
    private val typeface: Typeface? = null,
) : TranslationEngine {

    override suspend fun translatePage(page: Bitmap): PageResult = coroutineScope {
        val tWall = System.currentTimeMillis()
        var stage = "detect"
        var mask: Bitmap? = null
        var cleaned: Bitmap? = null
        var rendered: Bitmap? = null
        var transferred = false
        try {
            currentCoroutineContext().ensureActive()
            val tDet = System.currentTimeMillis()
            val detection = detector.detect(page)
            mask = detection.textMask
            val lines = detection.lines
            val detectMs = System.currentTimeMillis() - tDet
            currentCoroutineContext().ensureActive()
            if (lines.isEmpty()) {
                return@coroutineScope PageResult.Skipped("No text detected", PageStats(0, 0, 0, detectMs, 0, 0, 0, 0))
            }

            stage = "ocr"
            val tOcr = System.currentTimeMillis()
            ocr.recognize(page, lines)
            currentCoroutineContext().ensureActive()
            val regions = Grouping.group(lines)
            // A nonempty concatenation can still contain an unread line. Protect that entire
            // group, including its recognized text, rather than erase text absent from the request.
            // If none are complete despite recognized text, the selector throws at stage "ocr"
            // so chapter resume retries this page instead of marking it OCR-empty/done.
            val textRegions = completeOcrRegions(regions)
            val ocrMs = System.currentTimeMillis() - tOcr
            if (textRegions.isEmpty()) {
                return@coroutineScope PageResult.Skipped("OCR empty", PageStats(lines.size, regions.size, 0, detectMs, ocrMs, 0, 0, 0))
            }

            stage = "translate"
            val tTr = System.currentTimeMillis()
            var usage: Usage? = null
            val sources = textRegions.map { it.sourceText }
            val translations = when (translator) {
                is LlmTranslator -> translator.translateDetailed(sources).let { result ->
                    check(result.error == null) { result.error.orEmpty() }
                    usage = result.usage
                    result.translations
                }
                null -> sources
                else -> translator.translate(sources)
            }
            check(translations.size == sources.size && translations.none { it.isBlank() }) {
                "Incomplete translation: expected ${sources.size} nonempty results, received ${translations.size}"
            }
            textRegions.forEachIndexed { i, region -> region.translatedText = translations[i] }
            currentCoroutineContext().ensureActive()
            val translateMs = System.currentTimeMillis() - tTr
            val kept = if (translator != null) TextFilter.apply(textRegions, cfg.translator.filterText) else textRegions
            if (kept.isEmpty()) {
                return@coroutineScope PageResult.Skipped(
                    "All regions intentionally kept",
                    PageStats(lines.size, regions.size, 0, detectMs, ocrMs, translateMs, 0, 0,
                        promptTokens = usage?.promptTokens ?: 0, completionTokens = usage?.completionTokens ?: 0),
                )
            }

            val translatedRegions = kept.toSet()
            regions.forEach { it.preserveOriginal = it !in translatedRegions }

            stage = "inpaint"
            val tIp = System.currentTimeMillis()
            // Wait for translation validation: excluded text must never enter the removal mask.
            cleaned = inpainter.inpaint(page, regions, detection.textMask)
            val inpaintMs = System.currentTimeMillis() - tIp
            currentCoroutineContext().ensureActive()
            stage = "render"
            val tRn = System.currentTimeMillis()
            rendered = Renderer.render(cleaned, regions, cfg.render, typeface)
            val renderMs = System.currentTimeMillis() - tRn
            currentCoroutineContext().ensureActive()
            transferred = true
            PageResult.Translated(
                rendered,
                PageStats(lines.size, regions.size, kept.size, detectMs, ocrMs, translateMs, inpaintMs, renderMs,
                    System.currentTimeMillis() - tWall, usage?.promptTokens ?: 0, usage?.completionTokens ?: 0),
                // Re-render needs both translated and protected regions to preserve the same pixels.
                PageAnalysis(detection.textMask, regions),
            )
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            Log.e(TAG, "$stage failed", error)
            PageResult.Failed("$stage: ${error.message}")
        } finally {
            cleaned?.takeIf { it !== page }?.recycle()
            if (!transferred) {
                mask?.recycle()
                rendered?.recycle()
            }
        }
    }

    /**
     * 單緒暖機：對 detector / OCR / 去字三個原生 session 各空跑一次推論，完成首次 lazy 初始化。
     * 建構後、放行跨頁併發前呼叫一次（見介面說明）。三者依序（單緒），best-effort（各自 catch）。
     */
    override fun warmUp() {
        EngineTrace.log("warmup.detector.enter")
        detector.warmUp()
        EngineTrace.log("warmup.ocr.enter")
        ocr.warmUp()
        EngineTrace.log("warmup.inpainter.enter")
        inpainter.warmUp()
        EngineTrace.log("warmup.done")
    }

    /** 釋放 detector/ocr/inpainter 的原生 ONNX session（見類別說明的生命週期注意事項）。 */
    override fun close() {
        runCatching { detector.close() }
        runCatching { ocr.close() }
        runCatching { inpainter.close() }
    }

    companion object {
        private const val TAG = "Pipeline"
    }
}
