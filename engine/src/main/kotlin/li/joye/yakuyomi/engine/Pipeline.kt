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

    /** Rendered safe groups; unread groups remain original and MUST NOT acquire a done marker. */
    data class Partial(val page: Bitmap, val stats: PageStats, val analysis: PageAnalysis) : PageResult

    /**
     * No text or all regions intentionally kept; there is no rendered output to replace the input.
     * Storage callers may restore a preserved source and commit this new final analysis when
     * explicitly reanalyzing a previous translated display.
     * When present, analysis owns its raw mask and explicit final progress; the caller must release it.
     */
    data class Skipped(val reason: String, val stats: PageStats, val analysis: PageAnalysis? = null) : PageResult

    /** 出錯（網路/429 重試後仍失敗/例外）：保留原圖、**不標記**、之後可重試。 */
    data class Failed @JvmOverloads constructor(
        val reason: String,
        val failure: ProcessingFailure? = null,
    ) : PageResult
}

/**
 * 重繪素材（給「最低成本切換去字方法」用）：seg 文字遮罩 + regions（含 quad/角度/onArt/源文/譯文）。
 * 原圖由呼叫端持有（translatePage 的輸入）、去字方法由呼叫端決定，故不在此。
 * 序列化/落地（含 mask 轉文字塞 json）由呼叫端（reader）負責。
 */
data class PageAnalysis(val mask: Bitmap, val regions: List<TextRegion>, val progress: PageProgress? = null)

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
 * 模型由呼叫端建好傳入；本類不碰檔案、不管跨頁批次。
 * Partial progress is immutable and caller-persisted. Resume reuses detection geometry and only
 * recognizes unread lines; final targets are rendered again from the caller's preserved original.
 * **生命週期**：[close] 會收掉傳入的 detector/ocr/inpainter 的原生 session ——
 * 走 [Yakuyomi.create] 時這三顆由工廠建、歸本 pipeline 所有，`use { }` 即可。
 * Factory-created LLM resources are owned too; close drains already started page requests before
 * releasing their pool and executor. Public component construction always borrows its translator.
 * 進階：若你注入「想重用、共享」的元件，請自己管生命週期、別呼叫本 [close]（否則會把共享元件一起關掉）。
 */
class Pipeline(
    private val detector: Detector,
    private val ocr: OcrRecognizer,
    private val translator: Translator?, // null＝不翻譯（純偵測/OCR 除錯用）
    private val inpainter: Inpainter,
    private val cfg: EngineConfig = EngineConfig(),
    private val typeface: Typeface? = null,
) : TranslationEngine {

    private var ownedLlmTranslator: LlmTranslator? = null
    private var translatorOwnershipTaken = false

    /** Only Yakuyomi.create may adopt its freshly created translator, before publishing this object. */
    internal fun takeOwnershipOfTranslator(created: LlmTranslator?) {
        check(!translatorOwnershipTaken) { "Factory translator ownership was already established" }
        check(translator === created) { "Only this Pipeline's factory translator can be adopted" }
        ownedLlmTranslator = created
        translatorOwnershipTaken = true
    }

    override val translationContext: TranslationContext? = TranslationContext.forPipeline(
        translator?.translationContext,
        ocr.intentionalFilterContext,
        cfg.translator.filterText,
    )

    override suspend fun translatePage(page: Bitmap): PageResult = processPage(page, null)

    override suspend fun resumePage(original: Bitmap, analysis: PageAnalysis): PageResult = processPage(original, analysis)

    private suspend fun processPage(page: Bitmap, previous: PageAnalysis?): PageResult {
        val tWall = System.currentTimeMillis()
        var stage = "detect"
        var mask: Bitmap? = null
        var cleaned: Bitmap? = null
        var rendered: Bitmap? = null
        var sourceRgb: AnalysisRgb? = null
        var transferRequested = false
        var transferred = false
        return try {
            val result = coroutineScope {
                val context = currentCoroutineContext()
                context.ensureActive()
                // Reject an invalid journal before transparency can allocate a full-page RGB copy.
                val savedProgress = previous?.let { saved ->
                    stage = "resume"
                    requireNotNull(saved.progress) { "Saved analysis has no resumable OCR progress" }.also { progress ->
                        progress.validateFor(page.width, page.height)
                        require(progress.hasPending) { "Saved OCR progress contains no pending regions" }
                        require(!saved.mask.isRecycled && saved.mask.width == page.width && saved.mask.height == page.height) {
                            "Saved OCR mask does not match original"
                        }
                    }
                }
                val input = AnalysisRgb.acquire(page) { context.ensureActive() }.also { sourceRgb = it }
                var detectMs = 0L
                var initialOcrMs = 0L
                val regions: List<TextRegion>
                val previousStates: List<RegionState>?
                val intentionallyKept = mutableSetOf<TextLine>()
                if (previous == null) {
                    val tDet = System.currentTimeMillis()
                    val detection = detector.detectAnalysis(input)
                    mask = detection.textMask
                    detectMs = System.currentTimeMillis() - tDet
                    currentCoroutineContext().ensureActive()
                    if (detection.lines.isEmpty()) {
                        val progress = PageProgress(page.width, page.height, emptyList(), noTextDetected = true)
                            .also { it.validateFor(page.width, page.height) }
                        val analysis = PageAnalysis(requireNotNull(mask), emptyList(), progress)
                        currentCoroutineContext().ensureActive()
                        transferRequested = true
                        return@coroutineScope PageResult.Skipped(
                            "No text detected",
                            PageStats(0, 0, 0, detectMs, 0, 0, 0, 0),
                            analysis,
                        )
                    }
                    stage = "ocr"
                    val tOcr = System.currentTimeMillis()
                    intentionallyKept += recognizeAnalysis(input, detection.lines)
                    currentCoroutineContext().ensureActive()
                    val groupingContext = currentCoroutineContext()
                    regions = refineVerticalBalloonGroups(
                        Grouping.group(detection.lines), page.width, page.height,
                        // Enclosure uses the same original-source white view as detection and OCR.
                        // Raw hidden RGB would otherwise split columns inside a transparent balloon.
                        readArgbRow = { x, y, row ->
                            input.bitmap.getPixels(row, 0, row.size, x, y, row.size, 1)
                        },
                        checkActive = { groupingContext.ensureActive() },
                    )
                    previousStates = null
                    // Include the initial grouping cost in recognition, as before.
                    initialOcrMs = System.currentTimeMillis() - tOcr
                } else {
                    val progress = requireNotNull(savedProgress)
                    // Borrowed mask and mutable analysis stay caller-owned even on failure/cancellation.
                    mask = requireNotNull(previous.mask.copy(Bitmap.Config.ARGB_8888, false)) { "Could not copy saved OCR mask" }
                    regions = progress.toTextRegions()
                    previousStates = progress.regions.map { it.state }
                    progress.regions.zip(regions).forEach { (saved, region) ->
                        saved.lines.zip(region.lines).forEach { (line, live) ->
                            if (line.intentionallyKept) intentionallyKept += live
                        }
                    }
                }
                val lines = regions.flatMap { it.lines }
                stage = "ocr"
                val tOcr = System.currentTimeMillis()
                val retryRegions = if (previousStates == null) regions else regions.filterIndexed { index, _ ->
                    previousStates[index] == RegionState.OCR_PENDING
                }
                if (previousStates != null) {
                    val unread = retryRegions.flatMap { it.lines }.filter { it.text.isBlank() && it !in intentionallyKept }
                    intentionallyKept += recognizeAnalysis(input, unread)
                }
                currentCoroutineContext().ensureActive()
                val selection = selectOcrRegions(retryRegions, intentionallyKept)
                val textRegions = selection.ready
                val ocrMs = initialOcrMs + System.currentTimeMillis() - tOcr
                stage = "translate"
                val tTr = System.currentTimeMillis()
                var usage: Usage? = null
                val sources = textRegions.map { it.sourceText }
                val translations = if (sources.isEmpty()) emptyList() else when (translator) {
                    is LlmTranslator -> translator.translateDetailed(sources).let { result ->
                        if (result.error != null) {
                            Log.e(TAG, "$stage failed: ${result.error}")
                            return@coroutineScope PageResult.Failed(
                                "$stage: ${result.error}",
                                result.failure ?: ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.UNKNOWN),
                            )
                        }
                        usage = result.usage
                        result.translations
                    }
                    null -> sources
                    else -> translator.translate(sources)
                }
                withInvalidTranslationResponse {
                    check(translations.size == sources.size && translations.all { it.hasTranslationContent() }) {
                        "Incomplete translation: expected ${sources.size} usable results, received ${translations.size}"
                    }
                }
                textRegions.forEachIndexed { i, region -> region.translatedText = translations[i] }
                currentCoroutineContext().ensureActive()
                val translateMs = System.currentTimeMillis() - tTr
                val kept = if (translator != null) TextFilter.apply(textRegions, cfg.translator.filterText) else textRegions
                val states = resolvedRegionStates(regions, previousStates, selection, kept.toSet())
                regions.forEachIndexed { index, region ->
                    region.preserveOriginal = states[index] != RegionState.TRANSLATED
                }
                val translatedCount = states.count { it == RegionState.TRANSLATED }
                val hasPending = states.any { it == RegionState.OCR_PENDING }
                val progress = PageProgress.capture(page.width, page.height, regions, states, intentionallyKept)
                val analysis = PageAnalysis(requireNotNull(mask), regions, progress)
                // A resumed journal needs final progress even when every newly resolved group was
                // intentionally kept. Returning Skipped would leave its old pending state open.
                if (translatedCount == 0 && !hasPending && previous == null) {
                    currentCoroutineContext().ensureActive()
                    transferRequested = true
                    return@coroutineScope PageResult.Skipped(
                        "All regions intentionally kept",
                        PageStats(lines.size, regions.size, 0, detectMs, ocrMs, translateMs, 0, 0,
                            promptTokens = usage?.promptTokens ?: 0, completionTokens = usage?.completionTokens ?: 0),
                        analysis,
                    )
                }

                var inpaintMs = 0L
                var renderMs = 0L
                if (translatedCount == 0) {
                    rendered = requireNotNull(page.copy(Bitmap.Config.ARGB_8888, true)) { "Could not copy partial OCR page" }
                } else {
                    stage = "inpaint"
                    val tIp = System.currentTimeMillis()
                    // Always render against the original; prior successful targets never re-enter the API.
                    cleaned = inpainter.inpaintAnalysis(page, input, regions, requireNotNull(mask))
                    inpaintMs = System.currentTimeMillis() - tIp
                    currentCoroutineContext().ensureActive()
                    stage = "render"
                    val tRn = System.currentTimeMillis()
                    rendered = Renderer.render(requireNotNull(cleaned), regions, cfg.render, typeface)
                    renderMs = System.currentTimeMillis() - tRn
                }
                currentCoroutineContext().ensureActive()
                val stats = PageStats(lines.size, regions.size, translatedCount, detectMs, ocrMs, translateMs, inpaintMs, renderMs,
                    System.currentTimeMillis() - tWall, usage?.promptTokens ?: 0, usage?.completionTokens ?: 0)
                currentCoroutineContext().ensureActive()
                val output = requireNotNull(rendered)
                transferRequested = true
                if (hasPending) PageResult.Partial(output, stats, analysis) else PageResult.Translated(output, stats, analysis)
            }
            // A custom component may launch structured children. Transfer only after they finish.
            transferred = transferRequested
            result
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Throwable) {
            val cause = translationFailureCause(error)
            Log.e(TAG, "$stage failed", cause)
            PageResult.Failed("$stage: ${cause.message}", pipelineFailure(stage, error))
        } finally {
            cleaned?.takeIf { it !== page }?.recycle()
            if (!transferred) {
                mask?.recycle()
                rendered?.recycle()
            }
            // All structured detector/OCR/inpaint children have returned before releasing this view.
            sourceRgb?.close()
        }
    }

    private suspend fun recognizeAnalysis(input: AnalysisRgb, lines: List<TextLine>): Set<TextLine> =
        if (ocr is Ocr) ocr.recognizeAnalysis(input, lines) else ocr.recognize(input.bitmap, lines)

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

    /** Release model sessions and an explicitly factory-owned LLM; borrowed translators remain open. */
    override fun close() {
        runCatching { detector.close() }
        runCatching { ocr.close() }
        runCatching { inpainter.close() }
        runCatching { ownedLlmTranslator?.close() }
    }

    companion object {
        private const val TAG = "Pipeline"
    }
}
