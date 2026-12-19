package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Typeface

/**
 * 引擎入口工廠：把「建三顆模型元件 + 組 [Pipeline]」收成一行，回傳可 `use { }` 的 [TranslationEngine]。
 *
 * 取代各消費端各自手動拼裝 + 各自記得 `close()` 的重複碼：
 * ```
 * val models = ModelSet.resolve(localModelFiles) ?: return   // 模型沒備齊 → 略過
 * Yakuyomi.create(models, alphabet, apiKey).use { engine ->
 *     for (bmp in pages) when (val r = engine.translatePage(bmp)) {
 *         is PageResult.Translated -> {
 *             try { writeBack(r.page) } finally { r.page.recycle(); r.analysis?.mask?.recycle() }
 *         }
 *         is PageResult.Partial    -> {
 *             try { /* preserve original and pending progress; never mark done */ }
 *             finally { r.page.recycle(); r.analysis.mask.recycle() }
 *         }
 *         is PageResult.Skipped    -> { r.analysis?.mask?.recycle() /* keep source */ }
 *         is PageResult.Failed     -> { /* 保留原圖、可重試 */ }
 *     }
 * }
 * ```
 * **進階**（逐元件除錯，如 debug overlay）：可直接 new [Detector]/[Ocr]/[Inpainter]/[LlmTranslator] 再自組 [Pipeline]，
 * 但生命週期得自己管（這條工廠路徑才會幫你 close）。
 *
 * **夜讀**（頁面本身變暗的分區重繪）不經 [TranslationEngine]：入口是 :nightread-android 的 `NightReadRenderer`（`charSegmenter` 由 [ModelSet]
 * 的兩顆選配分割模型建人物分割器、`render` 一條龍），偵測器可與翻譯共用同一顆 [Detector]。
 */
object Yakuyomi {
    /**
     * 建一個翻譯引擎。
     *
     * @param models   三顆模型的本機路徑（見 [ModelSet]；用 [ModelSet.resolve] 從檔名比對）。
     * @param alphabet OCR 字元表（48px CTC 解碼用；通常由引擎 assets 載入後傳入）。
     * @param apiKey   翻譯 LLM 的 API key；null＝不翻譯；空字串允許無認證的自訂伺服器。
     * @param config   引擎設定（全可調，預設見各 `*Config`）。
     * @param typeface 算繪字型；null＝系統預設 CJK。
     * @return 可 `use { }` 的 [TranslationEngine]；close releases model sessions and drains its owned LLM client.
     */
    fun create(
        models: ModelSet,
        alphabet: List<String>,
        apiKey: String?,
        config: EngineConfig = EngineConfig(),
        typeface: Typeface? = null,
    ): TranslationEngine = build(models, alphabet, apiKey, null, config, typeface, null)

    fun createWithFallbackApiKey(
        models: ModelSet,
        alphabet: List<String>,
        apiKey: String?,
        fallbackApiKey: String?,
        config: EngineConfig = EngineConfig(),
        typeface: Typeface? = null,
    ): TranslationEngine = build(models, alphabet, apiKey, fallbackApiKey, config, typeface, null)

    /**
     * Explicit diagnostics for this factory's owning [Ocr], using the supplied bounded collector.
     * Returns the same owning [Pipeline] as [create]; ordinary construction records no OCR trace.
     * The collector type carries the existing class-only internal API opt-in.
     */
    @OptIn(InternalEngineApi::class)
    fun createWithOcrSelectionDiagnostics(
        models: ModelSet,
        alphabet: List<String>,
        apiKey: String?,
        diagnostics: OcrSelectionDiagnostics,
        config: EngineConfig = EngineConfig(),
        typeface: Typeface? = null,
    ): TranslationEngine = build(models, alphabet, apiKey, null, config, typeface, diagnostics)

    @OptIn(InternalEngineApi::class)
    private fun build(
        models: ModelSet,
        alphabet: List<String>,
        apiKey: String?,
        fallbackApiKey: String?,
        config: EngineConfig,
        typeface: Typeface?,
        diagnostics: OcrSelectionDiagnostics?,
    ): TranslationEngine {
        // 三顆模型（偵測／OCR／去字）全 NCNN（產品 arm64、NCNN 必在；ORT 已整個從引擎拔除、LaMa 退役）。
        check(NcnnBackend.available) { "NCNN 原生庫未載入（arm64 應可用）" }
        EngineTrace.log("create.detector")
        return ConstructionResources().use { resources ->
            val layoutDetector = models.layoutNcnn?.let { layoutPath ->
                EngineTrace.log("create.layout")
                resources.own(AidokuLayoutDetector(layoutPath))
            }
            val detectorFlavor = if (layoutDetector != null) {
                NcnnFlavor(numThreads = 1, serialize = false)
            } else {
                NcnnFlavor.DEFAULT
            }
            val detector = resources.own(Detector(models.detectorNcnn ?: error("需 NCNN 偵測模型（.param）"), config.detector, detectorFlavor))
            EngineTrace.log("create.ocr")
            val ocr = resources.own(
                if (diagnostics == null) {
                    Ocr(models.ocr, alphabet, config.ocr, null, models.ngramBin)
                } else {
                    Ocr(models.ocr, alphabet, config.ocr, diagnostics, models.ngramBin)
                },
            )
            EngineTrace.log("create.inpainter")
            val inpainter = resources.own(Inpainter(models.aotInpainterNcnn, config.inpainter, models.maskUnetNcnn))
            // null explicitly disables translation; an empty key supports unauthenticated local servers.
            val translator = apiKey?.let {
                resources.own(LlmTranslator(it, config.translator).apply { setFallbackApiKey(fallbackApiKey) })
            }
            EngineTrace.log("create.done")
            Pipeline(detector, ocr, translator, inpainter, config, typeface).also { pipeline ->
                pipeline.takeOwnershipOfTranslator(translator)
                pipeline.takeOwnershipOfLayoutDetector(layoutDetector)
                resources.transfer()
            }
        }
    }

    /** 這顆 CPU 有 fp16 storage/arithmetic（arm82 asimdhp）——決定 OCR 能不能用混合精度 param（見 [Ocr]、[OcrConfig.ncnnMixed]）。 */
    fun ncnnCpuSupportsFp16(): Boolean = NcnnBackend.cpuSupportsFp16

    /**
     * 診斷（sandbox 用）：對一頁跑一次偵測 → 同一批行框，逐個 [candidates]（OCR 模型路徑 + 設定）各建一個 [Ocr]
     * 做 OCR，回逐行讀取對照 + 各自的載入／recognize 耗時。用來真機 A/B NCNN 各精度組合（mixed／全 fp16／fp32，
     * 靠 [OcrCandidate.config] 的 ncnnMixed／ncnnFp16Storage／ncnnFp16Arith 切）。
     * 每個候選：暖跑（warmUp + 一輪不計時的 recognize，吃掉首次 forward 配置／JIT／冷啟）→ 正式計時一輪 → close。
     * 候選逐個開關（同時只有一顆 OCR 模型在記憶體）。
     */
    suspend fun ocrAbTest(
        detectorPath: String,
        alphabet: List<String>,
        page: Bitmap,
        candidates: List<OcrCandidate>,
        detectorConfig: DetectorConfig = DetectorConfig(),
    ): OcrAbResult {
        check(NcnnBackend.available) { "NCNN 原生庫未載入" }
        val detector = Detector(detectorPath, detectorConfig)
        try {
            val tDet = System.nanoTime()
            val det = detector.detect(page)
            val detectMs = (System.nanoTime() - tDet) / 1e6
            try {
                val clone = { det.lines.map { TextLine(it.quad, it.score) } } // recognize 就地寫 text → 每次跑用新副本
                val perCandidate = mutableListOf<List<String>>()
                val loadMs = mutableListOf<Double>()
                val recognizeMs = mutableListOf<Double>()
                val backends = mutableListOf<String>()
                for (c in candidates) {
                    val tLoad = System.nanoTime()
                    val ocr = Ocr(c.modelPath, alphabet, c.config)
                    loadMs += (System.nanoTime() - tLoad) / 1e6
                    backends += ocr.backend
                    try {
                        ocr.warmUp()
                        ocr.recognize(page, clone())
                        val lines = clone()
                        val t0 = System.nanoTime()
                        ocr.recognize(page, lines)
                        recognizeMs += (System.nanoTime() - t0) / 1e6
                        perCandidate += lines.map { it.text }
                    } finally {
                        runCatching { ocr.close() }
                    }
                }
                val rows = det.lines.indices.map { i -> perCandidate.map { it[i] } }
                return OcrAbResult(candidates.map { it.label }, backends, rows, loadMs, recognizeMs, detectMs, det.lines.map { it.quad })
            } finally {
                det.textMask.recycle()
            }
        } finally {
            runCatching { detector.close() }
        }
    }
}

/**
 * [Yakuyomi.ocrAbTest] 的一個候選：標籤 + OCR 模型路徑（NCNN `.param`；給原版或 `_mixed` 版皆可，實際載哪份由 [Ocr] 的
 * pickParam 依 config 決定）+ 設定（如 [OcrConfig.ncnnMixed]／[OcrConfig.ncnnFp16Storage]／[OcrConfig.ncnnFp16Arith]）。
 */
class OcrCandidate(val label: String, val modelPath: String, val config: OcrConfig = OcrConfig())

/**
 * [Yakuyomi.ocrAbTest] 結果：[labels]／[backends] 對應各候選；[rows] 逐行、每行是各候選讀出的文字（空＝低於信心門檻被丟）；
 * [loadMs]／[recognizeMs] 各候選的模型載入與正式一輪 recognize 耗時；[detectMs] 偵測耗時（只跑一次）；
 * [quads] 每行的偵測四邊形（與 [rows] 同序，給成果圖裁圖／畫框）。
 */
class OcrAbResult(
    val labels: List<String>,
    val backends: List<String>,
    val rows: List<List<String>>,
    val loadMs: List<Double>,
    val recognizeMs: List<Double>,
    val detectMs: Double,
    val quads: List<List<Pt>>,
)
