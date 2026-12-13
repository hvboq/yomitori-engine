package li.joye.yakuyomi.engine

import android.graphics.Bitmap

/**
 * 引擎對外主介面（CLAUDE.md §6「引擎解耦」、§13）。**建議用 [Yakuyomi.create] 取得實例**；唯一實作＝[Pipeline]。
 *
 * 回傳 [PageResult] 而非裸 Bitmap：要能表達 §11 的「略過（不覆蓋）／失敗（不覆蓋、可重試）／成功（可覆蓋+marker）」，
 * 裸 Bitmap 無法區分這三態。覆蓋原檔／寫 marker／page-level resume／跨頁批次併發＝呼叫端職責（§3）。
 *
 * **生命週期**：持有原生 ONNX session，用完要 [close] 釋放 native 記憶體。建議搭 `use { }`：
 * ```
 * Yakuyomi.create(models, alphabet, apiKey).use { engine ->
 *     when (val r = engine.translatePage(bitmap)) {
 *         is PageResult.Translated -> {
 *             try { writeBack(r.page) } finally { r.page.recycle(); r.analysis?.mask?.recycle() }
 *         }
 *         is PageResult.Partial    -> {
 *             try { /* preserve original + progress; never mark done */ }
 *             finally { r.page.recycle(); r.analysis.mask.recycle() }
 *         }
 *         is PageResult.Skipped    -> { r.analysis?.mask?.recycle() /* keep source */ }
 *         is PageResult.Failed     -> { /* 保留原圖、可重試 */ }
 *     }
 * }
 * ```
 * **執行緒**：[translatePage] 是 suspend、一次處理一頁，請在背景 dispatcher 呼叫；單一實例**非並發安全**（勿同實例同時翻多頁）。
 */
interface TranslationEngine : AutoCloseable {
    /** Actual immutable translation/selection semantics; unknown implementations must return null. */
    val translationContext: TranslationContext? get() = null

    /**
     * Explicit current-state observation, not historical page attribution or loaded-file identity.
     * The owner must exclude inference and close for the whole call. Unsupported implementations
     * return null and must not be reported using a caller's declared EngineConfig instead.
     */
    @EngineRuntimeDiagnosticsApi
    fun runtimeDiagnostics(): EngineRuntimeSnapshot? = null

    /**
     * 翻譯單頁。不會 recycle 輸入 [page]；Translated/Partial 的 page 是另一個新 bitmap。
     * The caller owns both the returned page and analysis mask and must recycle them.
     * @param page 來源頁點陣圖（所有權仍屬呼叫端）。
     */
    suspend fun translatePage(page: Bitmap): PageResult

    /**
     * Retry only unresolved OCR groups using the immutable progress and raw detector mask saved
     * with the original. Existing successful targets must remain unchanged and never be sent as
     * new translation requests. [original] and [analysis.mask] remain caller-owned; an output
     * analysis owns an independent mask copy. Implementations without resume support fail
     * explicitly rather than translating an already rendered page as if it were the original.
     *
     * This low-level API does not embed a context in PageProgress. Before calling it, the caller
     * must compare the saved context with this instance's [translationContext]. Missing or changed
     * semantics require fresh [translatePage] from the preserved original; never reuse old targets.
     * The managed app service performs this guard atomically with engine registration.
     */
    suspend fun resumePage(original: Bitmap, analysis: PageAnalysis): PageResult =
        PageResult.Failed("resume: engine does not support partial OCR progress")

    /**
     * 單緒暖機：對每個原生 session（detector / OCR / 去字）各空跑一次推論，完成首次 lazy 初始化（權重預處理 / arena 配置等）。
     * **併發翻多頁前先呼叫一次**（單緒）——否則多頁同時打進「剛載好、還沒推論過」的冷 session 會撞首次初始化的 race → 原生 crash。
     * 建構後呼叫一次即可（見 fork `TranslationEngineService.ensureEngine`）；boxfill 去字不跑其 session、故不暖它。
     * Normal return means every required component warm-up completed. Failed attempts must throw;
     * the lifetime owner may handle ordinary exceptions as best-effort and keep cold inference serialized.
     * Cancellation signals and fatal errors must reach that owner without being consumed.
     */
    fun warmUp()

    /**
     * Release model resources; factory engines also drain and release their owned translation client.
     * The instance cannot accept new work afterwards. Callers must first finish image/model operations.
     */
    override fun close()
}

interface PromptOptionsTranslationEngine : TranslationEngine {
    fun contextForOptions(options: TranslationPromptOptions): TranslationContext?
    suspend fun translatePageWithOptions(page: Bitmap, options: TranslationPromptOptions): PageResult
    suspend fun resumePageWithOptions(
        original: Bitmap,
        analysis: PageAnalysis,
        options: TranslationPromptOptions,
    ): PageResult
}
