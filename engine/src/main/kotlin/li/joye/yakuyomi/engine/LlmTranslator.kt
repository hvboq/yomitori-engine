package li.joye.yakuyomi.engine

import android.util.Log
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

/** LLM 一次請求的 token 用量（OpenAI 相容 `usage`）。供統計：成本/用量只記 token，不計價。 */
data class Usage(val promptTokens: Int, val completionTokens: Int)

/**
 * 雲端 LLM 翻譯（OpenAI 相容）。參數見 [TranslatorConfig]（provider/model/base/lang/temp 皆可設定）。
 *
 * Region-aware prompt with JSON-escaped OCR input; output keeps the upstream <|i|> marker protocol.
 * Optional few-shot examples are validated and converted to the same input format.
 *   **語言對不寫死**：toLangName/fromLangName/sample* 全可設定（來源也可換 OCR 模型＝BYOM）。
 *   Invalid responses return an error for the entire batch; Pipeline preserves the source page for retry.
 *   Successful translations pass through optional [postProcess].
 * 此類只管「一頁」；跨頁批次與並發是呼叫端的事（fork 的 PageTranslator 以 Semaphore(pipelineDepth) 負責）。
 * cfg.batchSize / batchConcurrent 在引擎端**無消費者**、只是上游 config schema 的鏡射，見 [TranslatorConfig]。
 */
class LlmTranslator(
    private val apiKey: String,
    private val cfg: TranslatorConfig = TranslatorConfig(),
    private val postProcess: ((String) -> String)? = null,
) : Translator, AutoCloseable {

    // An arbitrary postProcess lambda cannot be identified safely from its class or toString().
    override val translationContext: TranslationContext? =
        if (postProcess == null) TranslationContext.fromTranslator(cfg) else null

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .callTimeout(150, TimeUnit.SECONDS)
        .followRedirects(false)
        .followSslRedirects(false)
        .build()

    // newBuilder observers may share these resources; unrelated injected transports are not owned.
    private val ownedDispatcher = client.dispatcher
    private val ownedConnectionPool = client.connectionPool
    private val requestLifetime = OwnedCallLifetime(
        transportIsIdle = {
            // After the last logical lease no new call can enqueue. Check the queue first so an
            // existing queued-to-running transition cannot look idle between the two snapshots.
            ownedDispatcher.queuedCallsCount() == 0 && ownedDispatcher.runningCallsCount() == 0
        },
        releaseResources = ::releaseOwnedClient,
    )
    private val transportIdleCallback = Runnable { requestLifetime.transportBecameIdle() }

    init {
        ownedDispatcher.idleCallback = transportIdleCallback
    }

    /** Reject new calls, let existing page requests finish, then release this client's resources. */
    override fun close() = requestLifetime.close()

    private fun releaseOwnedClient() {
        try {
            ownedConnectionPool.evictAll()
        } finally {
            try {
                // Graceful shutdown never interrupts a callback finishing on an OkHttp worker.
                ownedDispatcher.executorService.shutdown()
            } finally {
                if (ownedDispatcher.idleCallback === transportIdleCallback) ownedDispatcher.idleCallback = null
            }
        }
    }

    /**
     * 翻譯一頁的完整結果（含診斷 metadata）。**per-call** 回傳（非共享欄位）→ 跨頁併發時各頁拿自己的
     * usage/error/raw、互不覆蓋（見 [translateDetailed]）。
     */
    data class TranslateResult @JvmOverloads constructor(
        val translations: List<String>,
        val usage: Usage? = null,
        /** Non-null for transport, completion, or exact-ID validation failure. */
        val error: String? = null,
        /** 原始回應前段（診斷用）。 */
        val raw: String? = null,
        /** Safe request/protocol metadata for this call only. */
        val failure: ProcessingFailure? = null,
    )

    // —— 以下三個單值欄位只供**單執行緒**呼叫端（如 sandbox 診斷）用。★跨頁併發下會被別頁覆蓋 → race，
    //    併發路徑（[Pipeline]）**不讀這些**、改用 [translateDetailed] 的 per-call 回傳。 ——
    /** 最近一次失敗原因（診斷用；成功為 null）。★併發下會 race，見上。 */
    var lastError: String? = null
        private set

    /** 最近一次原始回應前段（診斷用）。★併發下會 race，見上。 */
    var lastRaw: String? = null
        private set

    /**
     * 翻譯一頁的所有 query → **per-call** [TranslateResult]（translations + usage + error + raw）。
     * 全程走區域變數、**不寫任何實例欄位** → 多頁併發呼叫互不干擾（跨頁流水線安全）。[Pipeline] 走這條。
     */
    suspend fun translateDetailed(queries: List<String>): TranslateResult {
        if (queries.isEmpty()) return TranslateResult(emptyList())
        return try {
            val lease = checkNotNull(requestLifetime.begin()) { "Translation client is closed" }
            lease.use {
                val messages = buildMessages(queries)
                val (raw, usage) = withTranslationRequestFailure { request(messages) }
                val translations = parseClassifiedTranslations(raw, queries.size, postProcess)
                TranslateResult(translations, usage, null, raw.take(220))
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (t: Throwable) {
            // Provider error bodies and parser exceptions can reflect credentials or OCR text.
            val error = safeHttpError(translationFailureCause(t))
            Log.e(TAG, "Translation failed; source retained: $error")
            TranslateResult(queries, null, error, null, translationFailure(t))
        }
    }

    /**
     * [Translator] 介面實作：委派 [translateDetailed]，並把 metadata 回填單值診斷欄位（**單執行緒**呼叫端用）。
     * 併發路徑請直接呼叫 [translateDetailed] 拿 per-call 結果，別讀 [lastError]/[lastRaw]/[lastUsage]（會 race）。
     */
    override suspend fun translate(queries: List<String>): List<String> {
        val r = translateDetailed(queries)
        lastRaw = r.raw
        lastError = r.error
        return r.translations
    }

    private fun buildMessages(queries: List<String>): JSONArray {
        return JSONArray().apply {
            TranslationPrompt.messages(queries, cfg).forEach {
                put(msg(it.role, it.content))
            }
        }
    }

    private fun msg(role: String, content: String) =
        JSONObject().put("role", role).put("content", content)

    /**
     * 映射層回傳的值 → JSON 可放的值。純量原樣，Map 遞迴成 [JSONObject]
     *（巢狀物件的欄位確實存在，如 DeepSeek `thinking:{type:disabled}`、OpenRouter `reasoning:{effort:none}`）。
     */
    private fun toJson(v: Any): Any = when (v) {
        is Map<*, *> -> JSONObject().apply {
            v.forEach { (k, value) -> if (k != null && value != null) put(k.toString(), toJson(value)) }
        }
        else -> v
    }

    /**
     * 回傳 (回應內容, token 用量)——per-call、不寫實例欄位（跨頁併發安全）。usage 缺欄/代理不回＝null。
     *
     * **思考參數自癒**（2026-09-04）：各家的「關思考」欄位與可用值改版頻繁（DeepSeek 退役 model、
     * Gemini 2.0 停役、Groq 停役、Gemini「thinking level MINIMAL 不支援」＝半年內第四次），
     * [LlmProviders.PARAM_RULES] 這種靜態表永遠追不上 ⇒ 收到 400 且 error body 指向思考參數時，
     * **脫掉思考參數重送一次**。代價＝該次請求用該模型的預設思考行為（可能較慢/較貴），
     * 但「能翻」遠優於「整章 400」。純參數協商、不改語意；只重試一次、避免無限退讓。
     */
    private suspend fun request(messages: JSONArray): Pair<String, Usage?> = retryTransientTranslationRequest {
        requestCompatible(messages)
    }

    private suspend fun requestCompatible(messages: JSONArray): Pair<String, Usage?> {
        val key = "${cfg.apiBase}|${cfg.provider}|${LlmProviders.migrateModel(cfg.provider, cfg.model)}"
        // 已知會拒的組合直接不送（否則整章每頁都先白花一次 400）。跨頁、跨引擎重建都記得。
        if (key in thinkingRejected) return requestOnce(messages, dropThinking = true)
        return try {
            requestOnce(messages, dropThinking = false)
        } catch (e: HttpStatusFailure) {
            if (!e.thinkingRejected) throw e
            thinkingRejected.add(key)
            Log.w(TAG, "Thinking parameter rejected; retrying without it")
            requestOnce(messages, dropThinking = true)
        }
    }

    private suspend fun requestOnce(
        messages: JSONArray,
        dropThinking: Boolean,
    ): Pair<String, Usage?> = withContext(Dispatchers.IO) {
        // 退役 model 名稱遷移（見 LlmProviders.RETIRED_MODELS）：2026-07-24 DeepSeek 砍掉 deepseek-chat /
        // deepseek-reasoner，舊設定送出去會 400。這裡就地換名 ⇒ 存著舊名稱的使用者不用手動改設定。
        // 只認 provider id（custom/sakura 的同名模型不動）；除 model 外請求其餘欄位一字不動。
        val model = LlmProviders.migrateModel(cfg.provider, cfg.model)
        // 其餘欄位（temperature、思考開關…）交給 per-provider/per-model 的相容映射（[ParamRule]）決定「送不送 /
        // 送什麼 / clamp 到哪」——各家能吃的欄位不一致（OpenAI reasoning 模型連 temperature 都拒收），
        // 照單全送就是 400。model/messages/stream 是每家共通的三件、固定組。
        val json = JSONObject()
            .put("model", model)
            .put("messages", messages)
            .put("stream", false)
        LlmProviders.requestParams(cfg.provider, model, cfg.thinking, cfg.temperature)
            .filterKeys { !(dropThinking && it in THINKING_KEYS) }
            .forEach { (k, v) -> json.put(k, toJson(v)) }
        val body = json.toString().toRequestBody("application/json".toMediaType())
        val req = Request.Builder()
            .url(cfg.apiBase)
            .apply { if (apiKey.isNotBlank()) header("Authorization", "Bearer $apiKey") }
            .post(body)
            .build()
        val response = client.executeBounded(req)
        withInvalidTranslationResponse {
            val obj = JSONObject(response)
            val usage = obj.optJSONObject("usage")?.let { u ->
                Usage(u.optInt("prompt_tokens", 0), u.optInt("completion_tokens", 0))
            }
            val choice = obj.getJSONArray("choices").getJSONObject(0)
            // Some compatible servers omit finish_reason; an explicit non-stop reason is never complete.
            val finish = choice.optString("finish_reason", "")
            require(finish.isEmpty() || finish == "stop") { "Incomplete completion: $finish" }
            val message = choice.getJSONObject("message")
            require(message.isNull("refusal") || message.optString("refusal").isBlank()) { "Translation refused" }
            val content = message.getString("content")
            content to usage
        }
    }

    companion object {
        private const val TAG = "LlmTranslator"

        /** 所有 provider 用來「開/關思考」的頂層欄位名（見 [LlmProviders.PARAM_RULES]）。自癒重試時整組脫掉。 */
        private val THINKING_KEYS = setOf("reasoning_effort", "reasoning", "thinking", "enable_thinking")

        /**
         * 已知「送思考參數就 400」的 provider|model（自癒重試學到的）。process 級、跨頁跨引擎重建共用
         * ⇒ 一章只白花第一次那一發。不落磁碟：各家改版後重開 app 會重新探一次、自動恢復送思考參數。
         */
        private val thinkingRejected = java.util.Collections.newSetFromMap(
            java.util.concurrent.ConcurrentHashMap<String, Boolean>(),
        )

        /**
         * 這個 400 是不是「思考參數不被接受」？——比對各家實測訊息的共同字眼，寧可窄一點：
         * 誤判成是 ⇒ 白花一次請求；誤判成不是 ⇒ 回到原本的整章失敗（不會更糟）。
         * 實例：Gemini「Thinking level MINIMAL is not supported for this model」、
         * Groq「reasoning_effort is not supported with this model」、
         * OpenAI reasoning 模型對取樣參數的「Unsupported parameter」。
         */
        internal fun isThinkingParamRejection(msg: String): Boolean {
            if (!msg.startsWith("HTTP 400")) return false
            val m = msg.lowercase()
            val mentionsThinking = listOf("thinking", "reasoning").any { it in m }
            val mentionsUnsupported = listOf(
                "not supported", "unsupported", "not allowed",
                "invalid", "unrecognized", "unknown",
            ).any { it in m }
            return mentionsThinking && mentionsUnsupported
        }
    }
}
