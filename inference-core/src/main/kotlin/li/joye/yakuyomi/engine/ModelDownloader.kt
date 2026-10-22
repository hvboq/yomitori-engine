package li.joye.yakuyomi.engine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import okhttp3.Call
import okhttp3.Callback
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

/** manifest（models.json）裡的一顆遠端模型。 */
data class RemoteModel(
    val role: String,   // manifest 的 role 字串（現有 detector／ocr／inpainter／charseg；引擎不寫死清單）
    val name: String,   // 落地檔名
    val url: String,
    val size: Long,
    val sha256: String,
)

/** 下載/驗證進度回報（reader 做 UI 用）。 */
sealed interface ModelProgress {
    val role: String
    val name: String
    data class Downloading(override val role: String, override val name: String, val bytes: Long, val total: Long) : ModelProgress
    data class Verifying(override val role: String, override val name: String) : ModelProgress
    data class Done(override val role: String, override val name: String) : ModelProgress
    data class Failed(override val role: String, override val name: String, val error: String) : ModelProgress
}

/**
 * 模型 hosted 下載 + sha256 驗證——BYOM 的「自動版」，與手動放檔**並存**（下載進同一個 models 資料夾，
 * 下游 :engine 的 `ModelSet` 解析不變）。引擎只管「抓 + 驗 + 落檔」；觸發時機、進度 UI、目標資料夾由 reader 決定
 * （對照 :engine 的 `LlmModels` 的引擎/fork 分法）。
 *
 * manifest（models.json）＝單一真理來源：列每顆模型的 url / size / sha256 / role，**版本化** ⇒ 雜湊永遠對得上
 * （解掉「權重更新 → checksum 誤判」的舊顧慮）。下載後逐顆 sha256 驗證＝確定抓到的跟發行版是同一份。
 *
 * 記憶體：下載與算雜湊都走 64KB 串流，**不把整顆模型讀進 JVM heap**（避開 512MB heap OOM，與模型載入同原則）。
 */
object ModelDownloader {

    /** 預設 manifest 位置（引擎 repo 公開後生效；reader 可覆寫成 release 資產或自架）。 */
    const val DEFAULT_MANIFEST_URL =
        "https://raw.githubusercontent.com/joyeli/yakuyomi-engine/main/models.json"

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(120, TimeUnit.SECONDS)
        .callTimeout(15, TimeUnit.MINUTES)
        .followSslRedirects(false)
        .build()

    /** 撈 manifest → 模型清單。失敗拋例外（reader 接住顯示）。 */
    suspend fun fetchManifest(url: String = DEFAULT_MANIFEST_URL): List<RemoteModel> = fetchManifest(url, client)

    internal suspend fun fetchManifest(url: String, httpClient: OkHttpClient): List<RemoteModel> =
        withContext(Dispatchers.IO) {
            validateUrl(url)
            val req = Request.Builder().url(url).get().build()
            execute(httpClient, req) { resp ->
                if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}")
                val source = resp.body.source()
                require(resp.body.contentLength() <= MAX_MANIFEST_BYTES) { "Model manifest too large" }
                source.request(MAX_MANIFEST_BYTES + 1)
                require(source.buffer.size <= MAX_MANIFEST_BYTES) { "Model manifest too large" }
                parseManifest(source.buffer.readUtf8())
            }
        }

    /** 解析 models.json（`{ version, models: [{role,name,url,size,sha256,...}] }`）。只給 [fetchManifest] 用。 */
    private fun parseManifest(json: String): List<RemoteModel> {
        val arr = JSONObject(json).getJSONArray("models")
        require(arr.length() in 1..MAX_MODELS) { "Invalid model count" }
        return (0 until arr.length()).map {
            val m = arr.getJSONObject(it)
            RemoteModel(
                role = m.getString("role"),
                name = m.getString("name"),
                url = m.getString("url"),
                size = m.getLong("size"),
                sha256 = m.getString("sha256").lowercase(),
            )
        }.also(::validateModels)
    }

    /**
     * 確保 [models] 都在 [destDir]：已存在且 size+sha256 相符的跳過，其餘下載後驗證。
     * 回傳 role→本機檔。任一顆失敗即拋例外（已下好的保留、壞檔刪除）。
     */
    suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        onProgress: (ModelProgress) -> Unit = {},
    ): Map<String, File> = ensure(models, destDir, client, onProgress)

    internal suspend fun ensure(
        models: List<RemoteModel>,
        destDir: File,
        httpClient: OkHttpClient,
        onProgress: (ModelProgress) -> Unit = {},
    ): Map<String, File> = withContext(Dispatchers.IO) {
        validateModels(models)
        require(destDir.isDirectory || destDir.mkdirs()) { "Cannot create model directory" }
        val out = LinkedHashMap<String, File>()
        for (m in models) {
            currentCoroutineContext().ensureActive()
            val file = File(destDir, m.name)
            require(file.canonicalFile.parentFile == destDir.canonicalFile) { "Model path escapes directory" }
            if (file.exists() && file.length() == m.size && sha256(file) == m.sha256) {
                onProgress(ModelProgress.Done(m.role, m.name)) // 已是正確版本
                out[m.role] = file
                continue
            }
            try {
                downloadOne(m, file, httpClient, onProgress)
                onProgress(ModelProgress.Done(m.role, m.name))
                out[m.role] = file
            } catch (t: Throwable) {
                onProgress(ModelProgress.Failed(m.role, m.name, t.message ?: t.javaClass.simpleName))
                throw t
            }
        }
        out
    }

    /** 串流下載到 `<name>.part` 再 rename（避免半成品被當完整檔）。 */
    private suspend fun downloadOne(
        m: RemoteModel,
        dest: File,
        httpClient: OkHttpClient,
        onProgress: (ModelProgress) -> Unit,
    ) {
        val context = currentCoroutineContext()
        val req = Request.Builder().url(m.url).get().build()
        execute(httpClient, req) { resp ->
            if (!resp.isSuccessful) throw RuntimeException("HTTP ${resp.code}")
            val body = resp.body
            require(body.contentLength() == -1L || body.contentLength() == m.size) { "Model size mismatch" }
            val total = m.size
            // Unique staging files avoid clobbering other attempts or following a preexisting symlink.
            val tmp = File.createTempFile("${dest.name}.", ".part", dest.parentFile)
            try {
                val digest = MessageDigest.getInstance("SHA-256")
                var acc = 0L
                body.byteStream().use { input ->
                    tmp.outputStream().use { output ->
                        val buf = ByteArray(1 shl 16)
                        var lastReport = 0L
                        while (true) {
                            context.ensureActive()
                            val read = input.read(buf)
                            if (read < 0) break
                            require(acc + read <= m.size) { "Model exceeds declared size" }
                            output.write(buf, 0, read)
                            digest.update(buf, 0, read)
                            acc += read
                            if (acc - lastReport >= (1 shl 20)) { // 每 ~1MB 回報
                                onProgress(ModelProgress.Downloading(m.role, m.name, acc, total))
                                lastReport = acc
                            }
                        }
                    }
                }
                require(acc == m.size) { "Model size mismatch" }
                onProgress(ModelProgress.Verifying(m.role, m.name))
                val got = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
                require(got == m.sha256) { "sha256 mismatch" }
                context.ensureActive()
                // Validate before publication; failed transfers must leave the previous model intact.
                Files.move(tmp.toPath(), dest.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
            } finally {
                tmp.delete()
            }
        }
    }

    internal fun validateModels(models: List<RemoteModel>) {
        require(models.size in 1..MAX_MODELS) { "Invalid model count" }
        require(models.map { it.name.lowercase() }.distinct().size == models.size) { "Duplicate model filename" }
        models.forEach { model ->
            require(model.name.length <= 128 && model.name.matches(Regex("[A-Za-z0-9][A-Za-z0-9_.-]*")) &&
                !model.name.contains("..")) { "Invalid model filename" }
            require(model.role.isNotBlank() && model.role.length <= 64) { "Invalid model role" }
            require(model.size in 1..MAX_MODEL_BYTES) { "Invalid model size" }
            require(model.sha256.matches(Regex("[a-f0-9]{64}"))) { "Invalid model checksum" }
            validateUrl(model.url)
        }
    }

    private fun validateUrl(value: String) {
        val url = value.toHttpUrl()
        require(url.isHttps && url.username.isEmpty() && url.password.isEmpty() && url.fragment == null) {
            "Model URLs must use HTTPS without credentials or fragments"
        }
    }

    private suspend fun <T> execute(httpClient: OkHttpClient, request: Request, block: (Response) -> T): T =
        suspendCancellableCoroutine { continuation ->
            val call = httpClient.newCall(request)
            continuation.invokeOnCancellation { call.cancel() }
            call.enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    continuation.resumeWith(Result.failure(e))
                }

                override fun onResponse(call: Call, response: Response) {
                    continuation.resumeWith(runCatching { response.use { block(it) } })
                }
            })
        }

    private const val MAX_MANIFEST_BYTES = 1024L * 1024L
    private const val MAX_MODEL_BYTES = 1024L * 1024L * 1024L
    private const val MAX_MODELS = 64

    /** 串流算 sha256（64KB buffer，不把整顆模型讀進 heap）。 */
    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buf = ByteArray(1 shl 16)
            while (true) {
                val read = input.read(buf)
                if (read < 0) break
                md.update(buf, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }
}
