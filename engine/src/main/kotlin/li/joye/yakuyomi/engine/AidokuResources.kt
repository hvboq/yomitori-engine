package li.joye.yakuyomi.engine

import org.json.JSONArray
import org.json.JSONObject

/**
 * Classpath loader for Aidoku V2 static pipeline parameters bundled under `aidoku_v2/`:
 * - `PipelineLineJoin.json` (S2b fragment merger)
 * - `PipelineLineKeep.json` (S3 LightGBM line keep gate)
 * - `PipelineLineBoxes.json` (S3refine projection-profile box edge snapper)
 * - `PipelineGrouping.json` (S4 paragraph grouping logistic scorer)
 * - `PipelineLineEndsForest.json` & `PipelineLineEnds.json` (S6 line-end mask extension)
 * - `ppocrv6-manga-v03-dict.txt` (S3 19,054-token character dictionary)
 */
object AidokuResources {
    const val PPOCRV6_DICT_ASSET_PATH = "models/ppocrv6-manga-v03-dict.txt"
    const val PPOCRV6_DICT_RESOURCE_PATH = "aidoku_v2/ppocrv6-manga-v03-dict.txt"
    const val EXPECTED_PPOCRV6_DICT_SIZE = 19_054

    val ppocrv6Dictionary: List<String> by lazy {
        val text = readResourceText(PPOCRV6_DICT_RESOURCE_PATH)
            ?: error("Missing bundled Aidoku V2 dictionary resource: $PPOCRV6_DICT_RESOURCE_PATH")
        parseDictionaryLines(text).also { tokens ->
            check(tokens.size == EXPECTED_PPOCRV6_DICT_SIZE) {
                "Unexpected PP-OCRv6 dictionary token count: ${tokens.size} (expected $EXPECTED_PPOCRV6_DICT_SIZE)"
            }
        }
    }

    internal fun parseDictionaryLines(rawText: String): List<String> {
        val cleaned = if (rawText.startsWith("\uFEFF")) rawText.substring(1) else rawText
        val normalized = cleaned.replace("\r\n", "\n")
        val lines = normalized.split('\n')
        // Drop only a single trailing empty line after the final newline; preserve space tokens (" ").
        return if (lines.isNotEmpty() && lines.last().isEmpty()) {
            lines.subList(0, lines.size - 1)
        } else {
            lines
        }
    }

    internal fun readJsonObject(name: String): JSONObject? {
        val text = readResourceText("aidoku_v2/$name.json") ?: return null
        return JSONObject(text)
    }

    private fun readResourceText(path: String): String? {
        val stream = AidokuResources::class.java.classLoader?.getResourceAsStream(path)
            ?: Thread.currentThread().contextClassLoader?.getResourceAsStream(path)
            ?: AidokuResources::class.java.getResourceAsStream("/$path")
            ?: return null
        return stream.bufferedReader(Charsets.UTF_8).use { it.readText() }
    }

    internal fun JSONArray.toStringList(): List<String> =
        List(length()) { idx -> getString(idx) }

    internal fun JSONArray.toIntArray(): IntArray =
        IntArray(length()) { idx -> getInt(idx) }

    internal fun JSONArray.toDoubleArray(): DoubleArray =
        DoubleArray(length()) { idx -> getDouble(idx) }

    internal fun JSONArray.to2DDoubleArray(): Array<DoubleArray> =
        Array(length()) { idx -> getJSONArray(idx).toDoubleArray() }

    /** numpy-style median (mean of two middle elements for even counts). */
    internal fun median(values: DoubleArray): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.copyOf()
        sorted.sort()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else 0.5 * (sorted[mid - 1] + sorted[mid])
    }

    internal fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        return median(values.toDoubleArray())
    }
}
