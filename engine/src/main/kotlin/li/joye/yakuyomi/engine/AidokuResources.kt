package li.joye.yakuyomi.engine

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.ceil
import kotlin.math.floor

/**
 * Flat-array LightGBM tree (`x[f[node]] <= t[node]` goes left; negative child -> leaf `-child - 1`).
 * Threshold comparisons are IEEE-754 `Double` (NOT cast to Float).
 */
internal class AidokuLgbTree(
    val f: IntArray,
    val t: DoubleArray,
    val l: IntArray,
    val r: IntArray,
    val v: DoubleArray,
)

internal class AidokuLgbForest(val trees: List<AidokuLgbTree>) {
    fun sum(x: DoubleArray): Double {
        var total = 0.0
        for (tree in trees) {
            var node = 0
            while (node >= 0) {
                node = if (x[tree.f[node]] <= tree.t[node]) tree.l[node] else tree.r[node]
            }
            total += tree.v[-node - 1]
        }
        return total
    }
}

/**
 * Classpath loader for Aidoku V2 static pipeline parameters bundled under `aidoku_v2/`:
 * - `PipelineLineJoin.json` (S2b fragment merger)
 * - `PipelineLineKeep.json` (S3 LightGBM line keep gate)
 * - `PipelineLineBoxes.json` (S3refine projection-profile box edge snapper)
 * - `PipelineGrouping.json` (S4 paragraph grouping logistic scorer)
 * - `PipelineInterior.json` (S4b balloon interior gate + joint regressor)
 * - `PipelineLineEndsForest.json` & `PipelineLineEnds.json` (S6 line-end mask extension)
 * - `PipelineFillPeaks.json`, `PipelineFontSize.json`, `PipelineOutlineWidth.json`, `PipelineWeights.bin` (S8 style)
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

    /** Eagerly touches all static Aidoku V2 tables so the first translated page does not stall parsing JSON. */
    internal fun preloadTables() {
        ppocrv6Dictionary
        AidokuLineAssembly.sharedModel
        AidokuLineKeep.sharedModel
        AidokuLineBoxes.sharedModel
        AidokuParagraphGrouping.sharedModel
        AidokuInteriorModel.sharedModel
        AidokuRemovalMask.sharedLineEndsForest
        AidokuRemovalMask.sharedLineEndClassifier
        AidokuFontCorrection.sharedModel
        AidokuFillPeakRanker.sharedModel
        AidokuOutlineWidthModel.sharedModel
        AidokuWeightFile.tables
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

    internal fun readResourceBytes(path: String): ByteArray? {
        val stream = AidokuResources::class.java.classLoader?.getResourceAsStream(path)
            ?: Thread.currentThread().contextClassLoader?.getResourceAsStream(path)
            ?: AidokuResources::class.java.getResourceAsStream("/$path")
            ?: return null
        return stream.use { it.readBytes() }
    }

    private fun readResourceText(path: String): String? {
        val bytes = readResourceBytes(path) ?: return null
        return bytes.toString(Charsets.UTF_8)
    }

    internal fun parseLgbTrees(arr: JSONArray): List<AidokuLgbTree> =
        List(arr.length()) { idx ->
            val obj = arr.getJSONObject(idx)
            AidokuLgbTree(
                f = obj.getJSONArray("f").toIntArray(),
                t = obj.getJSONArray("t").toDoubleArray(),
                l = obj.getJSONArray("l").toIntArray(),
                r = obj.getJSONArray("r").toIntArray(),
                v = obj.getJSONArray("v").toDoubleArray(),
            )
        }

    /** Matches Swift `Double.rounded()` (`.toNearestOrAwayFromZero`). */
    internal fun roundAwayFromZero(v: Double): Int =
        if (v >= 0.0) floor(v + 0.5).toInt() else ceil(v - 0.5).toInt()

    /** Matches Swift `Double.rounded(.toNearestOrEven)` (IEEE-754 banker's rounding). */
    internal fun roundHalfToEven(v: Double): Double = Math.rint(v)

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
