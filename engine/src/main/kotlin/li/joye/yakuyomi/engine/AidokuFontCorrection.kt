package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max

/**
 * Port of Aidoku V2 `PipelineFontCorrection.swift` (Stage S8 pitch-based font size correction).
 * Loads `aidoku_v2/PipelineFontSize.json`.
 */
internal object AidokuFontCorrection {
    const val FONT_LEVEL = 0.02845

    internal class Model(
        val bias: Double,
        val n0: Double,
        val maxSpread: Double,
        val latin: Double,
        val cellWeights: DoubleArray,
        val cellOffset: Double,
    )

    internal val sharedModel: Model? by lazy {
        val json = AidokuResources.readJsonObject("PipelineFontSize") ?: return@lazy null
        val cellWeights = json.getJSONArray("cellWeights").toDoubleArray()
        if (cellWeights.size != 12) return@lazy null
        Model(
            bias = json.getDouble("bias"),
            n0 = json.getDouble("n0"),
            maxSpread = json.getDouble("maxSpread"),
            latin = json.getDouble("latin"),
            cellWeights = cellWeights,
            cellOffset = json.getDouble("cellOffset"),
        )
    }

    enum class CellClass(val index: Int) {
        CJK(0),
        SMALL(1),
        LONG(2),
        HALF_PUNCT(3),
        ELLIPSIS(4),
        DOT(5),
        BANG(6),
        TILDE(7),
        ASCII(8),
        OTHER(9),
    }

    private val SMALL = codePointSet("ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
    private val LONG = codePointSet("ーｰ一—―－-")
    private val HALF_PUNCT = codePointSet("、。，．,「」『』（）()【】〈〉《》“”\"'［］[]")
    private val ELLIPSIS = codePointSet("…‥")
    private val DOT = codePointSet(".・･·")
    private val BANG = codePointSet("!?！？")
    private val TILDE = codePointSet("~～〜∼")

    private fun codePointSet(s: String): HashSet<Int> {
        val out = HashSet<Int>(s.length * 2)
        var i = 0
        while (i < s.length) {
            val cp = s.codePointAt(i)
            out.add(cp)
            i += Character.charCount(cp)
        }
        return out
    }

    /** Matches Swift `Unicode.Scalar.Properties.isWhitespace` (White_Space property). */
    internal fun isUnicodeWhiteSpace(cp: Int): Boolean =
        cp in 0x0009..0x000D ||
            cp == 0x0020 ||
            cp == 0x0085 ||
            cp == 0x00A0 ||
            cp == 0x1680 ||
            cp in 0x2000..0x200A ||
            cp == 0x2028 ||
            cp == 0x2029 ||
            cp == 0x202F ||
            cp == 0x205F ||
            cp == 0x3000

    fun corrected(
        blocks: List<AidokuBlock>,
        fonts: DoubleArray,
        groups: IntArray,
        rgbSource: AidokuRgbSource?,
        model: Model? = sharedModel,
        checkActive: () -> Unit = {},
    ): DoubleArray {
        if (blocks.isEmpty() || model == null) return fonts
        val pitches = HashMap<Int, ArrayList<Pair<Double, Double>>>()
        for (i in blocks.indices) {
            checkActive()
            val block = blocks[i]
            val group = groups[i]
            for (line in block.lines) {
                if (line.text.isEmpty()) continue
                val ext = inkExtent(line.polygon, block.vertical, rgbSource) ?: continue
                if (ext <= 0) continue
                val cells = cellCount(line.text, model)
                if (cells < 0.5) continue
                pitches.getOrPut(group) { ArrayList() }.add(ln(ext.toDouble() / cells) to cells)
            }
        }
        val members = LinkedHashMap<Int, ArrayList<Int>>()
        for (i in blocks.indices) {
            members.getOrPut(groups[i]) { ArrayList() }.add(i)
        }
        val result = fonts.copyOf()
        for ((group, indices) in members) {
            val a0 = ln(fonts[indices[0]]) - model.bias
            var size = a0
            if (isLatin(indices.map { blocks[it] })) {
                size = a0 + model.latin
            } else {
                val lines = pitches[group]
                if (!lines.isNullOrEmpty()) {
                    val p = weightedMedian(lines)
                    val spread = weightedMedian(lines.map { abs(it.first - p) to it.second })
                    val n = lines.sumOf { it.second }
                    if (spread <= model.maxSpread) {
                        size = a0 + n / (n + model.n0) * (p - a0)
                    }
                }
            }
            val finalSize = exp(size + FONT_LEVEL)
            for (idx in indices) result[idx] = finalSize
        }
        return result
    }

    /** First value (ascending, stable tie-break) whose cumulative weight reaches half the total (no averaging). */
    fun weightedMedian(items: List<Pair<Double, Double>>): Double {
        if (items.isEmpty()) return 0.0
        val sorted = items.withIndex().sortedWith { a, b ->
            val cmp = a.value.first.compareTo(b.value.first)
            if (cmp != 0) cmp else a.index.compareTo(b.index)
        }
        val half = 0.5 * sorted.sumOf { it.value.second }
        var cumulative = 0.0
        for (entry in sorted) {
            cumulative += entry.value.second
            if (cumulative >= half) return entry.value.first
        }
        return sorted.last().value.first
    }

    fun isLatin(blocks: List<AidokuBlock>): Boolean {
        if (blocks.count { !it.vertical } * 2 <= blocks.size) return false
        var ascii = 0
        var total = 0
        for (block in blocks) {
            val text = block.sourceText
            var i = 0
            while (i < text.length) {
                val cp = text.codePointAt(i)
                i += Character.charCount(cp)
                if (isUnicodeWhiteSpace(cp)) continue
                total++
                if (cellClass(cp) == CellClass.ASCII) ascii++
            }
        }
        return ascii.toDouble() / max(1, total).toDouble() > 0.5
    }

    fun cellClass(cp: Int): CellClass {
        if (cp in SMALL) return CellClass.SMALL
        if (cp in LONG) return CellClass.LONG
        if (cp in HALF_PUNCT) return CellClass.HALF_PUNCT
        if (cp in ELLIPSIS) return CellClass.ELLIPSIS
        if (cp in DOT) return CellClass.DOT
        if (cp in BANG) return CellClass.BANG
        if (cp in TILDE) return CellClass.TILDE
        if (cp < 128 && (Character.isAlphabetic(cp) || cp in '0'.code..'9'.code)) return CellClass.ASCII
        return when (cp) {
            in 0x3040..0x30FF,
            in 0x4E00..0x9FFF,
            in 0x3400..0x4DBF,
            in 0xF900..0xFAFF,
            in 0xFF10..0xFF5A,
            in 0xAC00..0xD7AF,
            -> CellClass.CJK
            else -> CellClass.OTHER
        }
    }

    fun cellCount(text: String, model: Model? = sharedModel): Double {
        if (model == null) return 0.0
        val counts = DoubleArray(12)
        var previous: CellClass? = null
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            i += Character.charCount(cp)
            if (isUnicodeWhiteSpace(cp)) {
                previous = null
                continue
            }
            val c = cellClass(cp)
            counts[c.index] += 1.0
            if (c != previous) {
                if (c == CellClass.ELLIPSIS) {
                    counts[10] += 1.0
                } else if (c == CellClass.BANG) {
                    counts[11] += 1.0
                }
            }
            previous = c
        }
        var sum = model.cellOffset
        for (k in 0 until 12) sum += counts[k] * model.cellWeights[k]
        return sum
    }

    fun inkExtent(polygon: List<Pt>, vertical: Boolean, rgbSource: AidokuRgbSource?): Int? {
        if (polygon.isEmpty() || rgbSource == null) return null
        val width = rgbSource.width
        val height = rgbSource.height
        var minX = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY
        for (p in polygon) {
            val x = p.x.toDouble()
            val y = p.y.toDouble()
            if (x < minX) minX = x
            if (x > maxX) maxX = x
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val pad = 0.15 * (if (vertical) maxX - minX else maxY - minY)
        if (!pad.isFinite()) return null
        fun clamp(v: Double, limit: Int): Int = v.coerceIn(0.0, limit.toDouble()).toInt()
        val x0 = clamp(floor(minX - pad), width)
        val x1 = clamp(ceil(maxX + pad), width)
        val y0 = clamp(floor(minY - pad), height)
        val y1 = clamp(ceil(maxY + pad), height)
        val w = x1 - x0
        val h = y1 - y0
        if (w < 4 || h < 4) return null
        val gray = rgbSource.readGrayPlane(x0, y0, w, h) ?: return null
        return inkExtent(gray, w, h, vertical)
    }

    fun inkExtent(gray: ByteArray, width: Int, height: Int, vertical: Boolean): Int {
        val histogram = DoubleArray(256)
        for (b in gray) histogram[b.toInt() and 0xFF] += 1.0
        val threshold = otsu(histogram)
        val dark = BooleanArray(gray.size) { (gray[it].toInt() and 0xFF) <= threshold }
        var border = 0
        for (x in 0 until width) {
            if (dark[x]) border++
            if (dark[(height - 1) * width + x]) border++
        }
        for (y in 0 until height) {
            if (dark[y * width]) border++
            if (dark[y * width + width - 1]) border++
        }
        val inkIsDark = border.toDouble() / (2.0 * (width + height)) < 0.5
        val along = IntArray(if (vertical) height else width)
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                if (dark[row + x] == inkIsDark) {
                    along[if (vertical) y else x]++
                }
            }
        }
        var sum = 0
        for (v in along) sum += v
        val mean = sum.toDouble() / along.size.toDouble()
        if (mean <= 0.0) return 0
        val cutoff = 0.25 * mean
        var first = -1
        var last = -1
        for (i in along.indices) {
            if (along[i].toDouble() >= cutoff) {
                if (first < 0) first = i
                last = i
            }
        }
        return if (first < 0) 0 else last - first + 1
    }

    /** Otsu threshold (between-class variance argmax, first on ties) of a 256-bin histogram. */
    fun otsu(histogram: DoubleArray): Int {
        var total = 0.0
        for (v in histogram) total += v
        val cumW = DoubleArray(256)
        val cumMu = DoubleArray(256)
        var w = 0.0
        var mu = 0.0
        for (i in 0 until 256) {
            val p = histogram[i] / total
            w += p
            mu += p * i
            cumW[i] = w
            cumMu[i] = mu
        }
        var best = 0
        var bestScore = Double.NEGATIVE_INFINITY
        for (i in 0 until 256) {
            val d = mu * cumW[i] - cumMu[i]
            val denom = cumW[i] * (1.0 - cumW[i])
            var score = (d * d) / denom
            if (!score.isFinite()) score = 0.0
            if (score > bestScore) {
                best = i
                bestScore = score
            }
        }
        return best
    }
}
