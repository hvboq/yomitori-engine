package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toIntArray
import li.joye.yakuyomi.engine.AidokuResources.toStringList
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineLineKeep.swift` (Stage S3 LightGBM line-keep gate).
 * Scores 34 features across OCR text composition, line geometry, page context, and S1 layout coverage
 * using `PipelineLineKeep.json`; drops non-text false positives below `threshold * lineKeepScale`.
 */
internal object AidokuLineKeep {
    private const val LINE_KEEP_SCALE = 1.0

    private val SPACE_CODEPOINTS = intArrayOf(0x20, 0x3000, 0x09, 0x0A, 0x0D).toHashSet()
    private val PUNCTUATION_CODEPOINTS = intArrayOf(
        0x21, 0x28, 0x29, 0x2C, 0x2D, 0x2E, 0x3F, 0x7E,
        0x2015, 0x2026, 0x2605, 0x2606, 0x2661, 0x2665,
        0x3001, 0x3002, 0x300C, 0x300D, 0x300E, 0x300F,
        0x301C, 0x30FB, 0x30FC, 0xFF01, 0xFF08, 0xFF09,
        0xFF0C, 0xFF0E, 0xFF1F,
    ).toHashSet()

    internal class Model(
        val features: List<String>,
        val threshold: Double,
        val roots: IntArray,
        val feature: IntArray,
        val split: DoubleArray,
        val left: IntArray,
        val right: IntArray,
        val value: DoubleArray,
    ) {
        fun probability(x: DoubleArray): Double {
            var z = 0.0
            for (root in roots) {
                var node = root
                while (left[node] >= 0) {
                    node = if (x[feature[node]] <= split[node]) left[node] else right[node]
                }
                z += value[node]
            }
            return 1.0 / (1.0 + exp(-z))
        }
    }

    internal val sharedModel: Model? by lazy {
        val json = AidokuResources.readJsonObject("PipelineLineKeep") ?: return@lazy null
        Model(
            features = json.getJSONArray("features").toStringList(),
            threshold = json.getDouble("threshold"),
            roots = json.getJSONArray("roots").toIntArray(),
            feature = json.getJSONArray("feature").toIntArray(),
            split = json.getJSONArray("split").toDoubleArray(),
            left = json.getJSONArray("left").toIntArray(),
            right = json.getJSONArray("right").toIntArray(),
            value = json.getJSONArray("value").toDoubleArray(),
        )
    }

    fun filter(
        lines: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        pageWidth: Double,
        pageHeight: Double,
        model: Model? = sharedModel,
    ): List<AidokuLine> {
        if (model == null || lines.isEmpty() || LINE_KEEP_SCALE <= 0.0 || pageWidth <= 0.0 || pageHeight <= 0.0) {
            return lines
        }
        val rows = features(lines, layout, pageWidth, pageHeight)
        val cutoff = model.threshold * LINE_KEEP_SCALE
        val out = ArrayList<AidokuLine>(lines.size)
        for (i in lines.indices) {
            if (model.probability(rows[i]) >= cutoff) {
                out.add(lines[i])
            }
        }
        return out
    }

    internal fun textFeatures(text: String): DoubleArray {
        val scalars = ArrayList<Int>(text.length)
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            idx += Character.charCount(cp)
            if (!SPACE_CODEPOINTS.contains(cp)) {
                scalars.add(cp)
            }
        }
        val n = scalars.size.toDouble()
        val d = max(n, 1.0)
        var kana = 0.0
        var kanji = 0.0
        var latin = 0.0
        var digit = 0.0
        var punct = 0.0
        val distinct = HashSet<Int>(scalars.size * 2)
        var run = 1
        var best = if (scalars.isEmpty()) 0 else 1
        for (i in scalars.indices) {
            val cp = scalars[i]
            distinct.add(cp)
            if (cp in 0x3040..0x30FF || cp in 0xFF66..0xFF9D) kana += 1.0
            if (cp in 0x3400..0x9FFF || cp in 0xF900..0xFAFF) kanji += 1.0
            if (cp in 0x41..0x5A || cp in 0x61..0x7A || cp in 0xFF21..0xFF3A || cp in 0xFF41..0xFF5A) latin += 1.0
            if (cp in 0x30..0x39 || cp in 0xFF10..0xFF19) digit += 1.0
            if (PUNCTUATION_CODEPOINTS.contains(cp)) punct += 1.0
            if (i > 0) {
                run = if (cp == scalars[i - 1]) run + 1 else 1
                if (run > best) best = run
            }
        }
        return doubleArrayOf(
            n,
            kana / d,
            kanji / d,
            latin / d,
            digit / d,
            (n - kana - kanji - latin - digit) / d,
            punct / d,
            best.toDouble() / d,
            distinct.size.toDouble() / d,
            if (kana + kanji > 0.0) 1.0 else 0.0,
        )
    }

    private class Box(val x0: Double, val y0: Double, val x1: Double, val y1: Double) {
        constructor(r: AidokuRect) : this(r.minX, r.minY, r.maxX, r.maxY)

        val area: Double get() = max(0.0, x1 - x0) * max(0.0, y1 - y0)

        fun inter(o: Box): Double =
            max(0.0, min(x1, o.x1) - max(x0, o.x0)) * max(0.0, min(y1, o.y1) - max(y0, o.y0))

        fun coveredBy(o: Box): Double {
            val a = area
            return if (a > 0.0) inter(o) / a else 0.0
        }

        fun iou(o: Box): Double {
            val i = inter(o)
            val u = area + o.area - i
            return if (u > 0.0) i / u else 0.0
        }
    }

    internal fun features(
        lines: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        pageWidth: Double,
        pageHeight: Double,
    ): Array<DoubleArray> {
        val side = max(pageWidth, pageHeight)
        val boxes = Array(lines.size) { Box(lines[it].bounds) }
        val thickness = DoubleArray(lines.size) { i ->
            val b = boxes[i]
            if (lines[i].vertical) b.x1 - b.x0 else b.y1 - b.y0
        }
        val confident = ArrayList<Double>(lines.size)
        for (i in lines.indices) {
            if (lines[i].confidence.toDouble() >= 0.6) confident.add(thickness[i])
        }
        val pageThickness = if (confident.isEmpty()) 1.0 else AidokuResources.median(confident)

        val orderedKinds = arrayOf(
            AidokuLayoutKind.TEXT,
            AidokuLayoutKind.BALLOON,
            AidokuLayoutKind.SFX,
            AidokuLayoutKind.FRAME,
        )
        val regionsByKind = Array(orderedKinds.size) { k ->
            val kind = orderedKinds[k]
            layout.filter { it.kind == kind }.map { Box(it.bounds) to it.score.toDouble() }
        }

        return Array(lines.size) { i ->
            val line = lines[i]
            val b = boxes[i]
            val w = b.x1 - b.x0
            val h = b.y1 - b.y0
            val t = thickness[i]
            val length = if (line.vertical) h else w
            val clamped = max(t, 1.0)
            val text = textFeatures(line.text)

            val row = DoubleArray(34)
            var pos = 0
            row[pos++] = line.detectionScore.toDouble()
            row[pos++] = line.confidence.toDouble()
            row[pos++] = text[0] / max(length / clamped, 0.3)
            for (v in text) row[pos++] = v

            for (kindList in regionsByKind) {
                var maxWeighted = 0.0
                var maxCov = 0.0
                for ((rBox, rScore) in kindList) {
                    val cov = b.coveredBy(rBox)
                    val weighted = cov * rScore
                    if (weighted > maxWeighted) maxWeighted = weighted
                    if (cov > maxCov) maxCov = cov
                }
                row[pos++] = maxWeighted
                row[pos++] = maxCov
            }

            val cx = 0.5 * (b.x0 + b.x1)
            val cy = 0.5 * (b.y0 + b.y1)
            var overlap = 0.0
            var inside = 0.0
            var neighbours = 0
            for (j in lines.indices) {
                if (j == i) continue
                val o = boxes[j]
                val iouVal = b.iou(o)
                if (iouVal > overlap) overlap = iouVal
                if (lines[j].confidence > line.confidence) {
                    val cov = b.coveredBy(o)
                    if (cov > inside) inside = cov
                }
                if (abs(0.5 * (o.x0 + o.x1) - cx) < 3.0 * clamped + 0.5 * w &&
                    abs(0.5 * (o.y0 + o.y1) - cy) < 3.0 * clamped + 0.5 * h
                ) {
                    neighbours++
                }
            }

            val edgeMin = min(min(b.x0, pageWidth - b.x1), min(b.y0, pageHeight - b.y1))
            row[pos++] = t / side
            row[pos++] = length / side
            row[pos++] = length / clamped
            row[pos++] = (w * h) / (pageWidth * pageHeight)
            row[pos++] = if (line.vertical) 1.0 else 0.0
            row[pos++] = t / max(pageThickness, 1.0)
            row[pos++] = cx / pageWidth
            row[pos++] = cy / pageHeight
            row[pos++] = edgeMin / side
            row[pos++] = overlap
            row[pos++] = inside
            row[pos++] = neighbours.toDouble()
            row[pos] = lines.size.toDouble()
            row
        }
    }
}
