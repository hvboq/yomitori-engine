package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.to2DDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toIntArray
import li.joye.yakuyomi.engine.AidokuResources.toStringList
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineLineBoxes.swift` (Stage S3refine).
 * Learned 65-feature projection-profile edge snapping of line boxes (`PipelineLineBoxes.json`)
 * on the <= 768 px [AidokuGrayRaster], preserving pre-refine geometry in [AidokuLine.measure].
 */
internal object AidokuLineBoxes {
    private const val FEATURE_COUNT = 65

    internal class Forest(
        val base: Double,
        val roots: IntArray,
        val feature: IntArray,
        val split: DoubleArray,
        val left: IntArray,
        val right: IntArray,
        val value: DoubleArray,
    ) {
        fun predict(rows: DoubleArray, offset: Int): Double {
            var z = base
            for (root in roots) {
                var node = root
                while (left[node] >= 0) {
                    node = if (rows[offset + feature[node]] <= split[node]) left[node] else right[node]
                }
                z += value[node]
            }
            return z
        }

        companion object {
            fun fromJson(json: JSONObject): Forest = Forest(
                base = json.getDouble("base"),
                roots = json.getJSONArray("roots").toIntArray(),
                feature = json.getJSONArray("feature").toIntArray(),
                split = json.getJSONArray("split").toDoubleArray(),
                left = json.getJSONArray("left").toIntArray(),
                right = json.getJSONArray("right").toIntArray(),
                value = json.getJSONArray("value").toDoubleArray(),
            )
        }
    }

    internal class Constants(
        val ext: Double,
        val thresholds: DoubleArray,
        val gaps: DoubleArray,
        val bins: Array<DoubleArray>,
        val inner: Array<DoubleArray>,
        val xext: Double,
        val tw: Double,
        val cgaps: DoubleArray,
        val cbins: Array<DoubleArray>,
        val cinner: Array<DoubleArray>,
        val minThickness: Double,
        val minSide: Double,
    )

    internal class LoadedModel(
        val constants: Constants,
        val classes: List<Set<Int>>,
        val along: Forest,
        val cross: Forest,
    )

    internal val sharedModel: LoadedModel? by lazy {
        val json = AidokuResources.readJsonObject("PipelineLineBoxes") ?: return@lazy null
        val c = json.getJSONObject("constants")
        val thresholds = c.getJSONArray("thresholds").toDoubleArray()
        if (thresholds.size != 2) return@lazy null
        val constants = Constants(
            ext = c.getDouble("ext"),
            thresholds = thresholds,
            gaps = c.getJSONArray("gaps").toDoubleArray(),
            bins = c.getJSONArray("bins").to2DDoubleArray(),
            inner = c.getJSONArray("inner").to2DDoubleArray(),
            xext = c.getDouble("xext"),
            tw = c.getDouble("tw"),
            cgaps = c.getJSONArray("cgaps").toDoubleArray(),
            cbins = c.getJSONArray("cbins").to2DDoubleArray(),
            cinner = c.getJSONArray("cinner").to2DDoubleArray(),
            minThickness = c.getDouble("minThickness"),
            minSide = c.getDouble("minSide"),
        )
        val charClasses = json.getJSONArray("charClasses").toStringList().map { str ->
            val set = HashSet<Int>(str.length * 2)
            var idx = 0
            while (idx < str.length) {
                val cp = str.codePointAt(idx)
                set.add(cp)
                idx += Character.charCount(cp)
            }
            set
        }
        LoadedModel(
            constants = constants,
            classes = charClasses,
            along = Forest.fromJson(json.getJSONObject("along")),
            cross = Forest.fromJson(json.getJSONObject("cross")),
        )
    }

    private class Box(val x0: Double, val y0: Double, val x1: Double, val y1: Double) {
        constructor(r: AidokuRect) : this(r.minX, r.minY, r.maxX, r.maxY)

        fun frame(vertical: Boolean): Box = if (vertical) this else Box(y0, x0, y1, x1)
    }

    private class RegionEntry(val kind: Int, val box: Box)

    private class PageContext(
        val lines: List<AidokuLine>,
        fragments: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        val width: Double,
        val height: Double,
    ) {
        val boxes: Array<Box> = Array(lines.size) { Box(lines[it].bounds) }
        val fragmentBoxes: Array<Box> = Array(fragments.size) { Box(fragments[it].bounds) }
        val regions: List<RegionEntry> = layout.mapNotNull { r ->
            when (r.kind) {
                AidokuLayoutKind.TEXT -> RegionEntry(1, Box(r.bounds))
                AidokuLayoutKind.BALLOON -> RegionEntry(2, Box(r.bounds))
                else -> null
            }
        }
    }

    private class Scratch {
        var crop = IntArray(0)
        var along0 = IntArray(0)
        var along1 = IntArray(0)
        var cross0 = IntArray(0)
        var cross1 = IntArray(0)
        var marginLeft = IntArray(0)
        var marginRight = IntArray(0)
    }

    private class Meta(
        val vertical: Boolean,
        val box: Box,
        val thickness: Double,
    )

    fun refine(
        lines: List<AidokuLine>,
        fragments: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        gray: AidokuGrayRaster?,
        pageWidth: Double,
        pageHeight: Double,
        loaded: LoadedModel? = sharedModel,
    ): List<AidokuLine> {
        if (loaded == null || gray == null || lines.isEmpty() ||
            gray.width <= 0 || gray.height <= 0 ||
            gray.pixels.size != gray.width * gray.height ||
            pageWidth <= 0.0 || pageHeight <= 0.0
        ) {
            return lines
        }
        val page = PageContext(lines, fragments, layout, pageWidth, pageHeight)
        val rows = DoubleArray(4 * FEATURE_COUNT)
        val offsets = DoubleArray(4)
        val scratch = Scratch()
        return List(lines.size) { i ->
            val meta = computeFeatures(i, page, gray, loaded, rows, scratch)
            for (side in 0 until 4) {
                val forest = if (side < 2) loaded.along else loaded.cross
                offsets[side] = forest.predict(rows, side * FEATURE_COUNT)
            }
            applyOffsets(lines[i], meta, offsets, loaded.constants.minSide)
        }
    }

    private fun nearest(x: Double): Int = floor(x + 0.5).toInt()

    private fun clampSlice(a: Int, b: Int, n: Int): Pair<Int, Int> {
        val lo = min(max(a, 0), n)
        return lo to min(max(b, lo), n)
    }

    private fun prefix(counts: IntArray, len: Int): IntArray {
        val sums = IntArray(len + 1)
        for (i in 0 until len) sums[i + 1] = sums[i] + counts[i]
        return sums
    }

    private fun charClass(cp: Int, classes: List<Set<Int>>): Int {
        for (k in classes.indices) {
            if (classes[k].contains(cp)) return k + 1
        }
        if (cp in 0x3040..0x30FF) return 7
        if (cp in 0x4E00..0x9FFF) return 8
        if (cp in 0x30..0x39 || cp in 0x41..0x5A || cp in 0x61..0x7A) return 9
        return 0
    }

    private fun codePointsOf(text: String): IntArray {
        val list = ArrayList<Int>(text.length)
        var idx = 0
        while (idx < text.length) {
            val cp = text.codePointAt(idx)
            list.add(cp)
            idx += Character.charCount(cp)
        }
        return list.toIntArray()
    }

    private fun computeFeatures(
        i: Int,
        page: PageContext,
        gray: AidokuGrayRaster,
        loaded: LoadedModel,
        rows: DoubleArray,
        scratch: Scratch,
    ): Meta {
        val c = loaded.constants
        val line = page.lines[i]
        val v = line.vertical
        val b = page.boxes[i].frame(v)
        val pw = if (v) page.width else page.height
        val ph = if (v) page.height else page.width
        val x0 = b.x0
        val y0 = b.y0
        val x1 = b.x1
        val y1 = b.y1
        val th = max(x1 - x0, c.minThickness)
        val length = max(y1 - y0, 1.0)
        val scalars = codePointsOf(line.text)
        val count = scalars.size
        val cyc = 0.5 * (y0 + y1)
        val cxc = 0.5 * (x0 + x1)

        var bestArea = Double.POSITIVE_INFINITY
        var bestBox: Box? = null
        var bestKind = 0
        for (region in page.regions) {
            val r = region.box.frame(v)
            if (cxc < r.x0 || cxc > r.x1 || cyc < r.y0 || cyc > r.y1) continue
            val area = (r.x1 - r.x0) * (r.y1 - r.y0)
            if (bestBox == null || area < bestArea) {
                bestArea = area
                bestBox = r
                bestKind = region.kind
            }
        }

        val gaps = doubleArrayOf(3.0, 3.0, 3.0, 3.0)
        fun observeNeighbour(o: Box) {
            if (min(x1, o.x1) - max(x0, o.x0) >= 0.5 * min(th, o.x1 - o.x0)) {
                if (o.y1 <= y0 + 0.2 * th && o.y0 < y0) gaps[0] = min(gaps[0], (y0 - o.y1) / th)
                if (o.y0 >= y1 - 0.2 * th && o.y1 > y1) gaps[1] = min(gaps[1], (o.y0 - y1) / th)
            }
            if (min(y1, o.y1) - max(y0, o.y0) >= 0.3 * min(length, o.y1 - o.y0)) {
                if (o.x1 <= x0 + 0.3 * th && o.x0 < x0) gaps[2] = min(gaps[2], (x0 - o.x1) / th)
                if (o.x0 >= x1 - 0.3 * th && o.x1 > x1) gaps[3] = min(gaps[3], (o.x0 - x1) / th)
            }
        }

        for (j in page.boxes.indices) {
            if (j != i) observeNeighbour(page.boxes[j].frame(v))
        }
        val reach = doubleArrayOf(-1.0, -1.0, -1.0, -1.0)
        var fragmentCount = 0
        for (frag in page.fragmentBoxes) {
            val o = frag.frame(v)
            observeNeighbour(o)
            val ov = min(x1, o.x1) - max(x0, o.x0)
            val ova = min(y1, o.y1) - max(y0, o.y0)
            if (ov < 0.5 * min(th, o.x1 - o.x0) || ova < -0.3 * th) continue
            fragmentCount++
            reach[0] = max(reach[0], (y0 - o.y0) / th)
            reach[1] = max(reach[1], (o.y1 - y1) / th)
            reach[2] = max(reach[2], (x0 - o.x0) / th)
            reach[3] = max(reach[3], (o.x1 - x1) / th)
        }

        var skew = 0.0
        if (line.polygon.size == 4) {
            val px = DoubleArray(4) { idx -> if (v) line.polygon[idx].x.toDouble() else line.polygon[idx].y.toDouble() }
            val py = DoubleArray(4) { idx -> if (v) line.polygon[idx].y.toDouble() else line.polygon[idx].x.toDouble() }
            val order = arrayOf(0, 1, 2, 3)
            order.sortWith { a, bIdx ->
                if (py[a] != py[bIdx]) py[a].compareTo(py[bIdx]) else a.compareTo(bIdx)
            }
            skew = (0.5 * (px[order[2]] + px[order[3]]) - 0.5 * (px[order[0]] + px[order[1]])) / th
        }

        val gw = gray.width
        val gh = gray.height
        val sa = if (v) gh.toDouble() / page.height else gw.toDouble() / page.width
        val sc = if (v) gw.toDouble() / page.width else gh.toDouble() / page.height
        val ha = if (v) gh else gw
        val wc = if (v) gw else gh
        val tr = th * sc
        val ry0 = y0 * sa
        val ry1 = y1 * sa
        val rx0 = x0 * sc
        val rx1 = x1 * sc
        val ex = (c.ext * tr).toInt() + 1
        val cx = (c.xext * tr).toInt() + 1
        val capY0 = max(0.0, ry0 - ex.toDouble()).toInt()
        val capY1 = min(ha.toDouble(), ry1 + ex.toDouble()).toInt()
        val capX0 = max(0.0, rx0 - cx.toDouble()).toInt()
        val capX1 = min(wc.toDouble(), rx1 + cx.toDouble()).toInt()
        val ch = max(0, capY1 - capY0)
        val cw = max(0, capX1 - capX0)
        val cropNeed = ch * cw
        if (scratch.crop.size < cropNeed) scratch.crop = IntArray(cropNeed)
        val pixels = gray.pixels
        for (a in 0 until ch) {
            val rowOff = a * cw
            for (k in 0 until cw) {
                val gIdx = if (v) (capY0 + a) * gw + (capX0 + k) else (capX0 + k) * gw + (capY0 + a)
                scratch.crop[rowOff + k] = pixels[gIdx].toInt() and 0xFF
            }
        }

        val iy0 = nearest(ry0) - capY0
        val iy1 = nearest(ry1) - capY0
        val ix0 = nearest(rx0) - capX0
        val ix1 = nearest(rx1) - capX0
        var bx0 = max(0, (rx0 + 0.1 * tr).toInt() - capX0)
        var bx1 = min(cw, (rx1 - 0.1 * tr).toInt() - capX0)
        if (bx1 <= bx0) {
            bx0 = max(0, ix0)
            bx1 = min(cw, ix1 + 1)
        }

        val (r0, r1) = clampSlice(iy0, max(iy0 + 1, iy1), ch)
        val (c0, c1) = clampSlice(ix0, max(ix0 + 1, ix1), cw)
        var background = 255.0
        if (r1 > r0 && c1 > c0) {
            val histogram = IntArray(256)
            for (a in r0 until r1) {
                val rowOff = a * cw
                for (k in c0 until c1) histogram[scratch.crop[rowOff + k]]++
            }
            val m = (r1 - r0) * (c1 - c0)
            fun valueAtRank(rank: Int): Int {
                var seen = 0
                for (g in 0 until 256) {
                    seen += histogram[g]
                    if (seen > rank) return g
                }
                return 255
            }
            background = 0.5 * (valueAtRank((m - 1) / 2) + valueAtRank(m / 2)).toDouble()
        }

        val (b0, b1) = clampSlice(bx0, bx1, cw)
        val (ys0, ys1) = clampSlice(max(0, iy0), max(iy0 + 1, iy1), ch)
        val ml = clampSlice(max(0, ix0 - (0.4 * tr).toInt()), max(0, ix0 - (0.1 * tr).toInt()), cw)
        val mr = clampSlice(min(cw, ix1 + (0.1 * tr).toInt()), min(cw, ix1 + (0.4 * tr).toInt()), cw)

        if (scratch.along0.size < ch) {
            scratch.along0 = IntArray(ch)
            scratch.along1 = IntArray(ch)
            scratch.marginLeft = IntArray(ch)
            scratch.marginRight = IntArray(ch)
        } else {
            scratch.along0.fill(0, 0, ch)
            scratch.along1.fill(0, 0, ch)
            scratch.marginLeft.fill(0, 0, ch)
            scratch.marginRight.fill(0, 0, ch)
        }
        if (scratch.cross0.size < cw) {
            scratch.cross0 = IntArray(cw)
            scratch.cross1 = IntArray(cw)
        } else {
            scratch.cross0.fill(0, 0, cw)
            scratch.cross1.fill(0, 0, cw)
        }

        val t0 = c.thresholds[0]
        val t1 = c.thresholds[1]
        for (a in 0 until ch) {
            val inRows = a in ys0 until ys1
            val rowOff = a * cw
            for (k in 0 until cw) {
                val dev = abs(scratch.crop[rowOff + k].toDouble() - background)
                if (dev <= t0 && dev <= t1) continue
                val inBand = k in b0 until b1
                if (dev > t0) {
                    if (inBand) scratch.along0[a]++
                    if (inRows) scratch.cross0[k]++
                }
                if (dev > t1) {
                    if (inBand) scratch.along1[a]++
                    if (inRows) scratch.cross1[k]++
                    if (k in ml.first until ml.second) scratch.marginLeft[a]++
                    if (k in mr.first until mr.second) scratch.marginRight[a]++
                }
            }
        }

        val alongSums0 = prefix(scratch.along0, ch)
        val alongSums1 = prefix(scratch.along1, ch)
        val crossSums0 = prefix(scratch.cross0, cw)
        val crossSums1 = prefix(scratch.cross1, cw)
        val leftSums = prefix(scratch.marginLeft, ch)
        val rightSums = prefix(scratch.marginRight, ch)

        fun window(rawA: Int, rawB: Int): Pair<Double, Double> {
            val a = max(0, rawA)
            val bVal = min(ch, rawB)
            if (bVal <= a) return -1.0 to -1.0
            val inBand = if (b1 > b0) {
                (alongSums1[bVal] - alongSums1[a]).toDouble() / ((bVal - a) * (b1 - b0)).toDouble()
            } else {
                0.0
            }
            var sideVal = -1.0
            if (ml.second > ml.first) {
                sideVal = max(
                    sideVal,
                    (leftSums[bVal] - leftSums[a]).toDouble() / ((bVal - a) * (ml.second - ml.first)).toDouble(),
                )
            }
            if (mr.second > mr.first) {
                sideVal = max(
                    sideVal,
                    (rightSums[bVal] - rightSums[a]).toDouble() / ((bVal - a) * (mr.second - mr.first)).toDouble(),
                )
            }
            return inBand to sideVal
        }

        val ref = window(ys0, ys1)
        val continuation = Array(2) { side ->
            val e = if (side == 0) iy0 else iy1
            val d = if (side == 0) -1 else 1
            val w0 = run {
                val lo = e
                val hi = e + d * (0.5 * tr).toInt()
                window(min(lo, hi), max(lo, hi))
            }
            val w1 = run {
                val lo = e + d * (0.5 * tr).toInt()
                val hi = e + d * (1.0 * tr).toInt()
                window(min(lo, hi), max(lo, hi))
            }
            doubleArrayOf(ref.first, ref.second, w0.first, w0.second, w1.first, w1.second)
        }

        val general = doubleArrayOf(
            th,
            length / th,
            count.toDouble(),
            (length / th) / max(count, 1).toDouble(),
            background,
            if (v) 1.0 else 0.0,
            bestKind.toDouble(),
            line.confidence.toDouble(),
            line.detectionScore.toDouble(),
            skew,
            abs(skew),
        )

        val f = ArrayList<Double>(FEATURE_COUNT)
        for (side in 0 until 4) {
            f.clear()
            for (g in general) f.add(g)
            for (k in 0 until 4) f.add(if (side == k) 1.0 else 0.0)
            val cls = when {
                side >= 2 -> -2
                count == 0 -> -1
                side == 0 -> charClass(scalars[0], loaded.classes)
                else -> charClass(scalars[count - 1], loaded.classes)
            }
            for (k in -1..9) f.add(if (cls == k) 1.0 else 0.0)
            val regionDist = if (bestBox != null) {
                val dist = when (side) {
                    0 -> y0 - bestBox.y0
                    1 -> bestBox.y1 - y1
                    2 -> x0 - bestBox.x0
                    else -> bestBox.x1 - x1
                }
                dist / th
            } else {
                9.0
            }
            f.add(regionDist)
            f.add(gaps[side])
            val pageDist = when (side) {
                0 -> y0
                1 -> ph - y1
                2 -> x0
                else -> pw - x1
            }
            f.add(pageDist / th)
            f.add(reach[side])
            f.add(fragmentCount.toDouble())

            if (side < 2) {
                val e = if (side == 0) iy0 else iy1 - 1
                val d = if (side == 0) -1 else 1
                appendEdgeFeatures(
                    counts = scratch.along0,
                    countLen = ch,
                    sums = alongSums0,
                    n = b1 - b0,
                    e = e,
                    d = d,
                    th = tr,
                    gaps = c.gaps,
                    bins = c.bins,
                    inner = c.inner,
                    limitIn = (0.5 * tr).toInt(),
                    limitOut = ex,
                    tw = c.tw,
                    into = f,
                )
                appendEdgeFeatures(
                    counts = scratch.along1,
                    countLen = ch,
                    sums = alongSums1,
                    n = b1 - b0,
                    e = e,
                    d = d,
                    th = tr,
                    gaps = c.gaps,
                    bins = c.bins,
                    inner = c.inner,
                    limitIn = (0.5 * tr).toInt(),
                    limitOut = ex,
                    tw = c.tw,
                    into = f,
                )
            } else {
                val e = if (side == 2) ix0 else ix1 - 1
                val d = if (side == 2) -1 else 1
                appendEdgeFeatures(
                    counts = scratch.cross0,
                    countLen = cw,
                    sums = crossSums0,
                    n = ys1 - ys0,
                    e = e,
                    d = d,
                    th = tr,
                    gaps = c.cgaps,
                    bins = c.cbins,
                    inner = c.cinner,
                    limitIn = (0.3 * tr).toInt(),
                    limitOut = cx,
                    tw = c.tw,
                    into = f,
                )
                appendEdgeFeatures(
                    counts = scratch.cross1,
                    countLen = cw,
                    sums = crossSums1,
                    n = ys1 - ys0,
                    e = e,
                    d = d,
                    th = tr,
                    gaps = c.cgaps,
                    bins = c.cbins,
                    inner = c.cinner,
                    limitIn = (0.3 * tr).toInt(),
                    limitOut = cx,
                    tw = c.tw,
                    into = f,
                )
            }

            if (side < 2) {
                for (cv in continuation[side]) f.add(cv)
            } else {
                repeat(6) { f.add(0.0) }
            }
            check(f.size == FEATURE_COUNT) { "Expected $FEATURE_COUNT line-box features, got ${f.size}" }
            val baseOff = side * FEATURE_COUNT
            for (k in 0 until FEATURE_COUNT) rows[baseOff + k] = f[k]
        }

        return Meta(vertical = v, box = b, thickness = th)
    }

    private fun appendEdgeFeatures(
        counts: IntArray,
        countLen: Int,
        sums: IntArray,
        n: Int,
        e: Int,
        d: Int,
        th: Double,
        gaps: DoubleArray,
        bins: Array<DoubleArray>,
        inner: Array<DoubleArray>,
        limitIn: Int,
        limitOut: Int,
        tw: Double,
        into: MutableList<Double>,
    ) {
        fun ink(idx: Int): Boolean = n > 0 && counts[idx].toDouble() / n.toDouble() > 0.02
        fun fraction(rawA: Int, rawB: Int): Double? {
            val a = max(0, rawA)
            val b = min(countLen, rawB)
            if (b <= a || n <= 0) return null
            return (sums[b] - sums[a]).toDouble() / ((b - a) * n).toDouble()
        }

        var gap = 0
        var i = e
        while (i in 0 until countLen && !ink(i) && gap < limitIn) {
            gap++
            i -= d
        }
        into.add(gap.toDouble() / th)
        val start = min(max(i, 0), max(0, countLen - 1))
        for (tolerance in gaps) {
            val allowed = (tolerance * th).toInt()
            var last = start
            var blank = 0
            var j = start + d
            while (j in 0 until countLen && abs(j - start) <= limitOut) {
                if (ink(j)) {
                    last = j
                    blank = 0
                } else {
                    blank++
                    if (blank > allowed) break
                }
                j += d
            }
            into.add(((last - e) * d).toDouble() / th)
        }
        for (bin in bins) {
            val lo = e + d * ((bin[0] * th).toInt() + 1)
            val hi = e + d * ((bin[1] * th).toInt() + 1)
            into.add(fraction(min(lo, hi), max(lo, hi)) ?: -1.0)
        }
        for (bin in inner) {
            val lo = e - d * (bin[0] * th).toInt()
            val hi = e - d * (bin[1] * th).toInt()
            val k = if (d > 0) 1 else 0
            into.add(fraction(min(lo, hi) + k, max(lo, hi) + k) ?: -1.0)
        }
        val w = max(2, (tw * th).toInt())
        var best = -1.0
        var bestOffset = 0.0
        var first: Double? = null
        val earliest = -((limitIn + 1) / 2)
        for (k in -limitIn..limitOut) {
            val idx = e + d * k
            val inside = (if (d > 0) fraction(idx - w + 1, idx + 1) else fraction(idx, idx + w)) ?: 0.0
            val outside = (if (d > 0) fraction(idx + 1, idx + 1 + w) else fraction(idx - w, idx)) ?: 0.0
            val step = inside - outside
            if (step > best) {
                best = step
                bestOffset = k.toDouble() / th
            }
            if (first == null && inside > 0.05 && outside < 0.01 && k >= earliest) {
                first = k.toDouble() / th
            }
        }
        into.add(bestOffset)
        into.add(best)
        into.add(first ?: (limitOut.toDouble() / th))
    }

    private fun applyOffsets(
        line: AidokuLine,
        meta: Meta,
        offsets: DoubleArray,
        minSide: Double,
    ): AidokuLine {
        val b = meta.box
        val th = meta.thickness
        val framed = Box(
            x0 = b.x0 - offsets[2] * th,
            y0 = b.y0 - offsets[0] * th,
            x1 = b.x1 + offsets[3] * th,
            y1 = b.y1 + offsets[1] * th,
        )
        if (framed.y1 - framed.y0 < minSide || framed.x1 - framed.x0 < minSide) {
            return line
        }
        val n = framed.frame(meta.vertical)
        val old = Box(line.bounds)
        val newBounds = AidokuRect(n.x0, n.y0, n.x1, n.y1)
        val newPolygon = if (line.polygon.size >= 4) {
            val sx = (n.x1 - n.x0) / max(old.x1 - old.x0, 1e-6)
            val sy = (n.y1 - n.y0) / max(old.y1 - old.y0, 1e-6)
            line.polygon.map { pt ->
                Pt(
                    (n.x0 + (pt.x.toDouble() - old.x0) * sx).toFloat(),
                    (n.y0 + (pt.y.toDouble() - old.y0) * sy).toFloat(),
                )
            }
        } else {
            line.polygon
        }
        return line.copy(
            measure = line.measure ?: line.polygon,
            bounds = newBounds,
            polygon = newPolygon,
        )
    }
}
