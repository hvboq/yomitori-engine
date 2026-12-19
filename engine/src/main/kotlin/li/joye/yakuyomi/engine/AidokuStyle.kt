package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import kotlin.math.abs
import kotlin.math.cbrt
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

/**
 * Port of Aidoku V2 Stage S8 (`PipelineStyle.swift`):
 * - `AidokuSimpleFont` geometric size estimator with grouping
 * - `AidokuStyleEstimator` k-means fill clustering, flood exterior, Felzenszwalb exact EDT,
 *   ring outline profile, CIE Lab density-peak ranker, outline width model, bold ridge detector
 * - `AidokuStyleConsistency` complete-linkage page style unification
 * - `AidokuStyle.estimate` orchestrating S8 (plus S8/S9 `AidokuRotation.angle`)
 */
internal object AidokuStyle {
    fun estimate(
        rgbSource: AidokuRgbSource,
        blocks: List<AidokuBlock>,
        computeRotation: Boolean = true,
        checkActive: () -> Unit = {},
    ): List<AidokuBlock> {
        if (blocks.isEmpty()) return blocks
        val sizing = blocks.map { it.sizingGeometry() }
        val (fonts, groups) = AidokuSimpleFont.estimateWithGroups(sizing)
        val analyses = Array<AidokuStyleEstimator.BlockAnalysis?>(blocks.size) { index ->
            checkActive()
            AidokuStyleEstimator.analyze(rgbSource, blocks[index], fonts[index])
        }
        val rawStyles = AidokuStyleEstimator.decide(analyses, fonts, checkActive)
        val styles = AidokuStyleConsistency.unify(
            rawStyles,
            blocks.map { it.sourceText.codePointCount(0, it.sourceText.length) },
        )
        val measured = BooleanArray(blocks.size) { analyses[it] != null }
        for (i in analyses.indices) analyses[i] = null

        val layoutFonts = AidokuFontCorrection.corrected(
            blocks = sizing,
            fonts = fonts,
            groups = groups,
            rgbSource = rgbSource,
            checkActive = checkActive,
        )
        val bold = BooleanArray(blocks.size)
        for (i in blocks.indices) {
            if (!measured[i]) continue
            checkActive()
            val m = AidokuStyleEstimator.boldMeasure(rgbSource, blocks[i], layoutFonts[i], styles[i].textColor)
            bold[i] = m?.let(AidokuStyleParameters::isBold) ?: false
        }
        return blocks.mapIndexed { i, block ->
            block.copy(
                style = styles[i].copy(fontPixels = layoutFonts[i], bold = bold[i]),
                rotation = if (computeRotation) AidokuRotation.angle(block).takeIf { it != 0.0 } else block.rotation,
            )
        }
    }
}

internal object AidokuSimpleFont {
    const val SCALE = 0.43853239073260936
    const val BIAS = 4.094089327930639
    const val MEMBER_SHORT_SCALE = 0.4140206805546956
    const val BODY_RATIO_WEIGHT = 0.8212525806130213
    const val MAXIMUM_LOG_DISTANCE = 0.9705176286667344
    const val GROUPED_SIZE_SCALE = 1.0252379527066393

    fun estimate(blocks: List<AidokuBlock>): DoubleArray = estimateWithGroups(blocks).first

    fun estimateWithGroups(blocks: List<AidokuBlock>): Pair<DoubleArray, IntArray> {
        val groupOf = IntArray(blocks.size) { it }
        if (blocks.isEmpty()) return DoubleArray(0) to groupOf
        val values = DoubleArray(blocks.size)
        val members = DoubleArray(blocks.size)
        val weights = DoubleArray(blocks.size)
        for (i in blocks.indices) {
            val block = blocks[i]
            val width = block.bounds.width
            val height = block.bounds.height
            val count = max(1, block.sourceText.codePointCount(0, block.sourceText.length))
            weights[i] = count.toDouble()
            val prior = if (width.isFinite() && height.isFinite()) {
                max(8.0, min(min(width, height), sqrt(width * height / count.toDouble())))
            } else {
                8.0
            }
            val member = memberShortMedian(block.lines.map { it.polygon }) ?: prior
            members[i] = member
            values[i] = max(1.0, SCALE * prior + MEMBER_SHORT_SCALE * member + BIAS)
        }
        val order = blocks.indices.sortedWith { a, b ->
            when {
                weights[a] != weights[b] -> weights[b].compareTo(weights[a])
                values[a] != values[b] -> values[a].compareTo(values[b])
                members[a] != members[b] -> members[a].compareTo(members[b])
                else -> a.compareTo(b)
            }
        }
        val groups = ArrayList<ArrayList<Int>>()
        for (index in order) {
            val match = groups.firstOrNull { group ->
                group.all { other ->
                    abs(ln(values[index] / values[other])) +
                        BODY_RATIO_WEIGHT * abs(ln(members[index] / members[other])) <= MAXIMUM_LOG_DISTANCE
                }
            }
            if (match != null) {
                match.add(index)
            } else {
                groups.add(arrayListOf(index))
            }
        }
        val result = DoubleArray(blocks.size)
        for ((id, group) in groups.withIndex()) {
            val med = weightedMedian(group.map { values[it] to weights[it] }) * GROUPED_SIZE_SCALE
            for (index in group) {
                result[index] = med
                groupOf[index] = id
            }
        }
        return result to groupOf
    }

    /** Tie-averaging weighted median (distinct from `AidokuFontCorrection.weightedMedian`). */
    fun weightedMedian(items: List<Pair<Double, Double>>): Double {
        if (items.isEmpty()) return 0.0
        val sorted = items.sortedBy { it.first }
        val half = sorted.sumOf { it.second } * 0.5
        var cumulative = 0.0
        for (i in sorted.indices) {
            val item = sorted[i]
            cumulative += item.second
            if (cumulative == half && i + 1 < sorted.size) {
                return 0.5 * (item.first + sorted[i + 1].first)
            }
            if (cumulative > half) return item.first
        }
        return sorted.last().first
    }

    fun memberShortMedian(polygons: List<List<Pt>>): Double? {
        val boxes = polygons.filter { it.size in 3..256 }.mapNotNull { minimumAreaBox(it) }
        if (boxes.isEmpty()) return null
        return AidokuFontCorrection.weightedMedian(boxes)
    }

    private fun convexHull(points: List<Pt>): List<Pair<Double, Double>> {
        val sorted = points.map { it.x.toDouble() to it.y.toDouble() }
            .distinct()
            .sortedWith { a, b ->
                val cmp = a.first.compareTo(b.first)
                if (cmp != 0) cmp else a.second.compareTo(b.second)
            }
        if (sorted.size <= 2) return sorted
        fun cross(o: Pair<Double, Double>, a: Pair<Double, Double>, b: Pair<Double, Double>): Double =
            (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first)
        val lower = ArrayList<Pair<Double, Double>>(sorted.size)
        for (p in sorted) {
            while (lower.size >= 2 && cross(lower[lower.size - 2], lower[lower.size - 1], p) <= 0.0) {
                lower.removeAt(lower.size - 1)
            }
            lower.add(p)
        }
        val upper = ArrayList<Pair<Double, Double>>(sorted.size)
        for (i in sorted.size - 1 downTo 0) {
            val p = sorted[i]
            while (upper.size >= 2 && cross(upper[upper.size - 2], upper[upper.size - 1], p) <= 0.0) {
                upper.removeAt(upper.size - 1)
            }
            upper.add(p)
        }
        lower.removeAt(lower.size - 1)
        upper.removeAt(upper.size - 1)
        lower.addAll(upper)
        return lower
    }

    private fun minimumAreaBox(polygon: List<Pt>): Pair<Double, Double>? {
        val hull = convexHull(polygon)
        if (hull.size < 3) return null
        var bestShort = 0.0
        var bestArea = Double.POSITIVE_INFINITY
        for (i in hull.indices) {
            val a = hull[i]
            val b = hull[(i + 1) % hull.size]
            val dx = b.first - a.first
            val dy = b.second - a.second
            val length = sqrt(dx * dx + dy * dy)
            if (length <= 1e-9) continue
            val ux = dx / length
            val uy = dy / length
            var minX = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY
            for (p in hull) {
                val x = p.first - a.first
                val y = p.second - a.second
                val u = x * ux + y * uy
                val v = -x * uy + y * ux
                if (u < minX) minX = u
                if (u > maxX) maxX = u
                if (v < minY) minY = v
                if (v > maxY) maxY = v
            }
            val w = maxX - minX
            val h = maxY - minY
            if (w <= 1e-9 || h <= 1e-9) continue
            val area = w * h
            if (area < bestArea - 1e-9) {
                bestArea = area
                bestShort = min(w, h)
            }
        }
        return if (bestArea.isFinite()) bestShort to bestArea else null
    }
}

internal class AidokuStyleFeatures(
    val font: Double,
    val scale: Double = 1.0,
    var ringBackground: DoubleArray = doubleArrayOf(255.0, 255.0, 255.0),
    var clusters: Array<Cluster> = emptyArray(),
    val profiles: HashMap<Int, Array<Ring?>> = HashMap(),
    var modes: List<Mode> = emptyList(),
) {
    class Cluster(
        var count: Int = 0,
        var inLines: Double = 0.0,
        var inRing: Double = 0.0,
        var exterior: Double = 0.0,
        var core: DoubleArray = doubleArrayOf(0.0, 0.0, 0.0),
        var coreCount: Int = 0,
        var strokeWidth: Double = 0.0,
        var exteriorDistance: Double = 0.0,
        var neighbourPurity: Double = 0.0,
        var shellExterior: Double = 0.0,
        var enclosed: Boolean = false,
        var interior: Boolean = false,
        var neighbours: DoubleArray = DoubleArray(0),
    ) {
        val valid: Boolean get() = count >= 4
    }

    class Ring(val distance: Double, val median: DoubleArray, val mad: Double)
    class Mode(val rgb: DoubleArray, val share: Double)
}

internal class AidokuOutlineWidthModel(
    val grid: DoubleArray,
    val tie: Double,
    val hit: AidokuLgbForest,
    val centre: AidokuLgbForest,
) {
    fun width(ring: Double, font: Double, line: Double): Double {
        if (grid.isEmpty()) return line
        val p = DoubleArray(grid.size)
        var top = Double.NEGATIVE_INFINITY
        for (i in grid.indices) {
            val c = grid[i]
            val z = hit.sum(doubleArrayOf(ring, font, c, c / font, c - line))
            val prob = 1.0 / (1.0 + exp(-z))
            p[i] = prob
            if (prob > top) top = prob
        }
        val target = centre.sum(doubleArrayOf(ring, font))
        var best = 0
        var gap = Double.POSITIVE_INFINITY
        for (i in grid.indices) {
            if (p[i] >= top - tie) {
                val g = abs(grid[i] - target)
                if (g < gap) {
                    best = i
                    gap = g
                }
            }
        }
        return grid[best]
    }

    companion object {
        val sharedModel: AidokuOutlineWidthModel? by lazy {
            val json = AidokuResources.readJsonObject("PipelineOutlineWidth") ?: return@lazy null
            val grid = json.getJSONArray("grid").toDoubleArray()
            if (grid.isEmpty()) return@lazy null
            val hit = AidokuLgbForest(AidokuResources.parseLgbTrees(json.getJSONArray("hit")))
            val centre = AidokuLgbForest(AidokuResources.parseLgbTrees(json.getJSONArray("centre")))
            AidokuOutlineWidthModel(grid, json.getDouble("tie"), hit, centre)
        }
    }
}

internal class AidokuFillPeakRanker(
    val features: Int,
    val forest: AidokuLgbForest,
) {
    fun score(x: DoubleArray): Double = forest.sum(x)

    companion object {
        const val FEATURE_COUNT = 26
        val sharedModel: AidokuFillPeakRanker? by lazy {
            val json = AidokuResources.readJsonObject("PipelineFillPeaks") ?: return@lazy null
            val features = json.getInt("features")
            if (features != FEATURE_COUNT) return@lazy null
            val trees = AidokuResources.parseLgbTrees(json.getJSONArray("trees"))
            AidokuFillPeakRanker(features, AidokuLgbForest(trees))
        }
    }
}

internal object AidokuStyleEstimator {
    const val CLUSTER_COUNT = 5
    const val INTERIOR_CLUSTER_COUNT = 3
    const val MAXIMUM_PIXELS = 90_000
    const val MAXIMUM_SAMPLES = 4_000
    const val ENCLOSED_EXTERIOR_MINIMUM = 0.3
    const val MAXIMUM_DISTANCE_HISTOGRAM = 1 shl 16
    const val PEAK_BIN = 6.0
    const val PEAK_MINIMUM_SHARE = 0.01
    const val PEAK_COUNT = 8
    const val PEAK_SAMPLES = 20_000
    const val COLOUR_NORM = 441.6729559300637
    const val BOLD_MAXIMUM_PIXELS = 2_000_000

    private const val LABEL_MEMBER: Byte = 1
    private const val LABEL_OUTSIDE: Byte = 2
    private const val LABEL_MARKED: Byte = 4

    val linearTable: DoubleArray = DoubleArray(256) { linear(it.toDouble()) }

    class BoldMeasure(val ridge: Double, val cover: Double)

    class Crop(
        val width: Int,
        val height: Int,
        val rgb: ByteArray,
        var lines: BooleanArray,
        var lineDistance2: IntArray = IntArray(0),
        var ring: BooleanArray = BooleanArray(0),
        var assignment: ByteArray = ByteArray(0),
        var interiorAssignment: ByteArray = ByteArray(0),
        var exteriorOwn: BooleanArray = BooleanArray(0),
        var exteriorDistance2: IntArray = IntArray(0),
    )

    class BlockAnalysis(val features: AidokuStyleFeatures, val crop: Crop) {
        fun profile(cluster: Int): Array<AidokuStyleFeatures.Ring?> {
            features.profiles[cluster]?.let { return it }
            val rings = ringProfile(crop, cluster, features.scale, features.font)
            features.profiles[cluster] = rings
            return rings
        }
    }

    private class OutlineObservation(
        val features: DoubleArray,
        val colour: DoubleArray,
        val ringWidth: Double,
    )

    private class CandidateContext(f: AidokuStyleFeatures) {
        val ids: IntArray
        val pool: IntArray
        val maxDistance: Double
        val background: Int?
        val luminances: DoubleArray

        init {
            val cl = f.clusters
            val idList = ArrayList<Int>(cl.size)
            val bigList = ArrayList<Int>(cl.size)
            for (i in cl.indices) {
                if (cl[i].valid) {
                    idList.add(i)
                    if (cl[i].inLines >= 0.08) bigList.add(i)
                }
            }
            ids = idList.toIntArray()
            pool = if (bigList.isEmpty()) ids else bigList.toIntArray()
            var maxD = 0.0
            for (i in pool) if (cl[i].exteriorDistance > maxD) maxD = cl[i].exteriorDistance
            maxDistance = maxD
            var bgIdx: Int? = null
            var bgShare = Double.NEGATIVE_INFINITY
            for (i in ids) {
                if (i < CLUSTER_COUNT && cl[i].inRing > bgShare) {
                    bgShare = cl[i].inRing
                    bgIdx = i
                }
            }
            background = bgIdx
            luminances = DoubleArray(cl.size) { luminance(cl[it].core) }
        }
    }

    private class Labels(val width: Int, val height: Int) {
        val stride: Int = width + 4
        val base: ByteArray = ByteArray(stride * (height + 4)) { LABEL_OUTSIDE }
        val shell: IntArray = IntArray(max(1, width * height))

        init {
            for (y in 0 until height) {
                val off = (y + 2) * stride + 2
                for (x in 0 until width) base[off + x] = 0
            }
        }

        fun indexOf(i: Int): Int = (i / width + 2) * stride + (i % width) + 2
    }

    fun analyze(rgbSource: AidokuRgbSource, block: AidokuBlock, font: Double): BlockAnalysis? {
        val made = makeCrop(rgbSource, block, font, MAXIMUM_PIXELS) ?: return null
        val crop = made.first
        val s = made.second
        val f = AidokuStyleFeatures(font = font, scale = s)
        val n = crop.width * crop.height
        val lineCount = countTrue(crop.lines)
        if (lineCount < 16) return null

        crop.lineDistance2 = squaredDistance(crop.lines, crop.width, crop.height)
        val ringRadius = max(2.0, 0.2 * font * s)
        val ringRadius2 = ringRadius * ringRadius
        crop.ring = BooleanArray(n) { crop.lineDistance2[it].toDouble() > ringRadius2 }
        if (countTrue(crop.ring) < 16) {
            crop.ring = BooleanArray(n) { !crop.lines[it] }
        }

        val centres = kMeans(crop, CLUSTER_COUNT, crop.lines)
        crop.assignment = assign(crop, centres)

        val k = CLUSTER_COUNT
        val inLines = IntArray(k)
        val inRing = IntArray(k)
        var ringCount = 0
        val ringHist = IntArray(768)
        for (i in 0 until n) {
            val a = crop.assignment[i].toInt() and 0xFF
            if (crop.lines[i]) inLines[a]++
            if (crop.ring[i]) {
                inRing[a]++
                ringCount++
                ringHist[crop.rgb[i * 3].toInt() and 0xFF]++
                ringHist[256 + (crop.rgb[i * 3 + 1].toInt() and 0xFF)]++
                ringHist[512 + (crop.rgb[i * 3 + 2].toInt() and 0xFF)]++
            }
        }
        f.ringBackground = if (ringCount == 0) {
            doubleArrayOf(255.0, 255.0, 255.0)
        } else {
            channelMedians(ringHist, ringCount)
        }
        floodExterior(crop)
        if (!crop.exteriorOwn.any { it }) return null

        val labels = Labels(crop.width, crop.height)
        crop.exteriorDistance2 = squaredDistance(crop.exteriorOwn, crop.width, crop.height)

        val plain = Array(k) { ArrayList<Int>() }
        for (i in 0 until n) {
            if (crop.lineDistance2[i] <= 4) {
                plain[crop.assignment[i].toInt() and 0xFF].add(i)
            }
        }
        val clusters = ArrayList<AidokuStyleFeatures.Cluster>(2 * k + INTERIOR_CLUSTER_COUNT)
        for (j in 0 until k) {
            val c = AidokuStyleFeatures.Cluster(
                inLines = inLines[j].toDouble() / lineCount.toDouble(),
                inRing = inRing[j].toDouble() / max(1, ringCount).toDouble(),
            )
            measureCluster(crop, plain[j], labels, s, c)
            clusters.add(c)
        }

        fun measureExtra(members: List<Int>, c: AidokuStyleFeatures.Cluster) {
            var inside = 0
            for (i in members) if (crop.lines[i]) inside++
            c.inLines = inside.toDouble() / lineCount.toDouble()
            measureCluster(crop, members, labels, s, c)
            if (c.count < 16) c.count = 0
        }

        for (j in 0 until k) {
            val c = AidokuStyleFeatures.Cluster(enclosed = true)
            if (clusters[j].valid && clusters[j].exterior >= ENCLOSED_EXTERIOR_MINIMUM) {
                val enclosed = plain[j].filter { !crop.exteriorOwn[it] }
                measureExtra(enclosed, c)
            }
            plain[j].clear()
            clusters.add(c)
        }

        val interior = BooleanArray(n)
        var interiorCount = 0
        for (i in 0 until n) {
            if (crop.lines[i] && !crop.exteriorOwn[i]) {
                interior[i] = true
                interiorCount++
            }
        }
        val interiorAssignment = ByteArray(n) { 0xFF.toByte() }
        val interiorMembers = Array(INTERIOR_CLUSTER_COUNT) { ArrayList<Int>() }
        if (interiorCount >= 16) {
            val iCentres = kMeans(crop, INTERIOR_CLUSTER_COUNT, interior)
            val flat = FloatArray(INTERIOR_CLUSTER_COUNT * 3)
            for (ci in 0 until INTERIOR_CLUSTER_COUNT) {
                flat[ci * 3] = iCentres[ci][0]
                flat[ci * 3 + 1] = iCentres[ci][1]
                flat[ci * 3 + 2] = iCentres[ci][2]
            }
            var lastKey = -1
            var lastLabel = 0
            for (i in 0 until n) {
                if (crop.lineDistance2[i] <= 4 && !crop.exteriorOwn[i]) {
                    val r = crop.rgb[i * 3].toInt() and 0xFF
                    val g = crop.rgb[i * 3 + 1].toInt() and 0xFF
                    val b = crop.rgb[i * 3 + 2].toInt() and 0xFF
                    val key = (r shl 16) or (g shl 8) or b
                    if (key != lastKey) {
                        lastLabel = nearestCentre(r.toFloat(), g.toFloat(), b.toFloat(), flat, INTERIOR_CLUSTER_COUNT)
                        lastKey = key
                    }
                    interiorAssignment[i] = lastLabel.toByte()
                    interiorMembers[lastLabel].add(i)
                }
            }
        }
        crop.interiorAssignment = interiorAssignment
        for (j in 0 until INTERIOR_CLUSTER_COUNT) {
            val c = AidokuStyleFeatures.Cluster(interior = true)
            measureExtra(interiorMembers[j], c)
            clusters.add(c)
        }
        f.clusters = clusters.toTypedArray()
        f.modes = densityPeaks(crop)
        // Release planes no longer needed by ringProfile.
        crop.lines = BooleanArray(0)
        crop.ring = BooleanArray(0)
        crop.exteriorDistance2 = IntArray(0)
        return BlockAnalysis(f, crop)
    }

    private fun countTrue(mask: BooleanArray): Int {
        var c = 0
        for (v in mask) if (v) c++
        return c
    }

    private fun makeCrop(
        rgbSource: AidokuRgbSource,
        block: AidokuBlock,
        font: Double,
        limit: Int,
    ): Pair<Crop, Double>? {
        val pageW = rgbSource.width
        val pageH = rgbSource.height
        val box = block.bounds
        val m = max(6.0, 0.5 * font)
        if (box.isEmpty || !box.isFinite || !m.isFinite()) return null
        fun px(v: Double, cap: Int): Int = v.coerceIn(0.0, cap.toDouble()).toInt()
        val x0 = px(box.minX - m, pageW)
        val y0 = px(box.minY - m, pageH)
        val x1 = px(ceil(box.maxX + m), pageW)
        val y1 = px(ceil(box.maxY + m), pageH)
        val srcW = x1 - x0
        val srcH = y1 - y0
        if (srcW < 4 || srcH < 4) return null
        val areaL = srcW.toLong() * srcH.toLong()
        var s = min(1.0, sqrt(limit.toDouble() / areaL.toDouble()))
        var w = srcW
        var h = srcH
        if (s < 1.0) {
            w = max(4, (srcW.toDouble() * s).toInt())
            h = max(4, (srcH.toDouble() * s).toInt())
            s = w.toDouble() / srcW.toDouble()
        }
        val rgb = rgbSource.readRgbCrop(x0, y0, x1, y1, w, h) ?: return null
        val lines = BooleanArray(w * h)
        for (line in block.lines) {
            if (line.polygon.size < 3) continue
            fillPolygonTopLeft(lines, w, h, line.polygon, x0.toDouble(), y0.toDouble(), s)
        }
        return Crop(w, h, rgb, lines) to s
    }

    /** Non-antialiased top-left pixel-center scanline polygon fill (no Y flip). */
    private fun fillPolygonTopLeft(
        mask: BooleanArray,
        w: Int,
        h: Int,
        polygon: List<Pt>,
        ox: Double,
        oy: Double,
        scale: Double,
    ) {
        val n = polygon.size
        val xs = DoubleArray(n) { (polygon[it].x.toDouble() - ox) * scale }
        val ys = DoubleArray(n) { (polygon[it].y.toDouble() - oy) * scale }
        var minY = Double.POSITIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY
        for (y in ys) {
            if (y < minY) minY = y
            if (y > maxY) maxY = y
        }
        val rowStart = max(0, floor(minY).toInt())
        val rowEnd = min(h - 1, ceil(maxY).toInt())
        val hits = DoubleArray(n)
        for (y in rowStart..rowEnd) {
            val yc = y + 0.5
            var hitCount = 0
            var j = n - 1
            for (i in 0 until n) {
                val yi = ys[i]
                val yj = ys[j]
                if ((yi <= yc && yj > yc) || (yj <= yc && yi > yc)) {
                    hits[hitCount++] = xs[i] + (yc - yi) * (xs[j] - xs[i]) / (yj - yi)
                }
                j = i
            }
            if (hitCount < 2) continue
            // Insertion sort tiny hit list.
            for (a in 1 until hitCount) {
                val v = hits[a]
                var b = a - 1
                while (b >= 0 && hits[b] > v) {
                    hits[b + 1] = hits[b]
                    b--
                }
                hits[b + 1] = v
            }
            var k = 0
            val rowOff = y * w
            while (k + 1 < hitCount) {
                val lx = max(0, ceil(hits[k] - 0.5).toInt())
                val rx = min(w - 1, floor(hits[k + 1] - 0.5).toInt())
                for (x in lx..rx) mask[rowOff + x] = true
                k += 2
            }
        }
    }

    private fun kMeans(crop: Crop, k: Int, include: BooleanArray): Array<FloatArray> {
        val total = countTrue(include)
        val step = max(1, total / MAXIMUM_SAMPLES)
        val cap = (total + step - 1) / step
        val samples = FloatArray(3 * cap)
        var count = 0
        var skip = 0
        val n = crop.width * crop.height
        for (i in 0 until n) {
            if (!include[i]) continue
            if (skip == 0) {
                samples[count * 3] = (crop.rgb[i * 3].toInt() and 0xFF).toFloat()
                samples[count * 3 + 1] = (crop.rgb[i * 3 + 1].toInt() and 0xFF).toFloat()
                samples[count * 3 + 2] = (crop.rgb[i * 3 + 2].toInt() and 0xFF).toFloat()
                count++
                skip = step
            }
            skip--
        }
        val centres = FloatArray(3 * k)
        if (count == 0) return Array(k) { FloatArray(3) }

        fun d2(i: Int, cOff: Int): Float {
            val a = samples[3 * i] - centres[cOff]
            val b = samples[3 * i + 1] - centres[cOff + 1]
            val z = samples[3 * i + 2] - centres[cOff + 2]
            return a * a + b * b + z * z
        }

        val lum = FloatArray(count) { i ->
            0.299f * samples[3 * i] + 0.587f * samples[3 * i + 1] + 0.114f * samples[3 * i + 2]
        }
        val rank = (0.05 * (count - 1).toDouble()).toInt()
        val lumCopy = lum.copyOf()
        selectFloat(lumCopy, count, rank)
        val value = lumCopy[rank]
        var less = 0
        for (l in lum) if (l < value) less++
        var skipTie = rank - less
        var first = 0
        for (i in 0 until count) {
            if (lum[i] == value) {
                if (skipTie == 0) {
                    first = i
                    break
                }
                skipTie--
            }
        }
        fun take(j: Int, i: Int) {
            centres[3 * j] = samples[3 * i]
            centres[3 * j + 1] = samples[3 * i + 1]
            centres[3 * j + 2] = samples[3 * i + 2]
        }
        take(0, first)
        val dmin = FloatArray(count) { d2(it, 0) }
        for (chosen in 1 until k) {
            val threshold = percentile(dmin, count, 98.0)
            var best = 0
            var bestGap = Float.POSITIVE_INFINITY
            for (i in 0 until count) {
                val gap = abs(dmin[i] - threshold)
                if (gap < bestGap) {
                    bestGap = gap
                    best = i
                }
            }
            take(chosen, best)
            val cOff = 3 * chosen
            for (i in 0 until count) {
                val dist = d2(i, cOff)
                if (dist < dmin[i]) dmin[i] = dist
            }
        }

        val sums = DoubleArray(3 * k)
        val counts = IntArray(k)
        for (iter in 0 until 8) {
            sums.fill(0.0)
            counts.fill(0)
            for (i in 0 until count) {
                var best = 0
                var bestD = Float.POSITIVE_INFINITY
                for (j in 0 until k) {
                    val d = d2(i, 3 * j)
                    if (d < bestD) {
                        bestD = d
                        best = j
                    }
                }
                sums[3 * best] += samples[3 * i].toDouble()
                sums[3 * best + 1] += samples[3 * i + 1].toDouble()
                sums[3 * best + 2] += samples[3 * i + 2].toDouble()
                counts[best]++
            }
            var moved = false
            for (j in 0 until k) {
                if (counts[j] <= 0) continue
                val inv = counts[j].toDouble()
                for (ch in 0 until 3) {
                    val v = (sums[3 * j + ch] / inv).toFloat()
                    if (v != centres[3 * j + ch]) moved = true
                    centres[3 * j + ch] = v
                }
            }
            if (!moved) break
        }
        return Array(k) { j -> floatArrayOf(centres[3 * j], centres[3 * j + 1], centres[3 * j + 2]) }
    }

    private fun selectFloat(a: FloatArray, count: Int, k: Int) {
        var lo = 0
        var hi = count - 1
        while (hi > lo) {
            val mid = lo + (hi - lo) / 2
            if (a[mid] < a[lo]) { val t = a[mid]; a[mid] = a[lo]; a[lo] = t }
            if (a[hi] < a[lo]) { val t = a[hi]; a[hi] = a[lo]; a[lo] = t }
            if (a[hi] < a[mid]) { val t = a[hi]; a[hi] = a[mid]; a[mid] = t }
            val pivot = a[mid]
            var i = lo
            var j = hi
            while (i <= j) {
                while (a[i] < pivot) i++
                while (a[j] > pivot) j--
                if (i <= j) {
                    val t = a[i]; a[i] = a[j]; a[j] = t
                    i++; j--
                }
            }
            if (k <= j) hi = j else if (k >= i) lo = i else return
        }
    }

    internal fun selectInt(a: IntArray, count: Int, k: Int) {
        var lo = 0
        var hi = count - 1
        while (hi > lo) {
            val mid = lo + (hi - lo) / 2
            if (a[mid] < a[lo]) { val t = a[mid]; a[mid] = a[lo]; a[lo] = t }
            if (a[hi] < a[lo]) { val t = a[hi]; a[hi] = a[lo]; a[lo] = t }
            if (a[hi] < a[mid]) { val t = a[hi]; a[hi] = a[mid]; a[mid] = t }
            val pivot = a[mid]
            var i = lo
            var j = hi
            while (i <= j) {
                while (a[i] < pivot) i++
                while (a[j] > pivot) j--
                if (i <= j) {
                    val t = a[i]; a[i] = a[j]; a[j] = t
                    i++; j--
                }
            }
            if (k <= j) hi = j else if (k >= i) lo = i else return
        }
    }

    private fun percentile(values: FloatArray, count: Int, q: Double): Float {
        val pos = q / 100.0 * (count - 1).toDouble()
        val lower = pos.toInt()
        val upper = min(count - 1, lower + 1)
        val a = values.copyOf(count)
        selectFloat(a, count, lower)
        val low = a[lower]
        var high = low
        if (upper != lower) {
            high = a[upper]
            for (i in (upper + 1) until count) {
                if (a[i] < high) high = a[i]
            }
        }
        return low + (pos - lower).toFloat() * (high - low)
    }

    private fun assign(crop: Crop, centres: Array<FloatArray>): ByteArray {
        val n = crop.width * crop.height
        val k = centres.size
        val flat = FloatArray(k * 3)
        for (j in 0 until k) {
            flat[j * 3] = centres[j][0]
            flat[j * 3 + 1] = centres[j][1]
            flat[j * 3 + 2] = centres[j][2]
        }
        val out = ByteArray(n)
        var lastKey = -1
        var lastLabel: Byte = 0
        for (i in 0 until n) {
            val r = crop.rgb[i * 3].toInt() and 0xFF
            val g = crop.rgb[i * 3 + 1].toInt() and 0xFF
            val b = crop.rgb[i * 3 + 2].toInt() and 0xFF
            val key = (r shl 16) or (g shl 8) or b
            if (key != lastKey) {
                lastLabel = nearestCentre(r.toFloat(), g.toFloat(), b.toFloat(), flat, k).toByte()
                lastKey = key
            }
            out[i] = lastLabel
        }
        return out
    }

    private fun nearestCentre(r: Float, g: Float, b: Float, flat: FloatArray, k: Int): Int {
        var best = 0
        var bestD = Float.POSITIVE_INFINITY
        for (j in 0 until k) {
            val x = r - flat[j * 3]
            val y = g - flat[j * 3 + 1]
            val z = b - flat[j * 3 + 2]
            val d = x * x + y * y + z * z
            if (d < bestD) {
                bestD = d
                best = j
            }
        }
        return best
    }

    private fun floodExterior(crop: Crop) {
        val w = crop.width
        val n = w * crop.height
        val own = BooleanArray(n)
        val stack = IntArray(max(1, n))
        var top = 0
        for (i in 0 until n) {
            if (crop.ring[i]) {
                own[i] = true
                stack[top++] = i
            }
        }
        val a = crop.assignment
        while (top > 0) {
            val i = stack[--top]
            val x = i % w
            val label = a[i]
            if (x > 0 && !own[i - 1] && a[i - 1] == label) {
                own[i - 1] = true; stack[top++] = i - 1
            }
            if (x + 1 < w && !own[i + 1] && a[i + 1] == label) {
                own[i + 1] = true; stack[top++] = i + 1
            }
            if (i >= w && !own[i - w] && a[i - w] == label) {
                own[i - w] = true; stack[top++] = i - w
            }
            if (i + w < n && !own[i + w] && a[i + w] == label) {
                own[i + w] = true; stack[top++] = i + w
            }
        }
        crop.exteriorOwn = own
    }

    private fun candidateMask(crop: Crop, candidate: Int): BooleanArray {
        val n = crop.width * crop.height
        if (candidate >= 2 * CLUSTER_COUNT) {
            val label = (candidate - 2 * CLUSTER_COUNT).toByte()
            return BooleanArray(n) { crop.interiorAssignment[it] == label }
        }
        val label = (candidate % CLUSTER_COUNT).toByte()
        val enclosed = candidate >= CLUSTER_COUNT
        return BooleanArray(n) { i ->
            crop.assignment[i] == label && crop.lineDistance2[i] <= 4 && !(enclosed && crop.exteriorOwn[i])
        }
    }

    private fun measureCluster(
        crop: Crop,
        members: List<Int>,
        labels: Labels,
        scale: Double,
        c: AidokuStyleFeatures.Cluster,
    ) {
        val w = crop.width
        val count = members.size
        c.count = count
        if (count < 4) return
        val pw = labels.stride
        val base = labels.base
        val cells = IntArray(count)
        for (idx in 0 until count) {
            val p = labels.indexOf(members[idx])
            cells[idx] = p
            base[p] = LABEL_MEMBER
        }
        val offsets = arrayOf(
            -2 to 0, 2 to 0, 0 to -2, 0 to 2,
            -1 to -1, -1 to 0, -1 to 1, 0 to -1, 0 to 1, 1 to -1, 1 to 0, 1 to 1,
        )
        val paddedOff = IntArray(12) { offsets[it].second * pw + offsets[it].first }
        val cropOff = IntArray(12) { offsets[it].second * w + offsets[it].first }

        var maxDist = 0
        for (i in members) {
            val d = crop.exteriorDistance2[i]
            if (d > maxDist) maxDist = d
        }
        val useHist = maxDist <= MAXIMUM_DISTANCE_HISTOGRAM && maxDist <= 64 * count + 1024
        val hist = if (useHist) IntArray(maxDist + 1) else IntArray(1)
        val allHist = IntArray(768)
        val coreHist = IntArray(768)
        val neighbours = IntArray(CLUSTER_COUNT)

        var exterior = 0
        var perimeter = 0
        var coreCount = 0
        var shellTotal = 0
        var shellExterior = 0
        val shellPixels = labels.shell
        val own = crop.exteriorOwn
        val dist = crop.exteriorDistance2
        val rgb = crop.rgb
        val assign = crop.assignment

        for (idx in 0 until count) {
            val i = members[idx]
            val p = cells[idx]
            if (own[i]) exterior++
            if ((base[p - 1].toInt() and base[p + 1].toInt() and base[p - pw].toInt() and base[p + pw].toInt() and LABEL_MEMBER.toInt()) == 0) {
                perimeter++
            }
            val isCore = (base[p - pw - 1].toInt() and 3) != 0 &&
                (base[p - pw].toInt() and 3) != 0 &&
                (base[p - pw + 1].toInt() and 3) != 0 &&
                (base[p - 1].toInt() and 3) != 0 &&
                (base[p + 1].toInt() and 3) != 0 &&
                (base[p + pw - 1].toInt() and 3) != 0 &&
                (base[p + pw].toInt() and 3) != 0 &&
                (base[p + pw + 1].toInt() and 3) != 0
            val r = rgb[i * 3].toInt() and 0xFF
            val g = 256 + (rgb[i * 3 + 1].toInt() and 0xFF)
            val b = 512 + (rgb[i * 3 + 2].toInt() and 0xFF)
            allHist[r]++
            allHist[g]++
            allHist[b]++
            if (isCore) {
                coreCount++
                coreHist[r]++
                coreHist[g]++
                coreHist[b]++
            }
            if (useHist) hist[dist[i]]++
            for (o in 0 until 12) {
                val q = p + paddedOff[o]
                if (base[q].toInt() == 0) {
                    base[q] = LABEL_MARKED
                    shellPixels[shellTotal++] = q
                    val j = i + cropOff[o]
                    neighbours[assign[j].toInt() and 0xFF]++
                    if (own[j]) shellExterior++
                }
            }
        }
        for (idx in 0 until count) base[cells[idx]] = 0
        for (idx in 0 until shellTotal) base[shellPixels[idx]] = 0

        c.exterior = exterior.toDouble() / count.toDouble()
        val useCore = coreCount >= 4
        c.core = channelMedians(if (useCore) coreHist else allHist, if (useCore) coreCount else count)
        c.coreCount = if (useCore) coreCount else count
        c.strokeWidth = 2.0 * count.toDouble() / max(1, perimeter).toDouble() / scale
        c.exteriorDistance = if (useHist) {
            histogramMedian(hist, count) { sqrt(it.toDouble()) } / scale
        } else {
            val vals = IntArray(count) { dist[members[it]] }
            val med = if (count % 2 == 1) {
                selectInt(vals, count, count / 2)
                sqrt(vals[count / 2].toDouble())
            } else {
                selectInt(vals, count, count / 2)
                val upper = sqrt(vals[count / 2].toDouble())
                var lower = vals[0]
                for (i in 0 until count / 2) if (vals[i] > lower) lower = vals[i]
                0.5 * (sqrt(lower.toDouble()) + upper)
            }
            med / scale
        }
        var maxNeigh = 0
        for (v in neighbours) if (v > maxNeigh) maxNeigh = v
        val shellDen = max(1, shellTotal).toDouble()
        c.neighbourPurity = maxNeigh.toDouble() / shellDen
        c.neighbours = DoubleArray(CLUSTER_COUNT) { neighbours[it].toDouble() / shellDen }
        c.shellExterior = shellExterior.toDouble() / shellDen
    }

    private fun ringBins(font: Double, scale: Double): Int =
        min(40, max(12, ceil(0.3 * font * scale).toInt()))

    private fun ringProfile(crop: Crop, cluster: Int, scale: Double, font: Double): Array<AidokuStyleFeatures.Ring?> {
        val n = crop.width * crop.height
        val mask = candidateMask(crop, cluster)
        val distance2 = squaredDistance(mask, crop.width, crop.height)
        val limit = max(2.0, 0.45 * font * scale)
        val limit2 = limit * limit
        val bins = ringBins(font, scale)
        val top = (bins + 1) * (bins + 1)
        val binOf = IntArray(top) { d2 -> ceil(sqrt(d2.toDouble()) - 0.5).toInt() }
        val bin = ByteArray(n)
        val start = IntArray(bins + 2)
        for (i in 0 until n) {
            val v = distance2[i]
            if (v <= 0 || v >= top || crop.lineDistance2[i].toDouble() > limit2) continue
            val b = binOf[v]
            if (b in 1..bins) {
                bin[i] = b.toByte()
                start[b + 1]++
            }
        }
        for (b in 1..(bins + 1)) start[b] += start[b - 1]
        val next = start.copyOf()
        val flat = IntArray(start[bins + 1])
        for (i in 0 until n) {
            val b = bin[i].toInt() and 0xFF
            if (b != 0) {
                flat[next[b]++] = i
            }
        }
        return Array(bins) { idx ->
            val b = idx + 1
            val s0 = start[b]
            val s1 = start[b + 1]
            val cnt = s1 - s0
            if (cnt < 4) return@Array null
            val median = channelMedianSlice(crop.rgb, flat, s0, s1)
            val madHist = IntArray(1531)
            for (k in s0 until s1) {
                val i = flat[k]
                val total = abs((crop.rgb[i * 3].toInt() and 0xFF) - median[0]) +
                    abs((crop.rgb[i * 3 + 1].toInt() and 0xFF) - median[1]) +
                    abs((crop.rgb[i * 3 + 2].toInt() and 0xFF) - median[2])
                madHist[AidokuResources.roundAwayFromZero(total * 2.0).coerceIn(0, 1530)]++
            }
            AidokuStyleFeatures.Ring(
                distance = b.toDouble() / scale,
                median = median,
                mad = histogramMedian(madHist, cnt) * 0.5,
            )
        }
    }

    /**
     * Exact squared Euclidean distance to the nearest `true` pixel (Felzenszwalb);
     * `Int.MAX_VALUE` when no target exists. Uses 64-bit `Long` arithmetic to prevent
     * 32-bit `Int` overflow on large (2M-px) bold crops.
     */
    internal fun squaredDistance(target: BooleanArray, width: Int, height: Int): IntArray {
        val n = width * height
        val out = IntArray(n)
        if (n == 0) return out
        val far = 1 shl 28
        val vp = IntArray(width)
        val vf = LongArray(width)
        val zn = LongArray(width + 1)
        val zd = LongArray(width + 1)

        // Column pass: 2 sweeps equal 1-D distance transform for 0/infinity input.
        for (x in 0 until width) out[x] = if (target[x]) 0 else far
        var row = width
        while (row < n) {
            for (x in 0 until width) {
                out[row + x] = if (target[row + x]) 0 else out[row - width + x] + 1
            }
            row += width
        }
        row = n - 2 * width
        while (row >= 0) {
            for (x in 0 until width) {
                val cand = out[row + width + x] + 1
                if (cand < out[row + x]) out[row + x] = cand
            }
            row -= width
        }

        // Row pass (Felzenszwalb) over finite columns with exact Long fractions zn/zd.
        for (y in 0 until height) {
            val base = y * width
            var k = -1
            for (q in 0 until width) {
                val step = out[base + q]
                if (step >= far) continue
                val stepL = step.toLong()
                val qL = q.toLong()
                val fq = stepL * stepL
                if (k < 0) {
                    k = 0
                    vp[0] = q
                    vf[0] = fq
                    continue
                }
                val gq = fq + qL * qL
                var num = 0L
                var den = 1L
                while (true) {
                    val p = vp[k]
                    val pL = p.toLong()
                    num = gq - (vf[k] + pL * pL)
                    den = 2L * (qL - pL)
                    if (k > 0 && num * zd[k] <= zn[k] * den) {
                        k--
                    } else {
                        break
                    }
                }
                k++
                vp[k] = q
                vf[k] = fq
                zn[k] = num
                zd[k] = den
            }
            if (k < 0) {
                for (x in 0 until width) out[base + x] = Int.MAX_VALUE
                continue
            }
            var q = 0
            for (j in 0..k) {
                var end = width
                if (j < k) {
                    val div = Math.floorDiv(zn[j + 1], zd[j + 1])
                    end = min(width.toLong(), div + 1L).toInt().coerceAtLeast(0)
                }
                val p = vp[j]
                val fp = vf[j]
                while (q < end) {
                    val d = (q - p).toLong()
                    val v = d * d + fp
                    out[base + q] = if (v >= Int.MAX_VALUE.toLong()) Int.MAX_VALUE else v.toInt()
                    q++
                }
            }
        }
        return out
    }

    fun linear(v: Double): Double {
        val c = v / 255.0
        return if (c <= 0.04045) c / 12.92 else ((c + 0.055) / 1.055).pow(2.4)
    }

    fun lab(rLin: Double, gLin: Double, bLin: Double): DoubleArray {
        val x = (0.4124 * rLin + 0.3576 * gLin + 0.1805 * bLin) / 0.95047
        val y = 0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin
        val z = (0.0193 * rLin + 0.1192 * gLin + 0.9505 * bLin) / 1.08883
        fun f(t: Double): Double = if (t > 0.008856) t.pow(1.0 / 3.0) else 7.787 * t + 16.0 / 116.0
        val fx = f(x)
        val fy = f(y)
        val fz = f(z)
        return doubleArrayOf(116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
    }

    fun lab(c: DoubleArray): DoubleArray = lab(linear(c[0]), linear(c[1]), linear(c[2]))

    fun deltaE(a: DoubleArray, b: DoubleArray): Double {
        val p = lab(a)
        val q = lab(b)
        val dl = p[0] - q[0]
        val da = p[1] - q[1]
        val db = p[2] - q[2]
        return sqrt(dl * dl + da * da + db * db)
    }

    private fun densityPeaks(crop: Crop): List<AidokuStyleFeatures.Mode> {
        val lineIndices = ArrayList<Int>()
        for (i in crop.lines.indices) if (crop.lines[i]) lineIndices.add(i)
        if (lineIndices.size < 16) return emptyList()
        val step = max(1, lineIndices.size / PEAK_SAMPLES)
        val sampleCount = (lineIndices.size + step - 1) / step
        val samples = IntArray(sampleCount) { lineIndices[it * step] }
        fun pack(k0: Int, k1: Int, k2: Int): Int = ((k0 + 64) shl 16) or ((k1 + 64) shl 8) or (k2 + 64)
        val cacheSize = 4096
        val cacheKey = IntArray(cacheSize) { -1 }
        val cacheVal = IntArray(cacheSize)
        val k0s = IntArray(sampleCount)
        val k1s = IntArray(sampleCount)
        val k2s = IntArray(sampleCount)
        val counts = HashMap<Int, Int>()

        for (sIdx in 0 until sampleCount) {
            val i = samples[sIdx]
            val r = crop.rgb[i * 3].toInt() and 0xFF
            val g = crop.rgb[i * 3 + 1].toInt() and 0xFF
            val b = crop.rgb[i * 3 + 2].toInt() and 0xFF
            val colour = (r shl 16) or (g shl 8) or b
            val slot = ((r * 7) xor (g * 61) xor (b * 509) xor ((r xor g) shl 4)) and (cacheSize - 1)
            val packed = if (cacheKey[slot] == colour) {
                cacheVal[slot]
            } else {
                val l = lab(linearTable[r], linearTable[g], linearTable[b])
                val p = pack(
                    floor(l[0] / PEAK_BIN).toInt(),
                    floor(l[1] / PEAK_BIN).toInt(),
                    floor(l[2] / PEAK_BIN).toInt(),
                )
                cacheKey[slot] = colour
                cacheVal[slot] = p
                p
            }
            k0s[sIdx] = (packed ushr 16) - 64
            k1s[sIdx] = ((packed ushr 8) and 0xFF) - 64
            k2s[sIdx] = (packed and 0xFF) - 64
            counts[packed] = (counts[packed] ?: 0) + 1
        }
        val total = sampleCount.toDouble()
        data class Peak(val count: Int, val packed: Int, val k0: Int, val k1: Int, val k2: Int)
        val peaks = ArrayList<Peak>()
        for ((packed, c) in counts) {
            if (c.toDouble() < PEAK_MINIMUM_SHARE * total) continue
            val k0 = (packed ushr 16) - 64
            val k1 = ((packed ushr 8) and 0xFF) - 64
            val k2 = (packed and 0xFF) - 64
            var isPeak = true
            for (a in -1..1) {
                if (!isPeak) break
                for (b in -1..1) {
                    if (!isPeak) break
                    for (d in -1..1) {
                        if (a == 0 && b == 0 && d == 0) continue
                        val n = counts[pack(k0 + a, k1 + b, k2 + d)]
                        if (n != null && n > c) {
                            isPeak = false
                            break
                        }
                    }
                }
            }
            if (isPeak) peaks.add(Peak(c, packed, k0, k1, k2))
        }
        peaks.sortWith { a, b ->
            if (a.count != b.count) b.count.compareTo(a.count) else b.packed.compareTo(a.packed)
        }
        val take = min(PEAK_COUNT, peaks.size)
        return List(take) { pIdx ->
            val peak = peaks[pIdx]
            val members = ArrayList<Int>()
            for (sIdx in 0 until sampleCount) {
                if (abs(k0s[sIdx] - peak.k0) <= 1 &&
                    abs(k1s[sIdx] - peak.k1) <= 1 &&
                    abs(k2s[sIdx] - peak.k2) <= 1
                ) {
                    members.add(samples[sIdx])
                }
            }
            AidokuStyleFeatures.Mode(channelMedian(crop.rgb, members), peak.count.toDouble() / total)
        }
    }

    private fun peakFeatures(
        f: AidokuStyleFeatures,
        pick: DoubleArray,
        pickLogit: Double,
        outline: DoubleArray,
    ): Pair<Array<DoubleArray>, Array<DoubleArray>> {
        val ring = f.ringBackground
        val colours = Array(1 + f.modes.size) { i -> if (i == 0) pick else f.modes[i - 1].rgb }
        val shares = DoubleArray(f.modes.size) { f.modes[it].share }
        fun lc(c: DoubleArray): Pair<Double, Double> {
            val l = lab(c)
            return l[0] to sqrt(l[1] * l[1] + l[2] * l[2])
        }
        val (lp, cp) = lc(pick)
        val pickRing = deltaE(pick, ring)
        val pickOutline = deltaE(pick, outline)
        val x = Array(colours.size) { i ->
            val col = colours[i]
            val (l, c) = lc(col)
            val share = if (i == 0) 0.0 else shares[i - 1]
            val rank = if (i == 0) -1.0 else shares.indexOfFirst { it == share }.toDouble()
            val colRing = deltaE(col, ring)
            doubleArrayOf(
                if (i == 0) 1.0 else 0.0, share, rank, deltaE(col, pick), colRing, deltaE(col, outline),
                l, c, l - lp, c - cp, pickRing, pickOutline, pickLogit, f.font / 100.0,
                f.modes.size.toDouble(), colRing - pickRing,
            )
        }
        return colours to x
    }

    private fun axisFeatures(
        f: AidokuStyleFeatures,
        fillIdx: Int,
        colours: Array<DoubleArray>,
        outline: DoubleArray,
    ): Array<DoubleArray> {
        val p = lab(colours[0])
        val o = lab(outline)
        val ax0 = p[0] - o[0]
        val ax1 = p[1] - o[1]
        val ax2 = p[2] - o[2]
        val norm2 = ax0 * ax0 + ax1 * ax1 + ax2 * ax2 + 1e-6
        val norm = sqrt(norm2)
        val c = f.clusters[fillIdx]
        val chromaO = sqrt(o[1] * o[1] + o[2] * o[2])
        val swRatio = c.strokeWidth / f.font
        val coreShare = c.coreCount.toDouble() / max(1, c.count).toDouble()
        return Array(colours.size) { i ->
            val q = lab(colours[i])
            val d0 = q[0] - o[0]
            val d1 = q[1] - o[1]
            val d2 = q[2] - o[2]
            val t = (d0 * ax0 + d1 * ax1 + d2 * ax2) / norm2
            val p0 = d0 - t * ax0
            val p1 = d1 - t * ax1
            val p2 = d2 - t * ax2
            val perp = sqrt(p0 * p0 + p1 * p1 + p2 * p2)
            doubleArrayOf(
                t, perp, norm, abs(q[0] - o[0]), q[0] - p[0],
                sqrt(q[1] * q[1] + q[2] * q[2]) - chromaO,
                swRatio, c.inLines, coreShare, f.scale,
            )
        }
    }

    private fun channelMedian(rgb: ByteArray, indices: List<Int>): DoubleArray {
        if (indices.isEmpty()) return doubleArrayOf(255.0, 255.0, 255.0)
        val hist = IntArray(768)
        for (i in indices) {
            hist[rgb[i * 3].toInt() and 0xFF]++
            hist[256 + (rgb[i * 3 + 1].toInt() and 0xFF)]++
            hist[512 + (rgb[i * 3 + 2].toInt() and 0xFF)]++
        }
        return channelMedians(hist, indices.size)
    }

    private fun channelMedianSlice(rgb: ByteArray, flat: IntArray, s0: Int, s1: Int): DoubleArray {
        val cnt = s1 - s0
        if (cnt <= 0) return doubleArrayOf(255.0, 255.0, 255.0)
        val hist = IntArray(768)
        for (k in s0 until s1) {
            val i = flat[k]
            hist[rgb[i * 3].toInt() and 0xFF]++
            hist[256 + (rgb[i * 3 + 1].toInt() and 0xFF)]++
            hist[512 + (rgb[i * 3 + 2].toInt() and 0xFF)]++
        }
        return channelMedians(hist, cnt)
    }

    private fun channelMedians(histograms: IntArray, count: Int): DoubleArray =
        DoubleArray(3) { ch -> histogramMedianOffset(histograms, ch * 256, 256, count) }

    private fun histogramMedianOffset(
        histogram: IntArray,
        offset: Int,
        length: Int,
        count: Int,
    ): Double {
        fun rank(k: Int): Int {
            var cum = 0
            for (v in 0 until length) {
                cum += histogram[offset + v]
                if (cum > k) return v
            }
            return length - 1
        }
        return if (count % 2 == 1) {
            rank(count / 2).toDouble()
        } else {
            0.5 * (rank(count / 2 - 1) + rank(count / 2))
        }
    }

    private fun histogramMedian(histogram: IntArray, count: Int, value: (Int) -> Double = { it.toDouble() }): Double {
        fun rank(k: Int): Int {
            var cum = 0
            for (v in histogram.indices) {
                cum += histogram[v]
                if (cum > k) return v
            }
            return histogram.size - 1
        }
        return if (count % 2 == 1) {
            value(rank(count / 2))
        } else {
            0.5 * (value(rank(count / 2 - 1)) + value(rank(count / 2)))
        }
    }

    private fun distance(a: DoubleArray, b: DoubleArray): Double {
        val x = a[0] - b[0]
        val y = a[1] - b[1]
        val z = a[2] - b[2]
        return sqrt(x * x + y * y + z * z) / COLOUR_NORM
    }

    private fun luminance(c: DoubleArray): Double = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]

    private fun chroma(c: DoubleArray): Double =
        (max(c[0], max(c[1], c[2])) - min(c[0], min(c[1], c[2]))) / 255.0

    private fun medianColours(colours: List<DoubleArray>): DoubleArray =
        DoubleArray(3) { ch -> AidokuResources.median(colours.map { it[ch] }) }

    private fun candidateFeatures(
        f: AidokuStyleFeatures,
        j: Int,
        consensus: DoubleArray?,
        ctx: CandidateContext,
    ): DoubleArray {
        val cl = f.clusters
        val c = cl[j]
        val font = f.font
        val ids = ctx.ids
        val lums = ctx.luminances
        val colour = c.core
        val lum = lums[j]
        val sw = c.strokeWidth / font
        val fM = c.inLines
        val fR = c.inRing
        val bgj = ctx.background ?: j
        var d = bgj
        if (c.neighbours.isNotEmpty()) {
            var topIdx = 0
            var topVal = c.neighbours[0]
            for (ni in 1 until c.neighbours.size) {
                if (c.neighbours[ni] > topVal) {
                    topVal = c.neighbours[ni]
                    topIdx = ni
                }
            }
            if (topVal > 0.0) d = topIdx
        }
        val dc = if (cl[d].valid) cl[d] else cl[bgj]
        val count = ids.size.toDouble()
        var darker = 0
        var nearer = 0
        for (i in ids) {
            if (lums[i] < lum) darker++
            if (cl[i].exteriorDistance < c.exteriorDistance) nearer++
        }
        val inPool = ctx.pool.contains(j)
        var nearestIdx = -1
        var nearestDist = 0.0
        for (o in ids) {
            if (o == j) continue
            val v = distance(colour, cl[o].core)
            if (nearestIdx < 0 || v < nearestDist) {
                nearestIdx = o
                nearestDist = v
            }
        }
        return doubleArrayOf(
            c.exterior,
            ln((fM + 0.01) / (fR + 0.01)),
            fM,
            fR,
            lum / 255.0,
            distance(colour, f.ringBackground),
            c.neighbourPurity,
            sw,
            chroma(colour),
            if (lum > 200.0) 1.0 else 0.0,
            c.exteriorDistance / font,
            c.coreCount.toDouble() / max(1, c.count).toDouble(),
            c.shellExterior,
            if (c.exteriorDistance >= ctx.maxDistance && inPool) 1.0 else 0.0,
            if (consensus != null) distance(colour, consensus) else 0.0,
            if (c.enclosed) 1.0 else 0.0,
            if (c.interior) 1.0 else 0.0,
            darker.toDouble() / count,
            nearer.toDouble() / count,
            dc.exterior,
            cl[d].inRing, // Exact match to Aidoku PipelineStyle.swift candidateFeatures[20]
            dc.exteriorDistance / font,
            distance(colour, dc.core),
            (lum - luminance(dc.core)) / 255.0,
            distance(colour, cl[bgj].core),
            (lum - lums[bgj]) / 255.0,
            if (consensus == null) 0.0 else 1.0,
            if (nearestIdx >= 0) nearestDist else 1.0,
            if (nearestIdx >= 0) fR - cl[nearestIdx].inRing else 0.0,
            if (nearestIdx >= 0) (c.exteriorDistance - cl[nearestIdx].exteriorDistance) / font else 0.0,
            if (nearestIdx >= 0 && (cl[nearestIdx].interior || cl[nearestIdx].enclosed)) 1.0 else 0.0,
            if (nearestIdx >= 0) fM - cl[nearestIdx].inLines else 0.0,
        )
    }

    private fun scoredPick(
        f: AidokuStyleFeatures,
        forest: AidokuStyleForest,
        consensus: DoubleArray?,
    ): Pair<Int, Double>? {
        var best = -1
        var bestScore = Double.NEGATIVE_INFINITY
        val ctx = CandidateContext(f)
        for (j in f.clusters.indices) {
            if (!f.clusters[j].valid) continue
            val score = forest.logit(candidateFeatures(f, j, consensus, ctx))
            if (score > bestScore) {
                best = j
                bestScore = score
            }
        }
        return if (best >= 0) best to bestScore else null
    }

    internal fun halo(c: DoubleArray, far: DoubleArray, fill: DoubleArray): Double {
        var v0 = c[0] - far[0]
        var v1 = c[1] - far[1]
        var v2 = c[2] - far[2]
        var u0 = far[0] - fill[0]
        var u1 = far[1] - fill[1]
        var u2 = far[2] - fill[2]
        val norm = sqrt(u0 * u0 + u1 * u1 + u2 * u2)
        if (norm > 1e-9) {
            u0 /= norm
            u1 /= norm
            u2 /= norm
            val proj = v0 * u0 + v1 * u1 + v2 * u2
            if (proj < 0.0) {
                v0 -= proj * u0
                v1 -= proj * u1
                v2 -= proj * u2
            }
        }
        return sqrt(v0 * v0 + v1 * v1 + v2 * v2) / COLOUR_NORM
    }

    private fun outlineObservation(
        f: AidokuStyleFeatures,
        fillIdx: Int,
        profile: Array<AidokuStyleFeatures.Ring?>,
        background: DoubleArray,
    ): OutlineObservation? {
        val rings = profile.filterNotNull()
        if (rings.isEmpty()) return null
        val far = rings.last()
        val fill = f.clusters[fillIdx].core
        val limit = max(3.0, 0.22 * f.font)
        val near = rings.filter { it.distance in 1.5..limit }.ifEmpty { listOf(rings[0]) }
        var peakIndex = 0
        var step = Double.NEGATIVE_INFINITY
        for (i in near.indices) {
            val score = halo(near[i].median, far.median, fill)
            if (score > step) {
                peakIndex = i
                step = score
            }
        }
        val peak = near[peakIndex]
        val colour = peak.median
        var width = 0.0
        var seen = false
        for (ring in rings) {
            if (ring.distance == peak.distance) seen = true
            if (seen) {
                if (distance(ring.median, colour) > 0.5 * step) break
                width = ring.distance
            }
        }
        val x = doubleArrayOf(
            step,
            distance(colour, fill),
            distance(far.median, fill),
            peak.mad / 441.0,
            far.mad / 441.0,
            luminance(colour) / 255.0,
            luminance(fill) / 255.0,
            f.clusters[fillIdx].inRing,
            distance(colour, background),
            if (luminance(colour) > 200.0) 1.0 else 0.0,
            width / f.font,
            ln1p(step * 441.0),
            ln1p(step * 441.0 / (1.0 + far.mad + peak.mad)),
            chroma(fill),
            chroma(colour),
            f.font / 100.0,
        )
        return OutlineObservation(x, colour, width)
    }

    private fun rgb(c: DoubleArray): AidokuRGB = AidokuRGB(
        r = AidokuResources.roundHalfToEven(c[0]).toInt().coerceIn(0, 255),
        g = AidokuResources.roundHalfToEven(c[1]).toInt().coerceIn(0, 255),
        b = AidokuResources.roundHalfToEven(c[2]).toInt().coerceIn(0, 255),
    )

    fun decide(
        analyses: Array<BlockAnalysis?>,
        fonts: DoubleArray,
        checkActive: () -> Unit = {},
    ): List<AidokuBlockStyle> {
        val picked = ArrayList<DoubleArray>(analyses.size)
        for (analysis in analyses) {
            if (analysis == null) continue
            scoredPick(analysis.features, AidokuStyleParameters.fillPass1, null)?.let { (j, _) ->
                picked.add(analysis.features.clusters[j].core)
            }
        }
        val consensus = if (picked.isEmpty()) null else medianColours(picked)
        val results = MutableList(fonts.size) { i ->
            AidokuBlockStyle(
                fontPixels = fonts[i],
                bold = false,
                textColor = AidokuRGB.BLACK,
                strokeColor = null,
                strokeWidth = 0.0,
            )
        }
        val observations = arrayOfNulls<OutlineObservation>(analyses.size)
        val scores = arrayOfNulls<Double>(analyses.size)

        for (index in analyses.indices) {
            checkActive()
            val analysis = analyses[index] ?: continue
            val pick = scoredPick(analysis.features, AidokuStyleParameters.fillPass2, consensus) ?: continue
            val (j, pickLogit) = pick
            val f = analysis.features
            val profile = analysis.profile(j)
            val rings = profile.filterNotNull()
            val rawBg = if (rings.isEmpty()) {
                f.ringBackground
            } else {
                medianColours(rings.takeLast(3).map { it.median })
            }
            val background = DoubleArray(3) { AidokuResources.roundHalfToEven(rawBg[it]) }
            var fillColor = rgb(f.clusters[j].core)
            val obs = outlineObservation(f, j, profile, background)
            if (obs != null) {
                observations[index] = obs
                scores[index] = AidokuStyleParameters.outline.logit(obs.features)
            }
            peakChoice(f, j, pickLogit, obs?.colour ?: f.ringBackground)?.let { choice ->
                fillColor = rgb(choice)
            }
            results[index] = results[index].copy(textColor = fillColor)
        }

        val present = scores.filterNotNull()
        if (present.isEmpty()) return results
        val pageScore = AidokuResources.median(present)
        val op = AidokuStyleParameters.outlinePage
        for (index in analyses.indices) {
            val score = scores[index] ?: continue
            val obs = observations[index] ?: continue
            val z = op[0] * score + op[1] * pageScore + op[2]
            if (z >= 0.0) {
                results[index] = results[index].copy(
                    strokeColor = rgb(obs.colour),
                    strokeWidth = outlineWidth(obs.ringWidth, fonts[index]),
                )
            }
        }
        return results
    }

    private fun peakChoice(
        f: AidokuStyleFeatures,
        fillIdx: Int,
        pickLogit: Double,
        outline: DoubleArray,
        ranker: AidokuFillPeakRanker? = AidokuFillPeakRanker.sharedModel,
    ): DoubleArray? {
        if (ranker == null) return null
        val (colours, baseX) = peakFeatures(f, f.clusters[fillIdx].core, pickLogit, outline)
        val axisX = axisFeatures(f, fillIdx, colours, outline)
        var best = 0
        var bestScore = Double.NEGATIVE_INFINITY
        val combined = DoubleArray(AidokuFillPeakRanker.FEATURE_COUNT)
        for (i in baseX.indices) {
            System.arraycopy(baseX[i], 0, combined, 0, 16)
            System.arraycopy(axisX[i], 0, combined, 16, 10)
            val v = ranker.score(combined)
            if (v > bestScore) {
                bestScore = v
                best = i
            }
        }
        return colours[best]
    }

    fun outlineWidth(
        ring: Double,
        font: Double,
        model: AidokuOutlineWidthModel? = AidokuOutlineWidthModel.sharedModel,
    ): Double {
        val line = max(
            0.0,
            AidokuStyleParameters.outlineWidthRing * ring +
                AidokuStyleParameters.outlineWidthFont * font +
                AidokuStyleParameters.outlineWidthBias,
        )
        return if (model == null || font <= 0.0) line else model.width(ring, font, line)
    }

    fun boldMeasure(
        rgbSource: AidokuRgbSource,
        block: AidokuBlock,
        font: Double,
        fill: AidokuRGB,
    ): BoldMeasure? {
        if (!font.isFinite() || font <= 0.0) return null
        val made = makeCrop(rgbSource, block, font, BOLD_MAXIMUM_PIXELS) ?: return null
        val crop = made.first
        val s = made.second
        val w = crop.width
        val h = crop.height
        val n = w * h
        val lineCount = countTrue(crop.lines)
        if (lineCount < 16) return null
        val grow = max(1, (0.1 * font * s).toInt())

        var lx0 = w
        var ly0 = h
        var lx1 = -1
        var ly1 = -1
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                if (crop.lines[row + x]) {
                    if (x < lx0) lx0 = x
                    if (x > lx1) lx1 = x
                    if (y < ly0) ly0 = y
                    ly1 = y
                }
            }
        }
        val rx0 = max(0, lx0 - grow)
        val ry0 = max(0, ly0 - grow)
        val rx1 = min(w - 1, lx1 + grow)
        val ry1 = min(h - 1, ly1 + grow)
        val rw = rx1 - rx0 + 1
        val rh = ry1 - ry0 + 1
        val windowLines = BooleanArray(rw * rh)
        for (y in 0 until rh) {
            System.arraycopy(crop.lines, (y + ry0) * w + rx0, windowLines, y * rw, rw)
        }
        val windowDist2 = squaredDistance(windowLines, rw, rh)
        val roi = BooleanArray(n)
        val grow2 = grow * grow
        for (y in 0 until rh) {
            val dst = (y + ry0) * w + rx0
            val src = y * rw
            for (x in 0 until rw) {
                if (windowDist2[src + x] <= grow2) roi[dst + x] = true
            }
        }

        val target = lab(doubleArrayOf(fill.r.toDouble(), fill.g.toDouble(), fill.b.toDouble()))
        fun fLab(t: Double): Double = if (t > 0.008856) cbrt(t) else 7.787 * t + 16.0 / 116.0
        fun near(rLin: Double, gLin: Double, bLin: Double): Boolean {
            val fy = fLab(0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin)
            val dl = 116.0 * fy - 16.0 - target[0]
            if (dl * dl >= 225.0) return false
            val fx = fLab((0.4124 * rLin + 0.3576 * gLin + 0.1805 * bLin) / 0.95047)
            val fz = fLab((0.0193 * rLin + 0.1192 * gLin + 0.9505 * bLin) / 1.08883)
            val da = 500.0 * (fx - fy) - target[1]
            val db = 200.0 * (fy - fz) - target[2]
            return dl * dl + da * da + db * db < 225.0
        }

        val cacheSize = 4096
        val cacheKey = IntArray(cacheSize) { -1 }
        val cacheVal = BooleanArray(cacheSize)
        val body = BooleanArray(n)
        for (y in ry0..ry1) {
            val row = y * w
            for (x in rx0..rx1) {
                val i = row + x
                if (!roi[i]) continue
                val r = crop.rgb[3 * i].toInt() and 0xFF
                val g = crop.rgb[3 * i + 1].toInt() and 0xFF
                val b = crop.rgb[3 * i + 2].toInt() and 0xFF
                val key = (r shl 16) or (g shl 8) or b
                val slot = ((r * 7) xor (g * 61) xor (b * 509) xor ((r xor g) shl 4)) and (cacheSize - 1)
                if (cacheKey[slot] == key) {
                    body[i] = cacheVal[slot]
                } else {
                    val v = near(linearTable[r], linearTable[g], linearTable[b])
                    cacheKey[slot] = key
                    cacheVal[slot] = v
                    body[i] = v
                }
            }
        }

        val stack = ArrayList<Int>()
        for (y in ry0..ry1) {
            val row = y * w
            for (x in rx0..rx1) {
                val i = row + x
                if (!body[i]) continue
                if (x == 0 || y == 0 || x == w - 1 || y == h - 1 ||
                    !roi[i - 1] || !roi[i + 1] || !roi[i - w] || !roi[i + w]
                ) {
                    body[i] = false
                    stack.add(i)
                }
            }
        }
        while (stack.isNotEmpty()) {
            val i = stack.removeAt(stack.size - 1)
            val x = i % w
            if (x > 0 && body[i - 1]) { body[i - 1] = false; stack.add(i - 1) }
            if (x < w - 1 && body[i + 1]) { body[i + 1] = false; stack.add(i + 1) }
            if (i >= w && body[i - w]) { body[i - w] = false; stack.add(i - w) }
            if (i + w < n && body[i + w]) { body[i + w] = false; stack.add(i + w) }
        }

        var bodyCount = 0
        var covered = 0
        var bx0 = w
        var by0 = h
        var bx1 = -1
        var by1 = -1
        for (y in ry0..ry1) {
            val row = y * w
            for (x in rx0..rx1) {
                val i = row + x
                if (!body[i]) continue
                bodyCount++
                if (crop.lines[i]) covered++
                if (x < bx0) bx0 = x
                if (x > bx1) bx1 = x
                if (y < by0) by0 = y
                by1 = y
            }
        }
        if (bodyCount < 30) return null

        val ox = bx0 - 1
        val oy = by0 - 1
        val bw = bx1 - bx0 + 3
        val bh = by1 - by0 + 3
        val outside = BooleanArray(bw * bh)
        for (y in 0 until bh) {
            val src = (y + oy) * w + ox
            val dst = y * bw
            for (x in 0 until bw) {
                outside[dst + x] = !body[src + x]
            }
        }
        val d2 = squaredDistance(outside, bw, bh)
        val ridge = ArrayList<Double>()
        for (y in 1 until bh - 1) {
            for (x in 1 until bw - 1) {
                val idx = y * bw + x
                if (outside[idx]) continue
                val d = d2[idx]
                var top = true
                for (dy in -1..1) {
                    if (!top) break
                    val rOff = (y + dy) * bw
                    for (dx in -1..1) {
                        if (d2[rOff + x + dx] > d) {
                            top = false
                            break
                        }
                    }
                }
                if (top) ridge.add(2.0 * sqrt(d.toDouble()))
            }
        }
        if (ridge.isEmpty()) return null
        ridge.sort()
        val q = 0.75 * (ridge.size - 1).toDouble()
        val lo = q.toInt()
        val hi = min(ridge.size - 1, lo + 1)
        val p75 = ridge[lo] + (ridge[hi] - ridge[lo]) * (q - lo.toDouble())
        return BoldMeasure(ridge = p75 / (font * s), cover = covered.toDouble() / lineCount.toDouble())
    }
}

internal object AidokuStyleConsistency {
    const val THRESHOLD = 15.0
    const val OUTLINE_MISMATCH = 40.0
    const val STROKE_WEIGHT = 0.5
    const val MINIMUM_CHARACTERS = 4

    fun deltaE(a: AidokuRGB, b: AidokuRGB): Double =
        AidokuStyleEstimator.deltaE(
            doubleArrayOf(a.r.toDouble(), a.g.toDouble(), a.b.toDouble()),
            doubleArrayOf(b.r.toDouble(), b.g.toDouble(), b.b.toDouble()),
        )

    fun distance(a: AidokuBlockStyle, b: AidokuBlockStyle): Double {
        var d = deltaE(a.textColor, b.textColor)
        val sa = a.strokeColor
        val sb = b.strokeColor
        d = when {
            sa != null && sb != null -> max(d, STROKE_WEIGHT * deltaE(sa, sb))
            sa == null && sb == null -> d
            else -> max(d, OUTLINE_MISMATCH)
        }
        return d
    }

    fun unify(all: List<AidokuBlockStyle>, characters: List<Int>): List<AidokuBlockStyle> {
        val members = all.indices.filter { characters[it] >= MINIMUM_CHARACTERS }
        val unified = unify(members.map { all[it] })
        val result = all.toMutableList()
        for (k in members.indices) result[members[k]] = unified[k]
        return result
    }

    fun unify(styles: List<AidokuBlockStyle>): List<AidokuBlockStyle> {
        val n = styles.size
        if (n < 2) return styles
        val d = DoubleArray(n * n)
        for (i in 0 until n) {
            for (j in (i + 1) until n) {
                val v = distance(styles[i], styles[j])
                d[i * n + j] = v
                d[j * n + i] = v
            }
        }
        val groups = MutableList(n) { arrayListOf(it) }
        while (true) {
            var best = Double.POSITIVE_INFINITY
            var pairA = -1
            var pairB = -1
            for (a in groups.indices) {
                for (b in (a + 1) until groups.size) {
                    var link = 0.0
                    for (i in groups[a]) {
                        for (j in groups[b]) {
                            val v = d[i * n + j]
                            if (v > link) link = v
                        }
                    }
                    if (link <= THRESHOLD && link < best) {
                        best = link
                        pairA = a
                        pairB = b
                    }
                }
            }
            if (pairA < 0) break
            groups[pairA].addAll(groups[pairB])
            groups.removeAt(pairB)
        }
        val result = styles.toMutableList()
        for (group in groups) {
            if (group.size < 2) continue
            val outlined = group.filter { styles[it].strokeColor != null }
            val fillIdx = medoid(group) { a, b -> d[a * n + b] } ?: group[0]
            val strokeIdx = if (2 * outlined.size >= group.size) {
                medoid(outlined) { a, b -> deltaE(styles[a].strokeColor!!, styles[b].strokeColor!!) }
            } else {
                null
            }
            val ratio = AidokuResources.median(
                outlined.map { styles[it].strokeWidth / max(1.0, styles[it].fontPixels) },
            )
            for (idx in group) {
                val base = result[idx]
                result[idx] = if (strokeIdx != null) {
                    base.copy(
                        textColor = styles[fillIdx].textColor,
                        strokeColor = styles[strokeIdx].strokeColor,
                        strokeWidth = ratio * styles[idx].fontPixels,
                    )
                } else {
                    base.copy(
                        textColor = styles[fillIdx].textColor,
                        strokeColor = null,
                        strokeWidth = 0.0,
                    )
                }
            }
        }
        return result
    }

    private fun medoid(members: List<Int>, dist: (Int, Int) -> Double): Int? {
        var bestIdx: Int? = null
        var best = Double.POSITIVE_INFINITY
        for (i in members) {
            var total = 0.0
            for (j in members) total += dist(i, j)
            if (total < best) {
                best = total
                bestIdx = i
            }
        }
        return bestIdx
    }
}
