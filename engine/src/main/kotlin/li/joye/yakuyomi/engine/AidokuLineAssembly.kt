package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import li.joye.yakuyomi.engine.AidokuResources.toStringList
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineLineAssembly.swift` (Stage S2b).
 * Joins detector fragments of one text column or row using `PipelineLineJoin.json`
 * (22 scale-free features, greedy highest-probability merge first while `p >= threshold`).
 */
internal object AidokuLineAssembly {
    private const val MAXIMUM_GAP = 1.5
    private const val MINIMUM_OVERLAP = 0.60
    private const val MAXIMUM_RATIO = 1.8
    private const val ASPECT = 1.25
    private const val NESTING = 0.5
    private const val BALLOON_INSIDE = 0.5
    private const val BALLOON_OUTSIDE = 0.15
    private const val BALLOON_MINIMUM_SCORE = 0.40
    private const val TEXT_MINIMUM_SCORE = 0.30

    private const val GATE_RATIO = 5.0
    private const val GATE_GAP = 3.0
    private const val GATE_OVERLAP = 0.3
    private const val GATE_NESTING = 1.0
    private const val GATE_ASPECT = 4.0

    // Staircase paragraph break guard (Aidoku commit f8cd14a9).
    private const val BREAK_REACH = 1.2
    private const val BREAK_LEVEL = 1.5
    private const val BREAK_NEAR = 0.8
    private const val BREAK_LENGTH = 2.0

    internal class Model(
        val features: List<String>,
        val threshold: Double,
        val mean: DoubleArray,
        val scale: DoubleArray,
        val weights: DoubleArray,
        val bias: Double,
    )

    internal val sharedModel: Model? by lazy {
        val json = AidokuResources.readJsonObject("PipelineLineJoin") ?: return@lazy null
        val features = json.getJSONArray("features").toStringList()
        val mean = json.getJSONArray("mean").toDoubleArray()
        val scale = json.getJSONArray("scale").toDoubleArray()
        val weights = json.getJSONArray("weights").toDoubleArray()
        if (mean.size != features.size || scale.size != features.size || weights.size != features.size) {
            return@lazy null
        }
        Model(
            features = features,
            threshold = json.getDouble("threshold"),
            mean = mean,
            scale = scale,
            weights = weights,
            bias = json.getDouble("bias"),
        )
    }

    private class Item(
        val line: AidokuLine,
        val owner: Int?,
        val flags: BooleanArray,
        val scores: DoubleArray,
        val members: IntArray,
    )

    private class JoinScore(val probability: Double, val vertical: Boolean)

    private class SideNeighbor(val distance: Double, val box: AidokuRect)

    private class CandidatePair(
        val gap: Double,
        val i: Int,
        val j: Int,
    ) {
        fun precedes(other: CandidatePair): Boolean = when {
            gap != other.gap -> gap < other.gap
            i != other.i -> i < other.i
            else -> j < other.j
        }
    }

    private class Axis(
        a: AidokuRect,
        b: AidokuRect,
        val vertical: Boolean,
    ) {
        val tA: Double = if (vertical) a.width else a.height
        val tB: Double = if (vertical) b.width else b.height
        val lA: Double = if (vertical) a.height else a.width
        val lB: Double = if (vertical) b.height else b.width
        val co: Double = if (vertical) {
            min(a.maxX, b.maxX) - max(a.minX, b.minX)
        } else {
            min(a.maxY, b.maxY) - max(a.minY, b.minY)
        }
        val gap: Double = if (vertical) {
            max(a.minY, b.minY) - min(a.maxY, b.maxY)
        } else {
            max(a.minX, b.minX) - min(a.maxX, b.maxX)
        }
        val t: Double get() = min(tA, tB)
        val normalizedGap: Double get() = max(gap, 0.0) / t
    }

    fun assemble(
        lines: List<AidokuLine>,
        layout: List<AidokuLayoutRegion>,
        model: Model? = sharedModel,
    ): List<AidokuLine> {
        if (lines.size <= 1 || model == null) return lines
        val balloons = layout
            .filter { it.kind == AidokuLayoutKind.BALLOON && it.score >= BALLOON_MINIMUM_SCORE }
            .map { it.bounds }
            .filter { !it.isEmpty }
        val texts = layout
            .filter { it.kind == AidokuLayoutKind.TEXT && it.score >= TEXT_MINIMUM_SCORE }
            .map { it.bounds }
            .filter { !it.isEmpty }

        val fragments = Array(lines.size) { lines[it].bounds }
        val items = Array(lines.size) { idx ->
            val line = lines[idx]
            Item(
                line = line,
                owner = owner(line.bounds, balloons),
                flags = booleanArrayOf(line.vertical),
                scores = doubleArrayOf(line.detectionScore.toDouble()),
                members = intArrayOf(idx),
            )
        }
        val alive = BooleanArray(items.size) { true }
        val pairs = ArrayList<CandidatePair>()

        fun admissible(i: Int, j: Int): CandidatePair? {
            val score = probability(model, items[i], items[j], balloons, texts) ?: return null
            if (score.probability < model.threshold) return null
            if (paragraphBreak(items[i], items[j], score.vertical, fragments)) return null
            return CandidatePair(gap = 1.0 - score.probability, i = i, j = j)
        }

        for (i in items.indices) {
            for (j in i + 1 until items.size) {
                admissible(i, j)?.let { pairs.add(it) }
            }
        }

        while (pairs.isNotEmpty()) {
            var best = pairs[0]
            for (idx in 1 until pairs.size) {
                val pair = pairs[idx]
                if (pair.precedes(best)) best = pair
            }
            val a = items[best.i]
            val b = items[best.j]
            val box = a.line.bounds.union(b.line.bounds)
            val merged = a.line.copy(
                polygon = box.corners(),
                bounds = box,
                vertical = box.height >= box.width,
                detectionScore = max(a.line.detectionScore, b.line.detectionScore),
            )
            items[best.i] = Item(
                line = merged,
                owner = owner(box, balloons),
                flags = a.flags + b.flags,
                scores = a.scores + b.scores,
                members = a.members + b.members,
            )
            alive[best.j] = false
            pairs.removeAll { it.i == best.i || it.j == best.i || it.i == best.j || it.j == best.j }
            for (other in items.indices) {
                if (!alive[other] || other == best.i) continue
                val pair = if (other < best.i) admissible(other, best.i) else admissible(best.i, other)
                if (pair != null) pairs.add(pair)
            }
        }

        val out = ArrayList<AidokuLine>(items.size)
        for (i in items.indices) {
            if (alive[i]) out.add(items[i].line)
        }
        return out
    }

    private fun probability(
        model: Model,
        a: Item,
        b: Item,
        balloons: List<AidokuRect>,
        texts: List<AidokuRect>,
    ): JoinScore? {
        val f = features(a, b, balloons, texts) ?: return null
        var z = 0.0
        for (k in f.indices) {
            z += (f[k] - model.mean[k]) / model.scale[k] * model.weights[k]
        }
        z += model.bias
        return JoinScore(1.0 / (1.0 + exp(-z)), f[0] == 1.0)
    }

    private fun paragraphBreak(
        x: Item,
        y: Item,
        vertical: Boolean,
        fragments: Array<AidokuRect>,
    ): Boolean {
        fun start(r: AidokuRect) = if (vertical) r.minY else r.minX
        fun end(r: AidokuRect) = if (vertical) r.maxY else r.maxX
        fun low(r: AidokuRect) = if (vertical) r.minX else r.minY
        fun high(r: AidokuRect) = if (vertical) r.maxX else r.maxY

        val a = x.line.bounds
        val b = y.line.bounds
        val u: AidokuRect
        val l: AidokuRect
        if (start(a) <= start(b)) {
            u = a
            l = b
        } else {
            u = b
            l = a
        }
        val t = min(high(u) - low(u), high(l) - low(l))
        if (t <= 0.0) return false
        val lo = min(low(u), low(l))
        val hi = max(high(u), high(l))
        val members = HashSet<Int>((x.members.size + y.members.size) * 2).apply {
            for (m in x.members) add(m)
            for (m in y.members) add(m)
        }
        val side0 = ArrayList<SideNeighbor>()
        val side1 = ArrayList<SideNeighbor>()
        for (index in fragments.indices) {
            if (index in members) continue
            val box = fragments[index]
            if (high(box) > lo && low(box) < hi) continue
            val before = high(box) <= lo
            val distance = (if (before) lo - high(box) else low(box) - hi) / t
            if (distance <= BREAK_REACH) {
                (if (before) side0 else side1).add(SideNeighbor(distance, box))
            }
        }
        fun occupied(side: List<SideNeighbor>, from: Double, to: Double): Boolean =
            side.any { min(end(it.box), to) - max(start(it.box), from) > 0.0 }

        val sides = arrayOf(side0, side1)
        for (s in 0..1) {
            val near = sides[s]
            val far = sides[1 - s]
            var closest = Double.POSITIVE_INFINITY
            for (n in near) {
                val thickness = high(n.box) - low(n.box)
                if (abs(start(n.box) - start(l)) <= BREAK_LEVEL * t &&
                    thickness > 0.0 &&
                    max(thickness, t) <= MAXIMUM_RATIO * min(thickness, t) &&
                    n.distance < closest
                ) {
                    closest = n.distance
                }
            }
            if (!closest.isFinite()) continue
            if (occupied(near, start(u), end(u)) || occupied(far, start(l), end(l))) continue
            return closest <= BREAK_NEAR && min(end(u) - start(u), end(l) - start(l)) / t >= BREAK_LENGTH
        }
        return false
    }

    private fun bestAxis(
        a: AidokuRect,
        b: AidokuRect,
        ratio: Double,
        gap: Double,
        overlap: Double,
        nesting: Double,
        aspect: Double,
    ): Axis? {
        var best: Axis? = null
        for (vertical in booleanArrayOf(true, false)) {
            val g = Axis(a, b, vertical)
            val t = g.t
            if (t <= 0.0 ||
                max(g.tA, g.tB) > ratio * t ||
                g.co < overlap * t ||
                g.gap > gap * t ||
                g.gap < -nesting * min(g.lA, g.lB) ||
                g.lA * aspect < g.tA ||
                g.lB * aspect < g.tB
            ) {
                continue
            }
            if (best == null || g.normalizedGap < best.normalizedGap) {
                best = g
            }
        }
        return best
    }

    private fun features(
        x: Item,
        y: Item,
        balloons: List<AidokuRect>,
        texts: List<AidokuRect>,
    ): DoubleArray? {
        val a = x.line.bounds
        val b = y.line.bounds
        val g = bestAxis(
            a = a,
            b = b,
            ratio = GATE_RATIO,
            gap = GATE_GAP,
            overlap = GATE_OVERLAP,
            nesting = GATE_NESTING,
            aspect = GATE_ASPECT,
        ) ?: return null
        val v = g.vertical
        val thick = max(g.tA, g.tB)
        val thinLength = if (g.tA <= g.tB) g.lA else g.lB
        val thickLength = if (g.tA <= g.tB) g.lB else g.lA
        val centreA = if (v) 0.5 * (a.minX + a.maxX) else 0.5 * (a.minY + a.maxY)
        val centreB = if (v) 0.5 * (b.minX + b.maxX) else 0.5 * (b.minY + b.maxY)

        val totalFlags = x.flags.size + y.flags.size
        var matchingFlags = 0
        for (flag in x.flags) if (flag == v) matchingFlags++
        for (flag in y.flags) if (flag == v) matchingFlags++
        val agree = matchingFlags.toDouble() / totalFlags.toDouble()

        var minScore = Double.POSITIVE_INFINITY
        var maxScore = Double.NEGATIVE_INFINITY
        for (s in x.scores) {
            if (s < minScore) minScore = s
            if (s > maxScore) maxScore = s
        }
        for (s in y.scores) {
            if (s < minScore) minScore = s
            if (s > maxScore) maxScore = s
        }
        if (!minScore.isFinite()) minScore = 0.0
        if (!maxScore.isFinite()) maxScore = 0.0

        val relation = when {
            x.owner == null && y.owner == null -> 0.0
            x.owner != null && y.owner != null -> if (x.owner == y.owner) 1.0 else 3.0
            else -> 2.0
        }
        val layoutOk = layoutAllows(x, y, balloons)
        var shared = 0.0
        for (textRect in texts) {
            val c = min(coverage(a, textRect), coverage(b, textRect))
            if (c > shared) shared = c
        }
        val rule = joinGap(a, b) != null && layoutOk
        val union = a.union(b)
        val length = if (v) union.height else union.width
        val width = if (v) union.width else union.height

        return doubleArrayOf(
            if (v) 1.0 else 0.0,
            thick / g.t,
            g.gap / g.t,
            g.co / g.t,
            g.co / thick,
            abs(centreA - centreB) / g.t,
            thinLength / g.t,
            thickLength / thick,
            thinLength / thick,
            min(g.lA / g.tA, g.lB / g.tB),
            max(g.lA / g.tA, g.lB / g.tB),
            agree,
            minScore,
            maxScore,
            relation,
            if (layoutOk) 1.0 else 0.0,
            shared,
            if (rule) 1.0 else 0.0,
            totalFlags.toDouble(),
            length / max(1e-9, width),
            g.gap / thick,
            -g.gap / max(1e-9, min(g.lA, g.lB)),
        )
    }

    fun joinGap(a: AidokuRect, b: AidokuRect): Double? = bestAxis(
        a = a,
        b = b,
        ratio = MAXIMUM_RATIO,
        gap = MAXIMUM_GAP,
        overlap = MINIMUM_OVERLAP,
        nesting = NESTING,
        aspect = ASPECT,
    )?.normalizedGap

    private fun layoutAllows(a: Item, b: Item, balloons: List<AidokuRect>): Boolean {
        val oa = a.owner
        val ob = b.owner
        return when {
            oa != null && ob != null -> oa == ob
            oa != null -> coverage(b.line.bounds, balloons[oa]) >= BALLOON_OUTSIDE
            ob != null -> coverage(a.line.bounds, balloons[ob]) >= BALLOON_OUTSIDE
            else -> true
        }
    }

    private fun owner(box: AidokuRect, balloons: List<AidokuRect>): Int? {
        var best: Int? = null
        var bestCoverage = 0.0
        for (index in balloons.indices) {
            val value = coverage(box, balloons[index])
            if (value > bestCoverage) {
                bestCoverage = value
                best = index
            }
        }
        return if (bestCoverage >= BALLOON_INSIDE) best else null
    }

    fun coverage(box: AidokuRect, region: AidokuRect): Double {
        if (box.width <= 0.0 || box.height <= 0.0) return 0.0
        val w = max(0.0, min(box.maxX, region.maxX) - max(box.minX, region.minX))
        val h = max(0.0, min(box.maxY, region.maxY) - max(box.minY, region.minY))
        return (w * h) / (box.width * box.height)
    }
}
