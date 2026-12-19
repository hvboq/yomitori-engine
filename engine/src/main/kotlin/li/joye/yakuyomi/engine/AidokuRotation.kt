package li.joye.yakuyomi.engine

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * Port of Aidoku V2 `PipelineRotation.swift`:
 * each 4-point line quad votes with its longer opposite edge pair; a length-weighted
 * consensus near the median wins, and angles under 2.5 degrees are treated as upright.
 */
internal object AidokuRotation {
    const val AGREEMENT: Double = PI / 90.0
    const val MAXIMUM: Double = PI / 6.0
    const val MINIMUM: Double = PI / 72.0
    const val CONSENSUS: Double = 0.6

    private data class EdgeVote(val angle: Double, val length: Double)
    private data class Vote(val angle: Double, val weight: Double)

    /** Radians, positive clockwise in top-left page coordinates; 0.0 when upright or unclear. */
    fun angle(block: AidokuBlock): Double {
        val votes = ArrayList<Vote>(block.lines.size)
        for (line in block.lines) {
            val p = line.polygon
            if (p.size != 4) continue
            val edges = Array(4) { i ->
                val a = p[i]
                val b = p[(i + 1) % 4]
                val dx = (b.x - a.x).toDouble()
                val dy = (b.y - a.y).toDouble()
                val raw = atan2(dy, dx)
                // Fold into [-45, 45) degrees: text direction modulo quarter turns.
                var folded = (raw + PI / 4.0) % (PI / 2.0)
                if (folded < 0.0) folded += PI / 2.0
                EdgeVote(folded - PI / 4.0, hypot(dx, dy))
            }
            val firstIdx: Int
            val secondIdx: Int
            if (edges[0].length + edges[2].length >= edges[1].length + edges[3].length) {
                firstIdx = 0
                secondIdx = 2
            } else {
                firstIdx = 1
                secondIdx = 3
            }
            val first = edges[firstIdx]
            val second = edges[secondIdx]
            if (abs(first.angle - second.angle) > AGREEMENT) continue
            val value = 0.5 * (first.angle + second.angle)
            if (!(abs(value) <= MAXIMUM)) continue // NaN fails too
            votes.add(Vote(value, first.length + second.length))
        }
        var total = 0.0
        for (v in votes) total += v.weight
        if (total <= 0.0) return 0.0

        val sorted = votes.sortedBy { it.angle }
        var running = 0.0
        var median = 0.0
        for (vote in sorted) {
            running += vote.weight
            if (running * 2.0 >= total) {
                median = vote.angle
                break
            }
        }
        var nearWeight = 0.0
        var nearSum = 0.0
        for (vote in votes) {
            if (abs(vote.angle - median) <= AGREEMENT) {
                nearWeight += vote.weight
                nearSum += vote.angle * vote.weight
            }
        }
        if (nearWeight < total * CONSENSUS) return 0.0
        val mean = nearSum / nearWeight
        return if (abs(mean) < MINIMUM) 0.0 else mean
    }

    /** Axis-aligned bounds of [rect] rotated by [angle] radians about its centre. */
    fun bounds(rect: AidokuRect, angle: Double): AidokuRect {
        if (angle == 0.0) return rect
        val c = abs(cos(angle))
        val s = abs(sin(angle))
        val w = rect.width * c + rect.height * s
        val h = rect.width * s + rect.height * c
        return AidokuRect.fromXYWH(rect.midX - w * 0.5, rect.midY - h * 0.5, w, h)
    }

    /** Largest unrotated extent whose rotation by [angle] fits `(width, height)`, or null if too narrow. */
    fun inscribed(width: Double, height: Double, angle: Double): Pair<Double, Double>? {
        val c = abs(cos(angle))
        val s = abs(sin(angle))
        val d = c * c - s * s
        if (d <= 0.2) return null
        val w = (width * c - height * s) / d
        val h = (height * c - width * s) / d
        return if (w >= 1.0 && h >= 1.0) w to h else null
    }
}
