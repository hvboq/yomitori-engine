package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * Exact Kotlin port of Aidoku V2 `NativeOCRDirectionGeometry` (`NativeOCRLocalCoordinates.swift`).
 *
 * Resolves an untyped 4-vertex detection polygon into a clockwise (top-left origin y-down) reading
 * quad `(TL, TR, BR, BL)` whose top edge points right (`dx > 0`) with minimal slope, keeping tilted
 * vertical columns' short edge on top without flattening or reshaping the quad.
 */
@InternalEngineApi
object AidokuDirectionGeometry {
    private const val EPS = 0.000001

    private fun turns(p: List<Pt>): DoubleArray = DoubleArray(4) { i ->
        val a = p[i]
        val b = p[(i + 1) and 3]
        val c = p[(i + 2) and 3]
        (b.x.toDouble() - a.x.toDouble()) * (c.y.toDouble() - b.y.toDouble()) -
            (b.y.toDouble() - a.y.toDouble()) * (c.x.toDouble() - b.x.toDouble())
    }

    private fun cycle(points: List<Pt>): List<Pt>? {
        if (points.size != 4 || !points.all { it.x.isFinite() && it.y.isFinite() }) return null
        val cross = turns(points)
        if (cross.all { it > EPS }) return points
        if (cross.all { it < -EPS }) return listOf(points[0], points[3], points[2], points[1])

        val cx = points.sumOf { it.x.toDouble() } / 4.0
        val cy = points.sumOf { it.y.toDouble() } / 4.0
        val sorted = points.sortedBy { atan2(it.y.toDouble() - cy, it.x.toDouble() - cx) }
        if (!turns(sorted).all { it > EPS }) return null
        val start = sorted.indexOf(points[0])
        if (start < 0) return null
        return List(4) { k -> sorted[(start + k) and 3] }
    }

    fun readingQuad(points: List<Pt>): List<Pt>? {
        val q = cycle(points) ?: return null
        val lengths = DoubleArray(4) { i ->
            val a = q[i]
            val b = q[(i + 1) and 3]
            hypot(b.x.toDouble() - a.x.toDouble(), b.y.toDouble() - a.y.toDouble())
        }
        val shortest = lengths.minOrNull() ?: return null
        if (!(shortest > 0.0)) return null

        var bestEdge = -1
        for (i in 0 until 4) {
            if (q[(i + 1) and 3].x.toDouble() - q[i].x.toDouble() <= 0.0) continue
            if (bestEdge < 0 || precedes(q, lengths, i, bestEdge)) {
                bestEdge = i
            }
        }
        if (bestEdge < 0) return null
        return List(4) { k -> q[(bestEdge + k) and 3] }
    }

    private fun precedes(q: List<Pt>, lengths: DoubleArray, a: Int, b: Int): Boolean {
        val aNext = (a + 1) and 3
        val bNext = (b + 1) and 3
        val slopeA = abs(q[aNext].y.toDouble() - q[a].y.toDouble()) / lengths[a]
        val slopeB = abs(q[bNext].y.toDouble() - q[b].y.toDouble()) / lengths[b]
        if (abs(slopeA - slopeB) > EPS) return slopeA < slopeB
        val midYA = q[a].y.toDouble() + q[aNext].y.toDouble()
        val midYB = q[b].y.toDouble() + q[bNext].y.toDouble()
        if (abs(midYA - midYB) > EPS) return midYA < midYB
        val midXA = q[a].x.toDouble() + q[aNext].x.toDouble()
        val midXB = q[b].x.toDouble() + q[bNext].x.toDouble()
        return midXA < midXB
    }
}
