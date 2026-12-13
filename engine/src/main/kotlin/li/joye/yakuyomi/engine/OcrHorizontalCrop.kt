package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.hypot

/**
 * The supplied legacy quad is the existing expanded, clamped result, in its original point order.
 * Uniform, vertical, non-base4 and recovery paths return that exact list without new validation.
 * Only configured pad4 and attempt4 can be the diagnostic's first crop; base0's recovery4 is excluded.
 * Direction comes from the caller's actual sortPnts, never a second direction classifier.
 */
internal fun selectHorizontalOcrCropQuad(
    sourceQuad: List<Pt>,
    legacyQuad: List<Pt>,
    configuredStripPad: Int,
    attemptPad: Int,
    pageWidth: Int,
    pageHeight: Int,
    policy: HorizontalOcrCropPolicy,
    orderQuad: (List<Pt>) -> Pair<List<Pt>, Boolean>,
): List<Pt> {
    if (policy == HorizontalOcrCropPolicy.UNIFORM || configuredStripPad != 4 || attemptPad != 4) return legacyQuad
    if (!nondegenerateCropQuad(legacyQuad)) return legacyQuad
    val (legacyOrdered, legacyIsVertical) = orderQuad(legacyQuad)
    if (legacyIsVertical) return legacyQuad
    val candidate = horizontalDiagnosticCropCandidate(sourceQuad, legacyOrdered, pageWidth, pageHeight)
        ?: return legacyQuad
    if (orderQuad(candidate).second) return legacyQuad
    return candidate
}

/** Build once from source geometry, not from the already expanded legacy crop. */
@OptIn(InternalEngineApi::class)
private fun horizontalDiagnosticCropCandidate(
    sourceQuad: List<Pt>,
    legacyOrdered: List<Pt>,
    pageWidth: Int,
    pageHeight: Int,
): List<Pt>? {
    if (pageWidth <= 0 || pageHeight <= 0 || sourceQuad.size != 4 ||
        sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() } || !nondegenerateCropQuad(legacyOrdered)
    ) return null
    if (Geometry.convexHull(sourceQuad).size != 4) return null
    val rect = Geometry.minAreaRect(sourceQuad) ?: return null
    if (listOf(rect.cx, rect.cy, rect.ux, rect.uy, rect.w, rect.h).any { !it.isFinite() } ||
        rect.w <= 0f || rect.h <= 0f
    ) return null
    // Ordered legacy horizontal quad is LT, RT, RB, LB. Its clamped reading axis is authoritative.
    val dx = ((legacyOrdered[1].x - legacyOrdered[0].x) + (legacyOrdered[2].x - legacyOrdered[3].x)) / 2.0
    val dy = ((legacyOrdered[1].y - legacyOrdered[0].y) + (legacyOrdered[2].y - legacyOrdered[3].y)) / 2.0
    val length = hypot(dx, dy)
    if (!length.isFinite() || length <= 0.0) return null
    val alignmentU = abs(rect.ux * dx / length + rect.uy * dy / length)
    val alignmentV = abs(-rect.uy * dx / length + rect.ux * dy / length)
    // Numerical alignment ties supply no evidence for selecting one local axis over the other.
    if (!alignmentU.isFinite() || !alignmentV.isFinite() || abs(alignmentU - alignmentV) <= 1e-6) return null
    val padU = if (alignmentU > alignmentV) 4f else 2f
    val padV = if (alignmentU > alignmentV) 2f else 4f
    val candidate = RotRect(rect.cx, rect.cy, rect.ux, rect.uy, rect.w + 2f * padU, rect.h + 2f * padV)
        .corners().map {
            Pt(it.x.coerceIn(0f, (pageWidth - 1).toFloat()), it.y.coerceIn(0f, (pageHeight - 1).toFloat()))
        }
    return candidate.takeIf(::nondegenerateCropQuad)
}

/** A clamped candidate must remain a finite, strictly convex four-corner crop. */
internal fun nondegenerateCropQuad(quad: List<Pt>): Boolean {
    if (quad.size != 4 || quad.any { !it.x.isFinite() || !it.y.isFinite() }) return false
    var sign = 0
    for (index in quad.indices) {
        val a = quad[index]
        val b = quad[(index + 1) % quad.size]
        val c = quad[(index + 2) % quad.size]
        val cross = (b.x.toDouble() - a.x) * (c.y.toDouble() - b.y) -
            (b.y.toDouble() - a.y) * (c.x.toDouble() - b.x)
        if (!cross.isFinite() || abs(cross) <= 1e-6) return false
        val next = if (cross > 0.0) 1 else -1
        if (sign != 0 && sign != next) return false
        sign = next
    }
    return true
}
