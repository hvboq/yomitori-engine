package li.joye.yakuyomi.engine

import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt

internal const val OCR_MAX_TIME_STEPS = 2048

/** A capacity error is not an empty OCR result: callers must keep the page retryable. */
internal class OcrInputTooLong(width: Long) : IllegalArgumentException(
    "OCR input exceeds model capacity: width=$width, maximum time steps=$OCR_MAX_TIME_STEPS",
)

/** Check before warp/CHW allocation; Long arithmetic also rejects overflowing width sums. */
internal fun checkedOcrInputWidth(stripWidth: Int, rightMargin: Int): Int {
    require(stripWidth > 0 && rightMargin >= 0) { "Invalid OCR input dimensions" }
    val width = stripWidth.toLong() + rightMargin
    if (width / 4 - 1 > OCR_MAX_TIME_STEPS) throw OcrInputTooLong(width)
    return width.toInt()
}

/**
 * Compute target warp bitmap dimensions for a sorted 4-point quad.
 * Returns null for degenerate/collinear quads before capacity checks can divide by zero;
 * non-degenerate overlong strips still throw [OcrInputTooLong].
 */
internal fun computeWarpStripSize(
    pts: List<Pt>,
    isV: Boolean,
    th: Int,
    horizontalContextPolicy: HorizontalOcrContextPolicy,
): Pair<Int, Int>? {
    val p1x = (pts[0].x + pts[1].x) / 2f
    val p1y = (pts[0].y + pts[1].y) / 2f
    val p2x = (pts[2].x + pts[3].x) / 2f
    val p2y = (pts[2].y + pts[3].y) / 2f
    val p3x = (pts[1].x + pts[2].x) / 2f
    val p3y = (pts[1].y + pts[2].y) / 2f
    val p4x = (pts[3].x + pts[0].x) / 2f
    val p4y = (pts[3].y + pts[0].y) / 2f
    val vLen = hypot((p2x - p1x).toDouble(), (p2y - p1y).toDouble()).toFloat()
    val hLen = hypot((p4x - p3x).toDouble(), (p4y - p3y).toDouble()).toFloat()
    if (!vLen.isFinite() || !hLen.isFinite() || vLen < 1e-3f || hLen < 1e-3f) return null
    val ratio = vLen / hLen
    if (!ratio.isFinite() || ratio <= 0f) return null

    val w: Int
    val h: Int
    if (!isV) {
        h = max(th, 2)
        w = max((th / ratio).roundToInt(), 2)
    } else {
        w = max(th, 2)
        h = max((th * ratio).roundToInt(), 2)
    }
    // Vertical rotation makes h the strip width. Reject before bitmap/warp allocation;
    // shrinking an overlong strip would silently discard recognition detail.
    if (isV) checkedOcrInputWidth(h, 32) else horizontalOcrRightMargin(w, horizontalContextPolicy)
    return w to h
}
