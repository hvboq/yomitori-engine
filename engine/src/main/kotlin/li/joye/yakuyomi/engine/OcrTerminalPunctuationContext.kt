package li.joye.yakuyomi.engine

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.abs
import kotlin.math.max

/** Preserve every legacy-valid width. A candidate-only capacity boundary selects16 before allocation. */
internal fun horizontalOcrRightMargin(stripWidth: Int, policy: HorizontalOcrContextPolicy): Int {
    checkedOcrInputWidth(stripWidth, 16)
    val requestedMargin = when (policy) {
        HorizontalOcrContextPolicy.LEGACY_16 -> 16
        HorizontalOcrContextPolicy.GUARDED_32 -> 32
        HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC -> 48
    }
    return if ((stripWidth.toLong() + requestedMargin) / 4 - 1 <= OCR_MAX_TIME_STEPS) requestedMargin else 16
}

internal data class OcrContextPrediction(val result: Pair<String, Float>, val rightMargin: Int)

/**
 * At most two context-selection forwards per crop: guarded32 or diagnostic48, then at most one
 * complete legacy16 fallback. This is not a bound on callers' body verification or crop recovery.
 * The fallback selects a model result; it never removes a character or chooses by confidence.
 * Callers perform their existing full-stop/body verification against the selected margin.
 */
internal suspend fun inferHorizontalOcrContext(
    policy: HorizontalOcrContextPolicy,
    stripWidth: Int,
    infer: suspend (Int) -> Pair<String, Float>,
    hasStemmedRing: () -> Boolean,
): OcrContextPrediction {
    currentCoroutineContext().ensureActive()
    val margin = horizontalOcrRightMargin(stripWidth, policy)
    val first = infer(margin)
    currentCoroutineContext().ensureActive()
    if (margin != 16 && first.first.endsWith("。") && hasStemmedRing()) {
        currentCoroutineContext().ensureActive()
        val legacy = infer(16)
        currentCoroutineContext().ensureActive()
        return OcrContextPrediction(legacy, 16)
    }
    return OcrContextPrediction(first, margin)
}

/**
 * Narrow evidence for an ambiguous terminal decoration: a closed low ring attached to a long thin
 * upper shaft, separated from the body. It is not a musical-note classifier. The original strip is
 * read only; its color/art/clipped/connected-to-body or broken shapes are not affirmative evidence.
 */
internal fun hasLowerTerminalRingWithUpperStem(pixels: IntArray, width: Int, height: Int): Boolean {
    if (height !in 16..128 || width <= 0 || width.toLong() * height != pixels.size.toLong() ||
        pixels.size > 1_048_576
    ) return false
    fun dark(index: Int, threshold: Int = 128): Boolean {
        val pixel = pixels[index]
        return pixel ushr 24 == 255 && (pixel ushr 16 and 255) < threshold &&
            (pixel ushr 8 and 255) < threshold && (pixel and 255) < threshold
    }
    var seed = -1
    for (x in width - 1 downTo 0) {
        val y = (0 until height).firstOrNull { dark(it * width + x) } ?: continue
        seed = y * width + x
        break
    }
    if (seed < 0) return false
    val roiLeft = max(0, seed % width - height * 2)
    val roiRight = minOf(width, seed % width + 3)
    val roiWidth = roiRight - roiLeft
    fun component(threshold: Int): IntArray? {
        val visited = BooleanArray(roiWidth * height)
        val queue = IntArray(height * height)
        var head = 0
        var count = 1
        queue[0] = seed
        visited[seed / width * roiWidth + seed % width - roiLeft] = true
        while (head < count) {
            val cell = queue[head++]
            val x = cell % width
            val y = cell / width
            for (dy in -1..1) for (dx in -1..1) {
                val nx = x + dx
                val ny = y + dy
                if (ny !in 0 until height || nx !in 0 until width) continue
                if (nx !in roiLeft until roiRight) {
                    if (dark(ny * width + nx, threshold)) return null
                    continue
                }
                val local = ny * roiWidth + nx - roiLeft
                if (visited[local]) continue
                visited[local] = true
                val next = ny * width + nx
                if (!dark(next, threshold)) continue
                if (count == queue.size) return null
                queue[count++] = next
            }
        }
        return queue.copyOf(count)
    }
    val core = component(128) ?: return false
    var left = width
    var right = -1
    var top = height
    var bottom = -1
    for (idx in core) {
        val x = idx % width
        val y = idx / width
        if (x < left) left = x
        if (x > right) right = x
        if (y < top) top = y
        if (y > bottom) bottom = y
    }
    val cw = right - left + 1
    val ch = bottom - top + 1
    if (left <= roiLeft || right >= width - 1 || top == 0 || bottom >= height - 1 ||
        cw < 4 || cw > height * 0.42f || ch < height * 0.6f || top > height * 0.3f
    ) return false
    val inCore = BooleanArray(cw * ch)
    for (idx in core) inCore[(idx / width - top) * cw + (idx % width - left)] = true
    fun isCore(x: Int, y: Int): Boolean =
        x in left..right && y in top..bottom && inCore[(y - top) * cw + (x - left)]
    var bodyTop = height
    var bodyBottom = -1
    var bodyRight = -1
    for (y in 0 until height) {
        val row = y * width
        for (x in 0 until width) {
            val index = row + x
            if (!dark(index) || isCore(x, y)) continue
            if (x in left..right) return false
            bodyTop = minOf(bodyTop, y)
            bodyBottom = maxOf(bodyBottom, y)
            bodyRight = maxOf(bodyRight, x)
        }
    }
    if (bodyBottom - bodyTop + 1 < height * 0.55f || abs(bottom - bodyBottom) > height * 0.18f ||
        bodyRight < height / 2 || left - bodyRight !in 2..(height * 0.6f).toInt()
    ) return false
    for (y in 0 until height) for (x in left..right) {
        val pixel = pixels[y * width + x]
        val r = pixel ushr 16 and 255
        val g = pixel ushr 8 and 255
        val b = pixel and 255
        if (pixel ushr 24 != 255 || maxOf(r, g, b) - minOf(r, g, b) > 24) return false
    }

    val exterior = BooleanArray(cw * ch)
    val queue = IntArray(cw * ch)
    var count = 0
    var head = 0
    fun enqueue(x: Int, y: Int) {
        if (x !in 0 until cw || y !in 0 until ch) return
        val local = y * cw + x
        if (exterior[local] || dark((top + y) * width + left + x)) return
        exterior[local] = true
        queue[count++] = local
    }
    for (x in 0 until cw) { enqueue(x, 0); enqueue(x, ch - 1) }
    for (y in 0 until ch) { enqueue(0, y); enqueue(cw - 1, y) }
    while (head < count) {
        val cell = queue[head++]
        val x = cell % cw
        val y = cell / cw
        enqueue(x - 1, y); enqueue(x + 1, y); enqueue(x, y - 1); enqueue(x, y + 1)
    }
    var hole = 0
    var brightHole = 0
    var holeTop = height
    for (y in 0 until ch) for (x in 0 until cw) {
        val index = (top + y) * width + left + x
        if (exterior[y * cw + x] || dark(index)) continue
        hole++
        holeTop = minOf(holeTop, top + y)
        val pixel = pixels[index]
        if ((pixel ushr 16 and 255) >= 200 && (pixel ushr 8 and 255) >= 200 && (pixel and 255) >= 200) brightHole++
    }
    if (hole < max(2, cw * ch / 30) || brightHole < hole * 0.7f || holeTop < top + ch * 0.5f) return false
    val rows = IntArray(ch)
    core.forEach { rows[it / width - top]++ }
    val maxShaftWidth = max(3, (cw * 0.4f).toInt())
    var stemBottom = top - 1
    for (y in top until holeTop) {
        if (rows[y - top] !in 1..maxShaftWidth) break
        stemBottom = y
    }
    val ringHeight = bottom - stemBottom
    if (stemBottom - top + 1 < height * 0.35f || ringHeight < 4 || ringHeight > height * 0.42f ||
        cw.toFloat() / ringHeight !in 0.65f..1.6f
    ) return false
    var stemMinX = width
    var stemMaxX = -1
    for (idx in core) {
        if (idx / width <= stemBottom) {
            val x = idx % width
            if (x < stemMinX) stemMinX = x
            if (x > stemMaxX) stemMaxX = x
        }
    }
    if (stemMaxX - stemMinX + 1 > maxShaftWidth) return false
    // A pale bridge, gray background or neighboring body is not an independently detached shape.
    val antialiased = component(250) ?: return false
    return antialiased.none {
        val x = it % width
        val y = it / width
        x !in left - 2..right + 2 || y !in top - 2..bottom + 2 || (dark(it) && !isCore(x, y))
    }
}
