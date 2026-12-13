package li.joye.yakuyomi.engine

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

internal data class ReflowColumn(val index: Int, val bounds: PixelBounds, val text: String)
internal data class ReflowArea(val members: Set<Int>, val bounds: PixelBounds, val text: String)

internal const val REFLOW_WHITE_MIN_CHANNEL = 245
internal const val REFLOW_WHITE_MAX_CHROMA = 8

/**
 * Opaque white / warm-white balloon interior predicate harmonized with
 * VerticalBalloonGrouping (min channel >= 245, chroma <= 8). Accepts real digital/scanned
 * off-white balloons (AVIF/JPEG noise, cream paper, flat-filled off-white) while rejecting
 * semi-transparent pixels, screentone dots, pale shading, and colored artwork.
 */
internal fun isReflowClearWhite(argb: Int): Boolean {
    if ((argb ushr 24) != 255) return false
    val r = (argb ushr 16) and 255
    val g = (argb ushr 8) and 255
    val b = argb and 255
    val minChannel = minOf(r, g, b)
    val maxChannel = maxOf(r, g, b)
    return minChannel >= REFLOW_WHITE_MIN_CHANNEL && maxChannel - minChannel <= REFLOW_WHITE_MAX_CHROMA
}

internal data class WallScan(val edgeX: Int, val hitWall: Boolean)

internal interface ReflowClearScanner {
    fun isRectClear(box: PixelBounds): Boolean

    /**
     * Scan leftwards from [startX] (exclusive) down to [minX] (inclusive) within [top, bottom).
     * Returns `WallScan(edgeX, hitWall)`: `edgeX` is the leftmost clear column `>= minX`
     * before either an obstacle or a non-clear pixel at `edgeX - 1`.
     */
    fun scanLeft(startX: Int, minX: Int, top: Int, bottom: Int, isBlockedX: (Int) -> Boolean): WallScan

    /**
     * Scan rightwards from [startX] (inclusive) up to [maxX] (exclusive) within [top, bottom).
     * Returns `WallScan(edgeX, hitWall)`: `edgeX` is the exclusive right edge `<= maxX`
     * before either an obstacle or a non-clear pixel at `edgeX`.
     */
    fun scanRight(startX: Int, maxX: Int, top: Int, bottom: Int, isBlockedX: (Int) -> Boolean): WallScan
}

/**
 * Conservative horizontal reflow on an already cleaned page. No flood fill or inferred balloon
 * contour: the source box and every pixel in the chosen rectangular band must be clear, and opaque
 * boundaries must stop both horizontal searches. Three bounded, centred heights allow oval balloons
 * to use their wider middle. Uncertain/art/dark/open backgrounds retain the original layout.
 */
internal fun planBubbleReflow(
    columns: List<ReflowColumn>,
    obstacles: Map<Int, PixelBounds>,
    width: Int,
    height: Int,
    clear: (PixelBounds) -> Boolean,
): List<ReflowArea> = planBubbleReflow(
    columns = columns,
    obstacles = obstacles,
    width = width,
    height = height,
    scanner = object : ReflowClearScanner {
        override fun isRectClear(box: PixelBounds): Boolean = clear(box)

        override fun scanLeft(
            startX: Int,
            minX: Int,
            top: Int,
            bottom: Int,
            isBlockedX: (Int) -> Boolean,
        ): WallScan {
            var left = startX
            while (left > minX) {
                val x = left - 1
                if (isBlockedX(x)) return WallScan(left, hitWall = false)
                if (!clear(PixelBounds(x, top, left, bottom))) return WallScan(left, hitWall = true)
                left--
            }
            return WallScan(left, hitWall = false)
        }

        override fun scanRight(
            startX: Int,
            maxX: Int,
            top: Int,
            bottom: Int,
            isBlockedX: (Int) -> Boolean,
        ): WallScan {
            var right = startX
            while (right < maxX) {
                if (isBlockedX(right)) return WallScan(right, hitWall = false)
                if (!clear(PixelBounds(right, top, right + 1, bottom))) return WallScan(right, hitWall = true)
                right++
            }
            return WallScan(right, hitWall = false)
        }
    },
)

internal fun planBubbleReflow(
    columns: List<ReflowColumn>,
    obstacles: Map<Int, PixelBounds>,
    width: Int,
    height: Int,
    scanner: ReflowClearScanner,
): List<ReflowArea> {
    fun intersects(a: PixelBounds, b: PixelBounds) =
        a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
    fun union(a: PixelBounds, b: PixelBounds) = PixelBounds(
        min(a.left, b.left), min(a.top, b.top), max(a.right, b.right), max(a.bottom, b.bottom),
    )
    fun blocked(box: PixelBounds, members: Set<Int>) = obstacles.any { (index, other) ->
        index !in members && intersects(box, other)
    }
    fun within(box: PixelBounds) = box.left >= 0 && box.top >= 0 && box.right <= width && box.bottom <= height
    fun adjacent(a: PixelBounds, b: PixelBounds): Boolean {
        val overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
        val gap = max(a.left, b.left) - min(a.right, b.right)
        return overlap >= min(a.bottom - a.top, b.bottom - b.top) * 0.65f &&
            gap >= 0 && gap <= max(a.width, b.width) * 1.5f &&
            max(a.width, b.width) <= min(a.width, b.width) * 1.6f
    }
    val plans = ArrayList<ReflowArea>()
    val consumed = HashSet<Int>()
    for (seed in columns.sortedByDescending { it.bounds.right }) {
        if (seed.index in consumed || !within(seed.bounds)) continue
        val group = arrayListOf(seed)
        var box = seed.bounds
        // Small bounded groups prevent a chain of distant captions from becoming one paragraph.
        while (group.size < 8) {
            val next = columns.filter { it.index !in consumed && it !in group }
                .sortedBy { kotlin.math.abs(it.bounds.left - box.left) }
                .firstOrNull { candidate ->
                    val joined = union(box, candidate.bounds)
                    val members = group.map { it.index }.toSet() + candidate.index
                    group.any { adjacent(it.bounds, candidate.bounds) } && within(joined) &&
                        !blocked(joined, members) && scanner.isRectClear(joined)
                } ?: break
            group.add(next)
            box = union(box, next.bounds)
        }
        val members = group.map { it.index }.toSet()
        if (blocked(box, members) || !scanner.isRectClear(box)) continue
        val limit = group.maxOf { it.bounds.width } * 4
        val inset = (group.maxOf { it.bounds.width } / 8).coerceIn(8, 16)
        val sourceHeight = box.bottom - box.top
        val candidates = listOf(0, sourceHeight / 8, sourceHeight / 4).distinct().mapNotNull { trim ->
            val band = PixelBounds(box.left, box.top + trim, box.right, box.bottom - trim)
            val bandObstacles = obstacles.entries.mapNotNull { (index, other) ->
                if (index !in members && band.top < other.bottom && other.top < band.bottom) other else null
            }
            val isBlockedX: (Int) -> Boolean = { x ->
                bandObstacles.any { other -> x < other.right && other.left < x + 1 }
            }
            val minX = max(0L, band.left.toLong() - limit.toLong()).toInt()
            val maxX = min(width.toLong(), band.right.toLong() + limit.toLong()).toInt()
            val leftScan = scanner.scanLeft(band.left, minX, band.top, band.bottom, isBlockedX)
            if (!leftScan.hitWall) return@mapNotNull null
            val rightScan = scanner.scanRight(band.right, maxX, band.top, band.bottom, isBlockedX)
            if (!rightScan.hitWall) return@mapNotNull null
            val left = leftScan.edgeX
            val right = rightScan.edgeX
            val area = PixelBounds(left + inset, band.top + inset, right - inset, band.bottom - inset)
            if (area.width < group.maxOf { it.bounds.width } * 1.5f || area.bottom <= area.top ||
                blocked(area, members) || plans.any { intersects(it.bounds, area) } || !scanner.isRectClear(area)
            ) null else area
        }
        val text = group.sortedByDescending { it.bounds.right }.joinToString(" ") { it.text }
        val area = candidates.maxWithOrNull(
            compareBy<PixelBounds> { estimatedReflowFontSize(it, text) }
                .thenBy { it.width }
                .thenBy { it.bottom - it.top },
        ) ?: continue
        plans.add(ReflowArea(members, area, text))
        consumed.addAll(members)
    }
    return plans
}

/**
 * Estimate the largest horizontal font size that fits [text] inside [box]. Short single-line
 * replies (<= 7 visual character units) keep a single line and prefer the widest horizontal band,
 * while longer multi-line dialogues balance width and height instead of collapsing at trim = H/4.
 */
private fun estimatedReflowFontSize(box: PixelBounds, text: String): Double {
    val w = box.width.toDouble()
    val h = (box.bottom - box.top).toDouble()
    if (w <= 0.0 || h <= 0.0) return 0.0
    var units = 0.0
    var explicitLines = 1
    var i = 0
    while (i < text.length) {
        val cp = text.codePointAt(i)
        i += Character.charCount(cp)
        when {
            cp == '\n'.code -> explicitLines++
            Character.isWhitespace(cp) -> units += 0.35
            cp <= 0x7F -> units += 0.6
            else -> units += 1.0
        }
    }
    val effectiveChars = max(1.0, units)
    val maxLines = if (effectiveChars <= 7.0) {
        explicitLines
    } else {
        min(16, max(explicitLines, ceil(effectiveChars).toInt()))
    }
    var best = 0.0
    for (lines in explicitLines..maxLines) {
        val charsPerLine = effectiveChars / lines
        val fit = min(w / charsPerLine, h / (lines * 1.25))
        if (fit > best) best = fit
    }
    return best
}
