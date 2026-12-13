package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/** Bounded original-source analysis; limits are shared across the whole page refinement. */
internal data class VerticalGroupingBudget(
    val maxRoiPixels: Long = 2_000_000L,
    val maxReadPixels: Long = 8_000_000L,
    val maxVisitedPixels: Long = 4_000_000L,
    val maxRegions: Int = 128,
)

/**
 * Fresh-analysis refinement only. The original source's opaque white analysis view, rather than
 * raw transparent RGB, the detector mask or a cleaned image, must back [readArgbRow]. Each call
 * fills one bounded row and never retains its buffer.
 * Returning the original list also preserves its region identity on uncertain or exhausted input.
 */
internal fun refineVerticalBalloonGroups(
    regions: List<TextRegion>,
    width: Int,
    height: Int,
    readArgbRow: (x: Int, y: Int, pixels: IntArray) -> Unit,
    budget: VerticalGroupingBudget = VerticalGroupingBudget(),
    checkActive: () -> Unit = {},
    readArgbRect: ((x: Int, y: Int, w: Int, h: Int, dst: IntArray) -> Unit)? = null,
): List<TextRegion> {
    if (width <= 0 || height <= 0 || regions.size < 2 || regions.size > budget.maxRegions ||
        budget.maxRoiPixels <= 0 || budget.maxReadPixels <= 0 || budget.maxVisitedPixels <= 0 ||
        regions.sumOf { it.lines.size.toLong() } > MAX_LINES || regions.any { region ->
            region.lines.any { line ->
                line.quad.size != 4 || line.quad.any {
                    !it.x.isFinite() || !it.y.isFinite() || it.x < 0 || it.x > width || it.y < 0 || it.y > height
                }
            }
        }
    ) return regions
    val columns = regions.map { region -> region.lines.map { Column(it) } }
    val eligible = regions.indices.filter { index ->
        val region = regions[index]
        region.direction == "v" && region.angle.isFinite() && abs(region.angle) <= 8f &&
            !region.preserveOriginal && !region.onArt && region.translatedText.isEmpty() &&
            columns[index].all { it.eligible }
    }.toSet()
    if (eligible.size < 2) return regions
    val work = GroupingWork(budget)
    val replacements = HashMap<Int, TextRegion>()
    val consumed = HashSet<Int>()
    try {
        for (a in regions.indices) for (b in a + 1 until regions.size) {
            if (a !in eligible || b !in eligible || a in consumed || b in consumed ||
                !adjacent(columns[a], columns[b]) || abs(regions[a].angle - regions[b].angle) > 5f
            ) continue
            checkActive()
            val seedColumns = columns[a] + columns[b]
            val source = bounds(seedColumns)
            val font = seedColumns.maxOf { it.width }
            // Long balloons can extend far above/below their text. A clipped contour is not proof.
            val pad = ceil(font * 8f).toInt()
            val roi = PixelBounds(
                (source.left.toLong() - pad).coerceAtLeast(0).toInt(),
                (source.top.toLong() - pad).coerceAtLeast(0).toInt(),
                (source.right.toLong() + pad).coerceAtMost(width.toLong()).toInt(),
                (source.bottom.toLong() + pad).coerceAtMost(height.toLong()).toInt(),
            )
            val image = WhiteComponentImage(roi, readArgbRow, work, checkActive, readArgbRect)
            val collar = seedColumns.flatMap { it.collar() }
            if (collar.any { !image.isWhite(it.first, it.second) }) continue
            val component = image.component(collar.first().first, collar.first().second) ?: continue
            if (collar.any { !component.contains(it.first, it.second) }) continue

            // A third detected source in this white component must join safely or block the merge.
            // Never cross protected, horizontal, art or already translated content to reach a peer.
            val members = ArrayList<Int>()
            var blocked = false
            for (index in regions.indices) {
                if (!intersects(bounds(columns[index]), component.bounds)) continue
                val seeds = columns[index].flatMap { it.collar() }
                if (seeds.none { component.contains(it.first, it.second) }) {
                    // Foreign geometry overlapping the component's envelope remains uncertain.
                    blocked = true
                    break
                }
                if (index !in eligible || index in consumed ||
                    seeds.any { !component.contains(it.first, it.second) } ||
                    abs(regions[index].angle - regions[a].angle) > 5f
                ) {
                    blocked = true
                    break
                }
                members += index
            }
            if (blocked || a !in members || b !in members || members.size !in 2..MAX_MEMBERS) continue
            val allColumns = members.flatMap { columns[it] }
            if (!continuousColumns(allColumns) ||
                !component.provesBalloon(bounds(allColumns), allColumns, checkActive)
            ) continue
            val first = members.min()
            replacements[first] = joinedRegion(members.map { regions[it] })
            consumed.addAll(members)
        }
    } catch (_: GroupingBudgetExceeded) {
        // Refinement is atomic across this page; a late limit never commits an incomplete policy.
        return regions
    }
    if (replacements.isEmpty()) return regions
    return regions.mapIndexedNotNull { index, region ->
        replacements[index] ?: region.takeIf { index !in consumed }
    }
}

private const val MAX_LINES = 512L
private const val MAX_MEMBERS = 8
private const val MAX_SEGMENTS = 32_768
private const val EDGE_SUPPORT_DISTANCE = 6

private class Column(val line: TextLine) {
    val left = line.quad.minOf { it.x }
    val right = line.quad.maxOf { it.x }
    val top = line.quad.minOf { it.y }
    val bottom = line.quad.maxOf { it.y }
    val width = right - left
    val height = bottom - top
    val center = (left + right) / 2f
    val eligible = line.direction == "v" && width >= 4f && height >= width * 2.5f
    val pixels = PixelBounds(floor(left).toInt(), floor(top).toInt(), ceil(right).toInt(), ceil(bottom).toInt())

    /** Samples lie outside the source AABB; text ink is never whitened to invent connectivity. */
    fun collar(): List<Pair<Int, Int>> = listOf(0.2f, 0.5f, 0.8f).flatMap { fraction ->
        val y = (top + height * fraction).toInt()
        listOf((pixels.left - 2) to y, (pixels.right + 1) to y)
    }

    fun containsInk(x: Int, y: Int): Boolean {
        if (x < pixels.left || x >= pixels.right || y < pixels.top || y >= pixels.bottom) return false
        val px = x + 0.5f
        val py = y + 0.5f
        var inside = false
        var previous = line.quad.last()
        for (point in line.quad) {
            if ((point.y > py) != (previous.y > py) &&
                px < (previous.x - point.x) * (py - point.y) / (previous.y - point.y) + point.x
            ) inside = !inside
            previous = point
        }
        return inside
    }
}

private fun bounds(columns: List<Column>) = PixelBounds(
    columns.minOf { it.pixels.left }, columns.minOf { it.pixels.top },
    columns.maxOf { it.pixels.right }, columns.maxOf { it.pixels.bottom },
)

private fun intersects(a: PixelBounds, b: PixelBounds) =
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom

private fun adjacent(a: List<Column>, b: List<Column>) = a.any { first ->
    b.any { second -> adjacent(first, second) }
}

private fun adjacent(a: Column, b: Column): Boolean {
    val smaller = min(a.width, b.width)
    val larger = max(a.width, b.width)
    val overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
    val gap = max(a.left, b.left) - min(a.right, b.right)
    return smaller > 0 && larger <= smaller * 1.6f && gap >= 0 && gap <= larger &&
        overlap >= min(a.height, b.height) * 0.65f
}

private fun continuousColumns(columns: List<Column>): Boolean {
    if (columns.size !in 2..MAX_MEMBERS) return false
    val ordered = columns.sortedByDescending { it.center }
    return ordered.zipWithNext().all { (right, left) -> adjacent(right, left) }
}

private fun joinedRegion(regions: List<TextRegion>): TextRegion {
    val lines = regions.flatMap { it.lines }.sortedWith(
        compareByDescending<TextLine> { line -> line.quad.map { it.x }.average() }
            .thenBy { line -> line.quad.minOf { it.y } },
    )
    val points = lines.flatMap { it.quad }
    val rawAngle = regions.sumOf { it.angle.toDouble() * it.lines.size }.div(lines.size).toFloat()
    val angle = if (abs(rawAngle) < 3f) 0f else rawAngle
    val cx = points.map { it.x }.average().toFloat()
    val cy = points.map { it.y }.average().toFloat()
    val radians = Math.toRadians(angle.toDouble())
    val cosine = cos(radians).toFloat()
    val sine = sin(radians).toFloat()
    val xs = points.map { cosine * (it.x - cx) + sine * (it.y - cy) }
    val ys = points.map { -sine * (it.x - cx) + cosine * (it.y - cy) }
    return TextRegion(lines, "v", angle, cx, cy, xs.max() - xs.min(), ys.max() - ys.min())
}

private class GroupingBudgetExceeded : RuntimeException(null, null, false, false)

private class GroupingWork(private val budget: VerticalGroupingBudget) {
    private var read = 0L
    private var visited = 0L

    fun read(area: Long) {
        if (area <= 0 || area > budget.maxRoiPixels || area > Int.MAX_VALUE ||
            read > budget.maxReadPixels - area
        ) throw GroupingBudgetExceeded()
        read += area
    }

    fun visit(count: Int) {
        if (count < 0 || visited > budget.maxVisitedPixels - count) throw GroupingBudgetExceeded()
        visited += count
    }
}

/** Three bounded bitsets plus one row; neither an ARGB page copy nor a per-pixel Bitmap JNI call. */
private class WhiteComponentImage(
    private val roi: PixelBounds,
    readArgbRow: (Int, Int, IntArray) -> Unit,
    private val work: GroupingWork,
    private val checkActive: () -> Unit,
    readArgbRect: ((Int, Int, Int, Int, IntArray) -> Unit)? = null,
) {
    private val width = roi.width
    private val height = roi.bottom - roi.top
    private val area = width.toLong() * height
    private val white: LongArray
    private val dark: LongArray

    init {
        work.read(area)
        val words = ((area + 63) / 64).toInt()
        white = LongArray(words)
        dark = LongArray(words)
        if (readArgbRect != null && width > 0 && height > 0) {
            val chunkRows = minOf(64, height)
            val chunk = IntArray(width * chunkRows)
            var y = 0
            while (y < height) {
                checkActive()
                val rows = minOf(chunkRows, height - y)
                readArgbRect(roi.left, roi.top + y, width, rows, chunk)
                for (dy in 0 until rows) {
                    val rowBase = dy * width
                    val dstBase = (y + dy) * width
                    for (x in 0 until width) {
                        val pixel = chunk[rowBase + x]
                        val alpha = pixel ushr 24
                        val r = pixel ushr 16 and 255
                        val g = pixel ushr 8 and 255
                        val b = pixel and 255
                        val maximum = max(r, max(g, b))
                        val minimum = min(r, min(g, b))
                        val index = dstBase + x
                        if (alpha == 255 && minimum >= 245 && maximum - minimum <= 8) white.set(index)
                        if (alpha == 255 && maximum <= 128 && maximum - minimum <= 12) dark.set(index)
                    }
                }
                y += rows
            }
        } else {
            val row = IntArray(width)
            for (y in 0 until height) {
                if (y % 32 == 0) checkActive()
                readArgbRow(roi.left, roi.top + y, row)
                for (x in row.indices) {
                    val pixel = row[x]
                    val alpha = pixel ushr 24
                    val r = pixel ushr 16 and 255
                    val g = pixel ushr 8 and 255
                    val b = pixel and 255
                    val maximum = max(r, max(g, b))
                    val minimum = min(r, min(g, b))
                    val index = y * width + x
                    if (alpha == 255 && minimum >= 245 && maximum - minimum <= 8) white.set(index)
                    if (alpha == 255 && maximum <= 128 && maximum - minimum <= 12) dark.set(index)
                }
            }
        }
    }

    fun isWhite(x: Int, y: Int): Boolean = inRoi(x, y) && white.has((y - roi.top) * width + x - roi.left)

    private fun inRoi(x: Int, y: Int) = x >= roi.left && x < roi.right && y >= roi.top && y < roi.bottom

    fun component(x: Int, y: Int): Component? {
        if (!isWhite(x, y)) return null
        val seen = LongArray(white.size)
        val queue = IntArray(min(area.toInt(), MAX_SEGMENTS))
        var head = 0
        var tail = 1
        queue[0] = (y - roi.top) * width + x - roi.left
        val rowLeft = IntArray(height) { width }
        val rowRight = IntArray(height) { -1 }
        val colTop = IntArray(width) { height }
        val colBottom = IntArray(width) { -1 }
        var count = 0L
        while (head < tail) {
            if (head % 64 == 0) checkActive()
            val seed = queue[head++]
            if (seen.has(seed) || !white.has(seed)) continue
            val sy = seed / width
            var left = seed % width
            var right = left
            while (left > 0 && white.has(sy * width + left - 1) && !seen.has(sy * width + left - 1)) left--
            while (right + 1 < width && white.has(sy * width + right + 1) && !seen.has(sy * width + right + 1)) right++
            if (left == 0 || right == width - 1 || sy == 0 || sy == height - 1) return null
            work.visit(right - left + 1)
            count += right - left + 1
            rowLeft[sy] = min(rowLeft[sy], left)
            rowRight[sy] = max(rowRight[sy], right)
            for (sx in left..right) {
                seen.set(sy * width + sx)
                colTop[sx] = min(colTop[sx], sy)
                colBottom[sx] = max(colBottom[sx], sy)
            }
            for (side in 0..1) {
                val ny = if (side == 0) sy - 1 else sy + 1
                var sx = left
                while (sx <= right) {
                    val index = ny * width + sx
                    if (!white.has(index) || seen.has(index)) { sx++; continue }
                    if (tail == queue.size) throw GroupingBudgetExceeded()
                    queue[tail++] = index
                    do { sx++ } while (sx <= right && white.has(ny * width + sx) && !seen.has(ny * width + sx))
                }
            }
        }
        return Component(seen, rowLeft, rowRight, colTop, colBottom, count)
    }

    inner class Component(
        private val seen: LongArray,
        private val rowLeft: IntArray,
        private val rowRight: IntArray,
        private val colTop: IntArray,
        private val colBottom: IntArray,
        private val count: Long,
    ) {
        private val top = rowRight.indexOfFirst { it >= 0 }
        private val bottom = rowRight.indexOfLast { it >= 0 }
        private val left = colBottom.indexOfFirst { it >= 0 }
        private val right = colBottom.indexOfLast { it >= 0 }
        val bounds = PixelBounds(left + roi.left, top + roi.top, right + roi.left + 1, bottom + roi.top + 1)

        fun contains(x: Int, y: Int) = inRoi(x, y) && seen.has((y - roi.top) * width + x - roi.left)

        fun provesBalloon(source: PixelBounds, columns: List<Column>, checkActive: () -> Unit): Boolean {
            val font = columns.maxOf { it.width }
            val sourceArea = source.width.toLong() * (source.bottom - source.top)
            val margin = max(3f, font / 8f)
            if (bounds.left + margin >= source.left || bounds.right - margin <= source.right ||
                bounds.top + margin >= source.top || bounds.bottom - margin <= source.bottom ||
                bounds.width > source.width * 3 || bounds.bottom - bounds.top > (source.bottom - source.top) * 3 ||
                count < sourceArea * 1.1 || count > sourceArea * 12
            ) return false
            val middleWidth = rowRight[(top + bottom) / 2] - rowLeft[(top + bottom) / 2] + 1
            val taper = max(3, (middleWidth * 0.04f).toInt())
            if (middleWidth - (rowRight[top] - rowLeft[top] + 1) < taper ||
                middleWidth - (rowRight[bottom] - rowLeft[bottom] + 1) < taper
            ) return false
            // Closed white against gray background alone is insufficient: actual ink must support
            // the external contour in every occupied row/column, including a possible wall gap.
            for (y in top..bottom) {
                if (y % 32 == 0) checkActive()
                if (rowRight[y] < 0 || !darkAlong(rowLeft[y], y, -1, 0) ||
                    !darkAlong(rowRight[y], y, 1, 0)
                ) return false
                for (x in rowLeft[y]..rowRight[y]) {
                    if (white.has(y * width + x)) continue
                    val originalX = x + roi.left
                    val originalY = y + roi.top
                    if (columns.none { it.containsInk(originalX, originalY) }) return false
                }
            }
            for (x in left..right) {
                if (colBottom[x] < 0 || !darkAlong(x, colTop[x], 0, -1) ||
                    !darkAlong(x, colBottom[x], 0, 1)
                ) return false
            }
            return true
        }

        private fun darkAlong(x: Int, y: Int, dx: Int, dy: Int): Boolean {
            for (distance in 1..EDGE_SUPPORT_DISTANCE) {
                val px = x + distance * dx
                val py = y + distance * dy
                if (px !in 0 until width || py !in 0 until height) return false
                if (dark.has(py * width + px)) return true
            }
            return false
        }
    }
}

private fun LongArray.has(index: Int) = this[index ushr 6] and (1L shl (index and 63)) != 0L
private fun LongArray.set(index: Int) { this[index ushr 6] = this[index ushr 6] or (1L shl (index and 63)) }
