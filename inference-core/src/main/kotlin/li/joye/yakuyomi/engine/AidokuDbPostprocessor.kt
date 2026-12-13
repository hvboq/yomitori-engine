package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Exact Kotlin port of Aidoku V2 `NativeCoreMLDBPostprocessor` + `PipelineDetection.line`
 * (`NativeCoreMLDBPostprocessor.swift`, `PipelineDetection.swift`).
 *
 * Decodes PP-OCRv6-Manga DB probability maps (`values` in `[0, 1]`, top-left unpadded `width x height` window)
 * into reading-ordered `TextLine` quads in original page pixel coordinates:
 *  - 8-connected horizontal-run component extraction (discarding `< 4` pixel contours),
 *  - Row-extrema convex hull + minimum-area rectangle (`minimumSide >= minBoxSide`),
 *  - Raster scanline `boxScore` (`>= boxThreshold`),
 *  - DB unclip (`expanded.minimumSide >= minBoxSide + 2`),
 *  - Half-away-from-zero clamped page-pixel rounding (`Swift Double.rounded()`),
 *  - Top-to-bottom / within-10px left-to-right reading sort + `AidokuDirectionGeometry.readingQuad`.
 */
@InternalEngineApi
object AidokuDbPostprocessor {
    const val DEFAULT_THRESHOLD: Double = 0.85
    const val DEFAULT_BOX_THRESHOLD: Double = 0.25
    const val DEFAULT_UNCLIP_RATIO: Double = 1.4
    const val DEFAULT_MAX_CANDIDATES: Int = 3_000
    const val DEFAULT_MIN_BOX_SIDE: Double = 3.0

    private data class PtD(val x: Double, val y: Double)

    private class ForegroundSpan(val y: Int, val left: Int, val right: Int) {
        val pixelCount: Int get() = right - left + 1
    }

    private class MinimumRectangle(
        val center: PtD,
        val width: Double,
        val height: Double,
        val angle: Double,
        val orderedBox: List<PtD>,
    ) {
        val minimumSide: Double get() = min(width, height)

        fun expanded(unclipRatio: Double): MinimumRectangle? {
            val area = width * height
            val perimeter = 2.0 * (width + height)
            if (!(area > 0.0 && perimeter > 0.0)) return null
            val distance = area * unclipRatio / perimeter
            return makeRectangle(center, width + 2.0 * distance, height + 2.0 * distance, angle)
        }
    }

    private class DecodedBox(val polygon: List<Pt>, val score: Float)

    fun decode(
        prob: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        mapStride: Int = mapWidth,
        sourceWidth: Int,
        sourceHeight: Int,
        threshold: Double = DEFAULT_THRESHOLD,
        boxThreshold: Double = DEFAULT_BOX_THRESHOLD,
        unclipRatio: Double = DEFAULT_UNCLIP_RATIO,
        minBoxSide: Double = DEFAULT_MIN_BOX_SIDE,
        maximumCandidates: Int = DEFAULT_MAX_CANDIDATES,
        checkActive: () -> Unit = {},
    ): List<TextLine> {
        if (sourceWidth <= 0 || sourceHeight <= 0 || mapWidth <= 0 || mapHeight <= 0) return emptyList()
        require(mapStride >= mapWidth && (mapHeight - 1L) * mapStride + mapWidth <= prob.size.toLong()) {
            "Probability buffer (${prob.size}) smaller than ${mapWidth}x$mapHeight (stride=$mapStride)"
        }

        // Largest Float not above threshold so `value > cutoff` matches `Double(value) > threshold`.
        val rounded = threshold.toFloat()
        val cutoff = if (rounded.toDouble() > threshold) Math.nextDown(rounded) else rounded
        val total = mapWidth * mapHeight
        // 0 = background, 1 = unvisited foreground, 2 = visited foreground.
        val state = ByteArray(total)
        for (y in 0 until mapHeight) {
            val srcRow = y * mapStride
            val dstRow = y * mapWidth
            for (x in 0 until mapWidth) {
                val v = prob[srcRow + x]
                state[dstRow + x] = if (v > cutoff && v < Float.POSITIVE_INFINITY) 1 else 0
            }
        }

        val queue = ArrayList<ForegroundSpan>(256)
        val rowMinimumX = IntArray(mapHeight) { mapWidth }
        val rowMaximumX = IntArray(mapHeight) { -1 }
        val touchedRows = IntArray(mapHeight)
        var touchedCount = 0
        val hullCandidates = ArrayList<PtD>(min(mapHeight * 2, 512))
        val boxes = ArrayList<DecodedBox>()
        var candidateComponents = 0

        fun consumeSpan(startX: Int, y: Int): ForegroundSpan {
            val rowOffset = y * mapWidth
            var left = startX
            while (left > 0 && state[rowOffset + left - 1].toInt() == 1) left--
            var right = startX
            while (right + 1 < mapWidth && state[rowOffset + right + 1].toInt() == 1) right++
            for (xx in left..right) state[rowOffset + xx] = 2
            if (rowMaximumX[y] < 0) {
                touchedRows[touchedCount++] = y
                rowMinimumX[y] = left
                rowMaximumX[y] = right
            } else {
                if (left < rowMinimumX[y]) rowMinimumX[y] = left
                if (right > rowMaximumX[y]) rowMaximumX[y] = right
            }
            return ForegroundSpan(y, left, right)
        }

        fun resetTouched(count: Int) {
            for (i in 0 until count) {
                val r = touchedRows[i]
                rowMinimumX[r] = mapWidth
                rowMaximumX[r] = -1
            }
        }

        scan@ for (y in 0 until mapHeight) {
            if ((y and 31) == 0) checkActive()
            val rowOffset = y * mapWidth
            var nextSeedX = 0
            while (nextSeedX < mapWidth) {
                var seedX = -1
                for (xx in nextSeedX until mapWidth) {
                    if (state[rowOffset + xx].toInt() == 1) {
                        seedX = xx
                        break
                    }
                }
                if (seedX < 0) break
                nextSeedX = seedX + 1
                if (candidateComponents >= maximumCandidates) break@scan
                candidateComponents++

                queue.clear()
                touchedCount = 0
                val firstSpan = consumeSpan(seedX, y)
                queue.add(firstSpan)
                var cursor = 0
                var componentPixelCount = firstSpan.pixelCount
                while (cursor < queue.size) {
                    if ((cursor and 1023) == 0) checkActive()
                    val span = queue[cursor++]
                    for (dy in -1..1 step 2) {
                        val nextY = span.y + dy
                        if (nextY !in 0 until mapHeight) continue
                        var nextX = max(0, span.left - 1)
                        val scanEnd = min(mapWidth - 1, span.right + 1)
                        val nextRow = nextY * mapWidth
                        while (nextX <= scanEnd) {
                            if (state[nextRow + nextX].toInt() != 1) {
                                nextX++
                                continue
                            }
                            val nextSpan = consumeSpan(nextX, nextY)
                            queue.add(nextSpan)
                            componentPixelCount += nextSpan.pixelCount
                            nextX = nextSpan.right + 1
                        }
                    }
                }

                if (componentPixelCount < 4) {
                    resetTouched(touchedCount)
                    continue
                }
                hullCandidates.clear()
                for (i in 0 until touchedCount) {
                    val r = touchedRows[i]
                    val minX = rowMinimumX[r]
                    val maxX = rowMaximumX[r]
                    hullCandidates.add(PtD(minX.toDouble(), r.toDouble()))
                    if (maxX != minX) {
                        hullCandidates.add(PtD(maxX.toDouble(), r.toDouble()))
                    }
                }
                resetTouched(touchedCount)

                val minimum = minimumRectangle(hullCandidates) ?: continue
                if (minimum.minimumSide < minBoxSide) continue
                val score = boxScore(prob, mapWidth, mapHeight, mapStride, minimum.orderedBox, checkActive)
                if (score < boxThreshold || boxes.size >= maximumCandidates) continue
                checkActive()
                val expanded = minimum.expanded(unclipRatio) ?: continue
                if (expanded.minimumSide < minBoxSide + 2.0) continue

                val polygon = expanded.orderedBox.map { point ->
                    Pt(
                        clampedRoundedHalfAwayFromZero(point.x * sourceWidth.toDouble() / mapWidth.toDouble(), sourceWidth),
                        clampedRoundedHalfAwayFromZero(point.y * sourceHeight.toDouble() / mapHeight.toDouble(), sourceHeight),
                    )
                }
                boxes.add(DecodedBox(polygon, score.toFloat()))
            }
        }

        sortReadingOrder(boxes)

        val out = ArrayList<TextLine>(boxes.size)
        for (box in boxes) {
            val poly = box.polygon
            if (poly.size < 3 || !poly.all { it.x.isFinite() && it.y.isFinite() }) continue
            val ordered = AidokuDirectionGeometry.readingQuad(poly) ?: poly
            var minX = Float.POSITIVE_INFINITY
            var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            var maxY = Float.NEGATIVE_INFINITY
            for (p in ordered) {
                if (p.x < minX) minX = p.x
                if (p.x > maxX) maxX = p.x
                if (p.y < minY) minY = p.y
                if (p.y > maxY) maxY = p.y
            }
            if (!(maxX - minX > 0f && maxY - minY > 0f)) continue
            out.add(
                TextLine(ordered, box.score).apply {
                    direction = if ((maxY - minY) >= (maxX - minX)) "v" else "h"
                },
            )
        }
        return out
    }

    private fun clampedRoundedHalfAwayFromZero(value: Double, maximum: Int): Float {
        // Matches Swift `Double.rounded()` (.toNearestOrAwayFromZero) + clamp to [0, maximum].
        val r = if (value >= 0.0) floor(value + 0.5) else ceil(value - 0.5)
        val clamped = when {
            !r.isFinite() -> 0
            r <= 0.0 -> 0
            r >= maximum.toDouble() -> maximum
            else -> r.toInt()
        }
        return clamped.toFloat()
    }

    private fun minimumRectangle(points: List<PtD>): MinimumRectangle? {
        val hull = convexHull(points)
        if (hull.size < 3) return null
        var best: MinimumRectangle? = null
        var bestArea = Double.POSITIVE_INFINITY
        for (index in hull.indices) {
            val cur = hull[index]
            val next = hull[(index + 1) % hull.size]
            val edgeX = next.x - cur.x
            val edgeY = next.y - cur.y
            if (edgeX == 0.0 && edgeY == 0.0) continue
            val angle = atan2(edgeY, edgeX)
            val cosine = cos(angle)
            val sine = sin(angle)
            var minX = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY
            for (p in hull) {
                val rx = p.x * cosine + p.y * sine
                val ry = -p.x * sine + p.y * cosine
                if (rx < minX) minX = rx
                if (rx > maxX) maxX = rx
                if (ry < minY) minY = ry
                if (ry > maxY) maxY = ry
            }
            val width = maxX - minX
            val height = maxY - minY
            val area = width * height
            if (area < bestArea - 0.000_001) {
                val rcx = (minX + maxX) * 0.5
                val rcy = (minY + maxY) * 0.5
                val center = PtD(
                    rcx * cosine - rcy * sine,
                    rcx * sine + rcy * cosine,
                )
                best = makeRectangle(center, width, height, angle)
                bestArea = area
            }
        }
        return best
    }

    private fun makeRectangle(center: PtD, width: Double, height: Double, angle: Double): MinimumRectangle {
        val cosine = cos(angle)
        val sine = sin(angle)
        val hw = width * 0.5
        val hh = height * 0.5
        val corners = listOf(
            PtD(center.x + (-hw) * cosine - (-hh) * sine, center.y + (-hw) * sine + (-hh) * cosine),
            PtD(center.x + hw * cosine - (-hh) * sine, center.y + hw * sine + (-hh) * cosine),
            PtD(center.x + hw * cosine - hh * sine, center.y + hw * sine + hh * cosine),
            PtD(center.x + (-hw) * cosine - hh * sine, center.y + (-hw) * sine + hh * cosine),
        )
        return MinimumRectangle(center, width, height, angle, orderQuad(corners))
    }

    private fun sortedByXThenY(points: List<PtD>): List<PtD> = points.sortedWith { a, b ->
        when {
            abs(a.x - b.x) > 0.000_001 -> if (a.x < b.x) -1 else 1
            a.y < b.y -> -1
            a.y > b.y -> 1
            else -> 0
        }
    }

    private fun cross(o: PtD, a: PtD, b: PtD): Double =
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

    private fun convexHull(points: List<PtD>): List<PtD> {
        val sorted = sortedByXThenY(points)
        val unique = ArrayList<PtD>(sorted.size)
        for (p in sorted) {
            val last = unique.lastOrNull()
            if (last != null && abs(last.x - p.x) <= 0.000_001 && abs(last.y - p.y) <= 0.000_001) continue
            unique.add(p)
        }
        if (unique.size <= 2) return unique
        fun chain(seq: Iterable<PtD>): List<PtD> {
            val hull = ArrayList<PtD>()
            for (p in seq) {
                while (hull.size >= 2 && cross(hull[hull.size - 2], hull[hull.size - 1], p) <= 0.0) {
                    hull.removeAt(hull.size - 1)
                }
                hull.add(p)
            }
            hull.removeAt(hull.size - 1)
            return hull
        }
        return chain(unique) + chain(unique.asReversed())
    }

    private fun orderQuad(points: List<PtD>): List<PtD> {
        val sorted = sortedByXThenY(points)
        val (topLeft, bottomLeft) = if (sorted[1].y > sorted[0].y) sorted[0] to sorted[1] else sorted[1] to sorted[0]
        val (topRight, bottomRight) = if (sorted[3].y > sorted[2].y) sorted[2] to sorted[3] else sorted[3] to sorted[2]
        return listOf(topLeft, topRight, bottomRight, bottomLeft)
    }

    private fun boxScore(
        prob: FloatArray,
        mapWidth: Int,
        mapHeight: Int,
        mapStride: Int,
        polygon: List<PtD>,
        checkActive: () -> Unit,
    ): Double {
        var minXf = Double.POSITIVE_INFINITY
        var maxXf = Double.NEGATIVE_INFINITY
        var minYf = Double.POSITIVE_INFINITY
        var maxYf = Double.NEGATIVE_INFINITY
        for (p in polygon) {
            if (p.x < minXf) minXf = p.x
            if (p.x > maxXf) maxXf = p.x
            if (p.y < minYf) minYf = p.y
            if (p.y > maxYf) maxYf = p.y
        }
        val minimumX = floor(minXf).toInt().coerceIn(0, mapWidth - 1)
        val maximumX = ceil(maxXf).toInt().coerceIn(0, mapWidth - 1)
        val minimumY = floor(minYf).toInt().coerceIn(0, mapHeight - 1)
        val maximumY = ceil(maxYf).toInt().coerceIn(0, mapHeight - 1)
        // Truncate vertices toward zero, matching Swift `Int(CGFloat)`.
        val rasterPolygon = polygon.map { PtD(it.x.toInt().toDouble(), it.y.toInt().toDouble()) }
        var sum = 0.0
        var count = 0
        for (y in minimumY..maximumY) {
            if (((y - minimumY) and 31) == 0) checkActive()
            val span = inclusiveHorizontalSpan(y, rasterPolygon, minimumX, maximumX) ?: continue
            val rowOffset = y * mapStride
            for (x in span) {
                val v = prob[rowOffset + x]
                if (v.isFinite()) {
                    sum += v.toDouble()
                    count++
                }
            }
        }
        return if (count == 0) 0.0 else sum / count.toDouble()
    }

    private fun inclusiveHorizontalSpan(
        y: Int,
        polygon: List<PtD>,
        minimumX: Int,
        maximumX: Int,
    ): IntRange? {
        val scanY = y.toDouble()
        var left = Double.POSITIVE_INFINITY
        var right = Double.NEGATIVE_INFINITY
        for (index in polygon.indices) {
            val first = polygon[index]
            val second = polygon[(index + 1) % polygon.size]
            val firstY = first.y
            val secondY = second.y
            if (scanY < min(firstY, secondY) || scanY > max(firstY, secondY)) continue
            if (firstY == secondY) {
                left = min(left, min(first.x, second.x))
                right = max(right, max(first.x, second.x))
                continue
            }
            val t = (scanY - firstY) / (secondY - firstY)
            val ix = first.x + t * (second.x - first.x)
            if (ix < left) left = ix
            if (ix > right) right = ix
        }
        if (!left.isFinite() || !right.isFinite()) return null
        val firstX = max(minimumX, ceil(left).toInt())
        val lastX = min(maximumX, floor(right).toInt())
        return if (firstX <= lastX) firstX..lastX else null
    }

    private fun sortReadingOrder(boxes: MutableList<DecodedBox>) {
        boxes.sortWith { a, b ->
            val left = a.polygon.firstOrNull() ?: Pt(0f, 0f)
            val right = b.polygon.firstOrNull() ?: Pt(0f, 0f)
            when {
                abs(left.y - right.y) > 0.000_001f -> left.y.compareTo(right.y)
                else -> left.x.compareTo(right.x)
            }
        }
        if (boxes.size <= 1) return
        for (index in 0 until boxes.size - 1) {
            var cursor = index
            while (cursor >= 0) {
                val cur = boxes[cursor].polygon.firstOrNull() ?: Pt(0f, 0f)
                val next = boxes[cursor + 1].polygon.firstOrNull() ?: Pt(0f, 0f)
                if (abs(next.y - cur.y) < 10f && next.x < cur.x) {
                    val tmp = boxes[cursor]
                    boxes[cursor] = boxes[cursor + 1]
                    boxes[cursor + 1] = tmp
                    cursor--
                } else {
                    break
                }
            }
        }
    }
}
