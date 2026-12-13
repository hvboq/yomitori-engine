package li.joye.yakuyomi.engine

import android.graphics.Path
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor

/** Half-open pixel bounds shared by removal masks and render collision checks. */
internal data class PixelBounds(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width: Int get() = right - left
}

internal data class ProtectedObliqueArea(val box: RotRect, val clip: PixelBounds)

internal data class ProtectedAreas(val upright: List<PixelBounds>, val oblique: List<ProtectedObliqueArea>) {
    val bounds: List<PixelBounds> =
        upright + oblique.flatMap { area -> polygonPixelBounds(area.box.expand(1f).corners(), area.clip) }
}

internal fun protectedRegionBounds(regions: List<TextRegion>, width: Int, height: Int): List<PixelBounds> =
    protectedAreas(regions, width, height).bounds

internal fun protectedAreas(regions: List<TextRegion>, width: Int, height: Int): ProtectedAreas {
    val upright = mutableListOf<PixelBounds>()
    val oblique = mutableListOf<ProtectedObliqueArea>()
    for (region in regions) {
        if (!region.preserveOriginal) continue
        val bounds = PixelBounds(
            floor(region.x0).toInt().coerceIn(0, width),
            floor(region.y0).toInt().coerceIn(0, height),
            ceil(region.x1).toInt().coerceIn(0, width),
            ceil(region.y1).toInt().coerceIn(0, height),
        )
        if (bounds.left >= bounds.right || bounds.top >= bounds.bottom) continue
        val box = obliqueRegionBox(region)
        if (box == null) upright += bounds else oblique += ProtectedObliqueArea(box, bounds)
    }
    return ProtectedAreas(upright, oblique)
}

@OptIn(InternalEngineApi::class)
internal fun obliqueRegionBox(region: TextRegion): RotRect? {
    if (!region.angle.isFinite() || abs(region.angle) < 1f) return null
    val points = region.lines.flatMap { it.quad }
    if (points.any { !it.x.isFinite() || !it.y.isFinite() }) return null
    return Geometry.minAreaRect(points)?.takeIf { it.w > 0f && it.h > 0f }
}

/** Intersect each row of pixel centers with a convex polygon, clipped to the previous outer bounds. */
internal fun polygonPixelBounds(points: List<Pt>, clip: PixelBounds): List<PixelBounds> = buildList {
    for (y in clip.top until clip.bottom) {
        val centerY = y + 0.5
        var left = Double.POSITIVE_INFINITY
        var right = Double.NEGATIVE_INFINITY
        for (i in points.indices) {
            val a = points[i]
            val b = points[(i + 1) % points.size]
            if (centerY < minOf(a.y, b.y) || centerY >= maxOf(a.y, b.y)) continue
            val x = a.x + (centerY - a.y) / (b.y - a.y) * (b.x - a.x)
            left = minOf(left, x)
            right = maxOf(right, x)
        }
        val start = ceil(left - 0.5).toInt().coerceIn(clip.left, clip.right)
        val end = ceil(right - 0.5).toInt().coerceIn(clip.left, clip.right)
        if (start >= end) continue
        val previous = lastOrNull()
        if (previous != null && previous.left == start && previous.right == end && previous.bottom == y) {
            this[lastIndex] = previous.copy(bottom = y + 1)
        } else {
            add(PixelBounds(start, y, end, y + 1))
        }
    }
}

internal fun RotRect.toPath(): Path = Path().apply {
    val points = corners()
    moveTo(points.first().x, points.first().y)
    for (point in points.drop(1)) lineTo(point.x, point.y)
    close()
}

internal fun clearProtectedMask(mask: IntArray, width: Int, bounds: List<PixelBounds>) {
    bounds.forEach { box ->
        for (y in box.top until box.bottom) {
            mask.fill(0xFF000000.toInt(), y * width + box.left, y * width + box.right)
        }
    }
}
