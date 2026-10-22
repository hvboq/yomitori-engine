package li.joye.yakuyomi.engine

import kotlin.math.max
import kotlin.math.sqrt

/** A source-derived color, accepted only when non-text evidence supports a flat background. */
internal data class FlatBackground(val color: Int, val channelStd: Float, val meanLum: Float)

/**
 * Streaming RGB evidence, independent of Android Bitmap/native inference. A small luminance variance
 * alone is insufficient: different colors can have the same luminance, and a small white corner says
 * nothing about the rest of a balloon. Every interior cell and all four unmasked collars must agree.
 * A rejected/undersampled region deliberately retains the existing AOT path.
 */
internal class FlatBackgroundEvidence(
    private val width: Int,
    private val height: Int,
    private val collar: Int = COLLAR_PIXELS,
) {
    private val all = Samples()
    private val cells = Array(GRID * GRID) { Samples() }
    private val sides = Array(4) { Samples() }
    private val histograms = Array(3) { IntArray(256) }
    private val usable = collar > 0 && width - 2 * collar >= GRID && height - 2 * collar >= GRID

    fun observe(x: Int, y: Int, argb: Int, text: Boolean) {
        if (!usable) return
        val innerX = x >= collar && x < width - collar
        val innerY = y >= collar && y < height - collar
        val group = when {
            innerX && innerY -> cells[
                ((y - collar) * GRID / (height - 2 * collar)) * GRID +
                    (x - collar) * GRID / (width - 2 * collar)
            ]
            innerX && y < collar -> sides[0]
            innerX && y >= height - collar -> sides[1]
            innerY && x < collar -> sides[2]
            innerY && x >= width - collar -> sides[3]
            else -> null // Corners cannot stand in for an entire missing side.
        }
        group?.let { it.seen++ }
        if (text || (argb ushr 24) != 255) return
        val r = (argb ushr 16) and 255
        val g = (argb ushr 8) and 255
        val b = argb and 255
        all.add(r, g, b)
        group?.add(r, g, b)
        histograms[0][r]++
        histograms[1][g]++
        histograms[2][b]++
    }

    fun classify(): FlatBackground? {
        if (!usable || all.count < MIN_SAMPLES) return null
        val groups = cells.asList() + sides.asList()
        // Dense glyphs can cover most of an interior cell. Permit that only with substantial
        // absolute evidence in every cell; a few white holes cannot classify a near-solid mask.
        if (cells.any { !it.hasSupport(MIN_INTERIOR_SAMPLES, MIN_INTERIOR_SUPPORT) }) return null
        // The external collar is evidence about the surrounding background, not glyph interiors.
        if (sides.any { !it.hasSupport(MIN_COLLAR_SAMPLES, MIN_COLLAR_SUPPORT) }) return null
        val std = (0..2).maxOf { all.std(it) }
        if (std > MAX_CHANNEL_STD) return null
        for (channel in 0..2) {
            // Detect shallow gradients that pass an overall variance threshold.
            val means = groups.map { it.mean(channel) }
            if (means.max() - means.min() > MAX_GROUP_MEAN_RANGE) return null
        }
        val median = IntArray(3) { channel ->
            val target = (all.count + 1) / 2
            var count = 0
            histograms[channel].indexOfFirst { n -> count += n; count >= target }
        }
        for (channel in 0..2) {
            val near = histograms[channel].indices.sumOf { value ->
                if (kotlin.math.abs(value - median[channel]) <= MAX_MEDIAN_DEVIATION) histograms[channel][value] else 0
            }
            if (near.toDouble() / all.count < MIN_NEAR_MEDIAN) return null
        }
        return FlatBackground(
            (255 shl 24) or (median[0] shl 16) or (median[1] shl 8) or median[2],
            std.toFloat(),
            (0.299 * all.mean(0) + 0.587 * all.mean(1) + 0.114 * all.mean(2)).toFloat(),
        )
    }

    private class Samples {
        var seen = 0
        var count = 0
        private val sum = DoubleArray(3)
        private val sumSquares = DoubleArray(3)

        fun add(r: Int, g: Int, b: Int) {
            count++
            addChannel(0, r)
            addChannel(1, g)
            addChannel(2, b)
        }

        private fun addChannel(channel: Int, value: Int) {
            sum[channel] += value
            sumSquares[channel] += value.toDouble() * value
        }

        fun mean(channel: Int): Double = sum[channel] / count
        fun std(channel: Int): Double = sqrt((sumSquares[channel] / count - mean(channel) * mean(channel)).coerceAtLeast(0.0))
        fun hasSupport(minimum: Int, fraction: Double): Boolean = count >= minimum && count.toDouble() / max(1, seen) >= fraction
    }

    companion object {
        const val COLLAR_PIXELS = 3
        private const val GRID = 4
        private const val MIN_SAMPLES = 128
        private const val MIN_INTERIOR_SAMPLES = 64
        private const val MIN_INTERIOR_SUPPORT = 0.15
        private const val MIN_COLLAR_SAMPLES = 8
        private const val MIN_COLLAR_SUPPORT = 0.35
        private const val MAX_CHANNEL_STD = 2.0
        private const val MAX_GROUP_MEAN_RANGE = 2.0
        private const val MAX_MEDIAN_DEVIATION = 6
        private const val MIN_NEAR_MEDIAN = 0.995
    }
}

internal data class FlatBackgroundCandidate(val bounds: PixelBounds, val background: FlatBackground?)

/** Uncertain regions, and overlapping flat regions of different colors, take precedence over fill. */
internal fun flatBackgroundBlockers(index: Int, candidates: List<FlatBackgroundCandidate>): List<PixelBounds> {
    val candidate = candidates[index]
    val color = candidate.background?.color ?: return emptyList()
    return candidates.mapIndexedNotNull { otherIndex, other ->
        if (otherIndex == index || other.background?.color == color) return@mapIndexedNotNull null
        val a = candidate.bounds
        val b = other.bounds
        val intersection = PixelBounds(maxOf(a.left, b.left), maxOf(a.top, b.top), minOf(a.right, b.right), minOf(a.bottom, b.bottom))
        intersection.takeIf { it.left < it.right && it.top < it.bottom }
    }
}

internal fun PixelBounds.containsPixel(x: Int, y: Int): Boolean = x >= left && x < right && y >= top && y < bottom
