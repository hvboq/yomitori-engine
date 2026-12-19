package li.joye.yakuyomi.engine

import kotlin.math.ceil
import kotlin.math.floor

/**
 * Port of Aidoku V2 `NativeTranslationFontFitSearch.swift`:
 * searches the exact quarter-pixel sizes that the layout and painter retain.
 */
internal object AidokuFontFitSearch {
    fun largestFitting(
        minimum: Double,
        maximum: Double,
        fits: (Double) -> Boolean,
    ): Double? {
        if (!minimum.isFinite() || !maximum.isFinite() || minimum <= 0.0 || maximum < minimum ||
            maximum * 4.0 >= Int.MAX_VALUE.toDouble() || !fits(minimum)
        ) {
            return null
        }
        var low = ceil(minimum * 4.0).toInt()
        var high = floor(maximum * 4.0).toInt()
        var accepted = minimum
        while (low <= high) {
            val middle = low + (high - low) / 2
            val candidate = middle.toDouble() / 4.0
            if (fits(candidate)) {
                accepted = candidate
                low = middle + 1
            } else {
                high = middle - 1
            }
        }
        return accepted
    }
}
