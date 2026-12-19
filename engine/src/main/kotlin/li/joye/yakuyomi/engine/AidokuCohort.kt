package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Port of Aidoku V2 `PipelineCohort.swift` (S9 size cohorts):
 * groups blocks whose source lettering shared a size so they paint at a common quarter-pixel size.
 */
internal object AidokuCohort {
    const val SNAP_RATIO = 1.08
    const val COHORT_RATIO = 1.22
    val STEPS: DoubleArray = doubleArrayOf(1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65)
    const val MINIMUM_PIXELS = 12.0
    const val VERTICAL_GUARD = 0.95

    data class Plan(
        val sources: DoubleArray,
        val caps: DoubleArray,
        val cohorts: List<List<Int>>,
    )

    fun plan(
        blocks: List<AidokuBlock>,
        raw: List<Double>,
        capRatio: (AidokuBlock) -> Double,
        floorPixels: Double,
        alone: (AidokuBlock) -> Boolean = { false },
    ): Plan {
        val sources = DoubleArray(raw.size) { raw[it] }
        val members = blocks.indices.sortedWith(compareBy({ raw[it] }, { it }))
        for (band in chains(members, raw, SNAP_RATIO)) {
            if (band.size < 2) continue
            val mid = median(band.map { raw[it] })
            for (index in band) sources[index] = mid
        }
        val loners = blocks.indices.filter { alone(blocks[it]) }.toHashSet()
        val cohorts = chains(
            members.filter { it !in loners },
            sources.toList(),
            COHORT_RATIO,
        ).filter { it.size >= 2 }.map { it.toMutableList() }.toMutableList()

        val grouped = cohorts.flatten().toHashSet()
        for (index in blocks.indices) {
            if (index in grouped || index in loners) continue
            var bestCohort = -1
            var bestDist = Double.POSITIVE_INFINITY
            for (ci in cohorts.indices) {
                val mid = median(cohorts[ci].map { sources[it] })
                val s = sources[index]
                if (max(mid, s) <= min(mid, s) * SNAP_RATIO) {
                    val dist = abs(mid - s)
                    if (dist < bestDist) {
                        bestDist = dist
                        bestCohort = ci
                    }
                }
            }
            if (bestCohort >= 0) cohorts[bestCohort].add(index)
        }

        val caps = DoubleArray(blocks.size) { i ->
            max(floorPixels, sources[i] * capRatio(blocks[i]))
        }
        for (cohort in cohorts) {
            val maxRatio = cohort.maxOfOrNull { capRatio(blocks[it]) } ?: 1.0
            val cap = max(floorPixels, median(cohort.map { sources[it] }) * maxRatio)
            for (index in cohort) caps[index] = cap
        }
        return Plan(sources, caps, cohorts)
    }

    /** Consecutive runs of [members] (sorted by value) within [ratio] of the run's first value. */
    fun chains(members: List<Int>, values: List<Double>, ratio: Double): List<List<Int>> {
        val result = ArrayList<MutableList<Int>>()
        for (index in members) {
            val last = result.lastOrNull()
            if (last != null && values[index] <= values[last[0]] * ratio) {
                last.add(index)
            } else {
                result.add(mutableListOf(index))
            }
        }
        return result
    }

    /** numpy-style median (mean of two middle values); 0.0 when empty. */
    fun median(values: List<Double>): Double {
        if (values.isEmpty()) return 0.0
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) * 0.5
    }

    /**
     * Smallest fit; horizontal fits pull it down to no less than [VERTICAL_GUARD] * smallest vertical
     * first fit ([firstFits], default [fits]).
     */
    fun lowestFit(
        fits: List<Double>,
        vertical: List<Boolean>,
        firstFits: List<Double>? = null,
    ): Double? {
        val low = fits.minOrNull() ?: return null
        val base = firstFits ?: fits
        var lowVerticalFirst = Double.POSITIVE_INFINITY
        var lowVerticalNow = Double.POSITIVE_INFINITY
        var anyVertical = false
        for (i in base.indices) {
            if (i < vertical.size && vertical[i]) {
                anyVertical = true
                if (base[i] < lowVerticalFirst) lowVerticalFirst = base[i]
            }
        }
        if (!anyVertical) return low
        for (i in fits.indices) {
            if (i < vertical.size && vertical[i] && fits[i] < lowVerticalNow) {
                lowVerticalNow = fits[i]
            }
        }
        return max(low, min(lowVerticalFirst * VERTICAL_GUARD, lowVerticalNow))
    }

    /**
     * Family's common quarter-pixel size: largest step in [STEPS] that [share] of members reached;
     * `null` when none reaches the lowest step.
     */
    fun familySize(
        cap: Double,
        fits: List<Double>,
        vertical: List<Boolean> = emptyList(),
        share: Double = 1.0,
    ): Double? {
        val minLimit = min(cap, MINIMUM_PIXELS)
        val sizes = STEPS.map { floor(cap * it * 4.0) / 4.0 }.filter { it >= minLimit }
        val lowest = sizes.lastOrNull() ?: return null
        val vertFlags = if (vertical.size == fits.size) vertical else List(fits.size) { false }
        var reached = fits.indices.filter { fits[it] >= lowest - 0.01 }
        val spared = min(
            max(0, reached.size - 1),
            floor(reached.size.toDouble() * (1.0 - share) + 1e-9).toInt(),
        )
        if (spared > 0) {
            reached = reached.sortedWith(compareBy({ fits[it] }, { it })).drop(spared)
        }
        val need = lowestFit(
            reached.map { fits[it] },
            reached.map { vertFlags[it] },
        ) ?: return null
        return sizes.firstOrNull { it <= need + 0.01 } ?: lowest
    }
}
