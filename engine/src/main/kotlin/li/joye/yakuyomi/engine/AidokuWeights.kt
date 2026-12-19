package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.AidokuResources.toDoubleArray
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Port of Aidoku V2 `PipelineStyleForest` (`PipelineWeights.swift`):
 * sklearn gradient-boosted tree ensemble whose split threshold checks cast input features to Float32
 * (`x[f].toFloat().toDouble() <= threshold[node]`).
 */
internal class AidokuStyleForest(
    val base: Double,
    val rate: Double,
    val roots: IntArray,
    val feature: ShortArray,
    val threshold: DoubleArray,
    val left: IntArray,
    val right: IntArray,
    val value: DoubleArray,
) {
    fun logit(x: DoubleArray): Double {
        var z = base
        for (root in roots) {
            var node = root
            while (left[node] >= 0) {
                val xf = x[feature[node].toInt()].toFloat().toDouble()
                node = if (xf <= threshold[node]) left[node] else right[node]
            }
            z += rate * value[node]
        }
        return z
    }
}

/**
 * Port of Aidoku V2 `PipelineWeights.swift` binary reader for `PipelineWeights.bin` (409,872 B):
 * flat sequence of `<I` length-prefixed little-endian arrays (no magic header, no version field).
 */
internal object AidokuWeightFile {
    internal data class Tables(
        val fillPass1: AidokuStyleForest,
        val fillPass2: AidokuStyleForest,
        val outline: AidokuStyleForest,
        val lineEnds: AidokuStyleForest?,
    )

    val tables: Tables by lazy {
        val bytes = AidokuResources.readResourceBytes("aidoku_v2/PipelineWeights.bin")
            ?: error("Missing bundled Aidoku V2 resource: aidoku_v2/PipelineWeights.bin")
        parse(bytes)
    }

    internal fun parse(bytes: ByteArray): Tables {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

        fun readCount(elementBytes: Int): Int {
            check(buf.remaining() >= 4) { "Truncated PipelineWeights.bin array length at offset ${buf.position()}" }
            val count = buf.int.toLong() and 0xFFFFFFFFL
            val byteCount = count * elementBytes
            check(byteCount <= buf.remaining().toLong()) {
                "Truncated PipelineWeights.bin array payload: need $byteCount bytes, remaining ${buf.remaining()}"
            }
            return count.toInt()
        }

        fun skipFloatArray() {
            val count = readCount(4)
            buf.position(buf.position() + count * 4)
        }

        fun readDoubleArray(): DoubleArray {
            val count = readCount(8)
            return DoubleArray(count) { buf.double }
        }

        fun readIntArray(): IntArray {
            val count = readCount(4)
            return IntArray(count) { buf.int }
        }

        fun readShortArray(): ShortArray {
            val count = readCount(2)
            return ShortArray(count) { buf.short }
        }

        fun readForest(): AidokuStyleForest {
            val scalars = readDoubleArray()
            check(scalars.size == 2) { "Expected 2 forest scalars, got ${scalars.size}" }
            val roots = readIntArray()
            val feature = readShortArray()
            val threshold = readDoubleArray()
            val left = readIntArray()
            val right = readIntArray()
            val value = readDoubleArray()
            val nodeCount = feature.size
            check(
                threshold.size == nodeCount &&
                    left.size == nodeCount &&
                    right.size == nodeCount &&
                    value.size == nodeCount,
            ) {
                "Mismatched forest array sizes in PipelineWeights.bin"
            }
            return AidokuStyleForest(
                base = scalars[0],
                rate = scalars[1],
                roots = roots,
                feature = feature,
                threshold = threshold,
                left = left,
                right = right,
                value = value,
            )
        }

        // Retired MLP float arrays (3841f, 6785f)
        skipFloatArray()
        skipFloatArray()

        val fillPass1 = readForest()
        val fillPass2 = readForest()
        val outline = readForest()

        // Retired old_fillPeaks (100 trees)
        if (buf.hasRemaining()) {
            readForest()
        }
        val lineEnds = if (buf.hasRemaining()) {
            readForest()
        } else {
            null
        }
        check(!buf.hasRemaining()) {
            "Unexpected trailing bytes in PipelineWeights.bin: ${buf.remaining()}"
        }
        return Tables(
            fillPass1 = fillPass1,
            fillPass2 = fillPass2,
            outline = outline,
            lineEnds = lineEnds,
        )
    }
}

/** Style model parameters loaded from `PipelineWeights.bin` and `PipelineOutlineWidth.json`. */
internal object AidokuStyleParameters {
    val fillPass1: AidokuStyleForest get() = AidokuWeightFile.tables.fillPass1
    val fillPass2: AidokuStyleForest get() = AidokuWeightFile.tables.fillPass2
    val outline: AidokuStyleForest get() = AidokuWeightFile.tables.outline

    private val outlineParams: Pair<DoubleArray, DoubleArray> by lazy {
        val json = AidokuResources.readJsonObject("PipelineOutlineWidth")
            ?: error("Missing bundled Aidoku V2 resource: aidoku_v2/PipelineOutlineWidth.json")
        val presence = json.getJSONArray("presencePage").toDoubleArray()
        val ringLine = json.getJSONArray("ringLine").toDoubleArray()
        check(presence.size == 3 && ringLine.size == 3) {
            "Invalid PipelineOutlineWidth.json presencePage/ringLine sizes"
        }
        presence to ringLine
    }

    val outlinePage: DoubleArray get() = outlineParams.first
    val outlineWidthRing: Double get() = outlineParams.second[0]
    val outlineWidthFont: Double get() = outlineParams.second[1]
    val outlineWidthBias: Double get() = outlineParams.second[2]

    const val BOLD_RIDGE_RATIO = 0.151
    const val BOLD_LINE_COVER = 0.181

    fun isBold(measure: AidokuStyleEstimator.BoldMeasure): Boolean =
        measure.ridge >= BOLD_RIDGE_RATIO && measure.cover >= BOLD_LINE_COVER
}
