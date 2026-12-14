package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/**
 * Port of Aidoku V2 `PipelineRecognition.swift` + `NativeCoreMLRecognizer.swift` (Stage S3).
 *
 * - Exact manga line crop planning (`5%` short-side pad when `long >= 1.5 * short`,
 *   reading-order quad via [AidokuDirectionGeometry.readingQuad], `rotatedCCW = height / width >= 1.5`,
 *   dynamic width `32..640` or `..2400` when `naturalWidth > 2000`, `timeSteps = (width + 3) / 8`).
 * - Exact homography / axis-aligned bilinear resampling from white-composited page pixels
 *   into BGR planar `(channel / 127.5 - 1.0)` tensor `[3, 48, bucketWidth]` (zero-padded right margin).
 * - First-emission CTC collapse with optional [MangaNGram] top-4 visually-gated arbitration
 *   (preserving visual acceptance confidence).
 */
internal object AidokuPpocrRecognizer {
    const val TARGET_HEIGHT = 48
    private const val RECOGNITION_LINE_PAD_DIVISOR = 20.0 // 5% of short side

    data class Homography(
        val a: Double,
        val b: Double,
        val c: Double,
        val d: Double,
        val e: Double,
        val f: Double,
        val g: Double,
        val h: Double,
    )

    data class CropPlan(
        val resizedWidth: Int,
        val bucketWidth: Int,
        val timeSteps: Int,
        val rotatedCounterClockwise: Boolean,
        val cropWidth: Int,
        val cropHeight: Int,
        val orientedWidth: Int,
        val orientedHeight: Int,
        val homography: Homography,
    )

    data class PreparedTensor(
        val chw: FloatArray,
        val resizedWidth: Int,
        val bucketWidth: Int,
        val timeSteps: Int,
        val rotatedCounterClockwise: Boolean,
    )

    data class DecodedRead(
        val text: String,
        val confidence: Double,
    )

    data class EmittedCharacter(
        val text: String,
        val spanStart: Double,
        val spanEnd: Double,
    )

    data class CharacterRead(
        val read: DecodedRead,
        val characters: List<EmittedCharacter>,
        val rotatedCounterClockwise: Boolean = true,
    )

    /** Builds Aidoku's manga recognition crop plan for a raw detector/assembled polygon. */
    fun plan(polygon: List<Pt>): CropPlan? {
        if (polygon.size < 2 || polygon.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        var x0 = Double.POSITIVE_INFINITY
        var x1 = Double.NEGATIVE_INFINITY
        var y0 = Double.POSITIVE_INFINITY
        var y1 = Double.NEGATIVE_INFINITY
        for (p in polygon) {
            val px = p.x.toDouble()
            val py = p.y.toDouble()
            if (px < x0) x0 = px
            if (px > x1) x1 = px
            if (py < y0) y0 = py
            if (py > y1) y1 = py
        }
        val shortSide = min(x1 - x0, y1 - y0)
        val longSide = max(x1 - x0, y1 - y0)
        val pad = if (longSide >= 1.5 * shortSide) shortSide / RECOGNITION_LINE_PAD_DIVISOR else 0.0
        val midX = 0.5 * (x0 + x1)
        val midY = 0.5 * (y0 + y1)
        val padded = polygon.map { pt ->
            val dx = if (pt.x.toDouble() < midX) -pad else pad
            val dy = if (pt.y.toDouble() < midY) -pad else pad
            Pt((pt.x.toDouble() + dx).toFloat(), (pt.y.toDouble() + dy).toFloat())
        }
        val ordered = if (padded.size == 4) {
            AidokuDirectionGeometry.readingQuad(padded) ?: return null
        } else {
            padded
        }
        return planOrderedPolygon(ordered)
    }

    internal fun planOrderedPolygon(polygon: List<Pt>): CropPlan? {
        val quad = makeQuad(polygon) ?: return null
        val homography = makeHomography(quad) ?: return null
        val width = max(distance(quad[0], quad[1]), distance(quad[3], quad[2]))
        val height = max(distance(quad[0], quad[3]), distance(quad[1], quad[2]))
        if (!width.isFinite() || !height.isFinite() || width >= Int.MAX_VALUE || height >= Int.MAX_VALUE) {
            return null
        }
        val cropWidth = max(1, floor(width).toInt())
        val cropHeight = max(1, floor(height).toInt())
        if (cropWidth <= 1 || cropHeight <= 1) return null

        val rotated = height / width >= 1.5
        val orientedWidth = if (rotated) cropHeight else cropWidth
        val orientedHeight = if (rotated) cropWidth else cropHeight
        val ratio = orientedWidth.toDouble() / max(1, orientedHeight).toDouble()
        // rint matches Swift's .rounded(.toNearestOrEven).
        val naturalWidth = round(TARGET_HEIGHT.toDouble() * ratio)
        val cap = if (naturalWidth > 2000.0) 2400.0 else 640.0
        val desiredWidth = max(1.0, min(cap, naturalWidth)).toInt()
        val bucketWidth = max(32, desiredWidth)
        val timeSteps = (bucketWidth + 3) / 8
        return CropPlan(
            resizedWidth = desiredWidth,
            bucketWidth = bucketWidth,
            timeSteps = timeSteps,
            rotatedCounterClockwise = rotated,
            cropWidth = cropWidth,
            cropHeight = cropHeight,
            orientedWidth = orientedWidth,
            orientedHeight = orientedHeight,
            homography = homography,
        )
    }

    /** Samples an ROI from [bitmap] (avoiding full-page IntArray allocation) and builds BGR `[3, 48, W]`. */
    fun prepareFromBitmap(bitmap: Bitmap, plan: CropPlan): PreparedTensor? {
        val pageW = bitmap.width
        val pageH = bitmap.height
        if (pageW < 1 || pageH < 1) return null
        val h = plan.homography
        // Project the 4 unit-square corners (0,0), (1,0), (1,1), (0,1) to bound the required ROI on [bitmap].
        var minSrcX = pageW - 1.0
        var maxSrcX = 0.0
        var minSrcY = pageH - 1.0
        var maxSrcY = 0.0
        val isAffine = h.g == 0.0 && h.h == 0.0
        for (u in doubleArrayOf(0.0, 1.0)) {
            for (v in doubleArrayOf(0.0, 1.0)) {
                var px = h.a * u + h.b * v + h.c
                var py = h.d * u + h.e * v + h.f
                if (!isAffine) {
                    val denom = h.g * u + h.h * v + 1.0
                    if (!denom.isFinite() || abs(denom) <= 1e-7) return null
                    px /= denom
                    py /= denom
                }
                if (!px.isFinite() || !py.isFinite()) return null
                minSrcX = min(minSrcX, px)
                maxSrcX = max(maxSrcX, px)
                minSrcY = min(minSrcY, py)
                maxSrcY = max(maxSrcY, py)
            }
        }
        val roiX0 = (floor(minSrcX).toInt() - 2).coerceIn(0, pageW - 1)
        val roiY0 = (floor(minSrcY).toInt() - 2).coerceIn(0, pageH - 1)
        val roiX1 = (ceil(maxSrcX).toInt() + 2).coerceIn(roiX0, pageW - 1)
        val roiY1 = (ceil(maxSrcY).toInt() + 2).coerceIn(roiY0, pageH - 1)
        val roiW = roiX1 - roiX0 + 1
        val roiH = roiY1 - roiY0 + 1
        val roiPixels = IntArray(roiW * roiH)
        bitmap.getPixels(roiPixels, 0, roiW, roiX0, roiY0, roiW, roiH)
        return prepareFromRoi(
            roiArgb = roiPixels,
            roiOffsetX = roiX0,
            roiOffsetY = roiY0,
            roiWidth = roiW,
            roiHeight = roiH,
            pageWidth = pageW,
            pageHeight = pageH,
            plan = plan,
        )
    }

    internal fun prepareFromRoi(
        roiArgb: IntArray,
        roiOffsetX: Int,
        roiOffsetY: Int,
        roiWidth: Int,
        roiHeight: Int,
        pageWidth: Int,
        pageHeight: Int,
        plan: CropPlan,
    ): PreparedTensor? {
        if (pageWidth < 1 || pageHeight < 1 || roiWidth < 1 || roiHeight < 1) return null
        val targetWidth = plan.bucketWidth
        val planeSize = TARGET_HEIGHT * targetWidth
        val values = FloatArray(3 * planeSize) // zero-initialized -> right padding stays 0.0f
        val cropW = plan.cropWidth.toDouble()
        val cropH = plan.cropHeight.toDouble()
        val orientedW = plan.orientedWidth.toDouble()
        val orientedH = plan.orientedHeight.toDouble()
        val resizedW = plan.resizedWidth.toDouble()
        val sourceMaxX = (pageWidth - 1).toDouble()
        val sourceMaxY = (pageHeight - 1).toDouble()
        val h = plan.homography
        val isAffine = h.g == 0.0 && h.h == 0.0

        val colCoords = DoubleArray(plan.resizedWidth) { col ->
            val orientedX = (col.toDouble() + 0.5) * orientedW / resizedW - 0.5
            val denom = if (plan.rotatedCounterClockwise) cropH else cropW
            (orientedX / denom).coerceIn(0.0, 1.0)
        }
        val rowCoords = DoubleArray(TARGET_HEIGHT) { row ->
            val orientedY = (row.toDouble() + 0.5) * orientedH / TARGET_HEIGHT.toDouble() - 0.5
            if (plan.rotatedCounterClockwise) {
                (((plan.cropWidth - 1).toDouble() - orientedY) / cropW).coerceIn(0.0, 1.0)
            } else {
                (orientedY / cropH).coerceIn(0.0, 1.0)
            }
        }

        val roiMaxX = roiOffsetX + roiWidth - 1
        val roiMaxY = roiOffsetY + roiHeight - 1

        for (row in 0 until TARGET_HEIGHT) {
            val rowCoord = rowCoords[row]
            val outRowBase = row * targetWidth
            for (col in 0 until plan.resizedWidth) {
                val u = if (plan.rotatedCounterClockwise) rowCoord else colCoords[col]
                val v = if (plan.rotatedCounterClockwise) colCoords[col] else rowCoord
                var projX = h.a * u + h.b * v + h.c
                var projY = h.d * u + h.e * v + h.f
                if (!isAffine) {
                    val denom = h.g * u + h.h * v + 1.0
                    if (!denom.isFinite() || abs(denom) <= 1e-7) return null
                    projX /= denom
                    projY /= denom
                }
                val srcX = projX.coerceIn(0.0, sourceMaxX)
                val srcY = projY.coerceIn(0.0, sourceMaxY)
                if (!srcX.isFinite() || !srcY.isFinite()) return null
                val x0 = floor(srcX).toInt()
                val y0 = floor(srcY).toInt()
                val x1 = min(x0 + 1, pageWidth - 1)
                val y1 = min(y0 + 1, pageHeight - 1)
                val wx = srcX - x0.toDouble()
                val wy = srcY - y0.toDouble()
                val iwx = 1.0 - wx
                val iwy = 1.0 - wy

                val lx0 = (x0.coerceIn(roiOffsetX, roiMaxX)) - roiOffsetX
                val lx1 = (x1.coerceIn(roiOffsetX, roiMaxX)) - roiOffsetX
                val ly0 = (y0.coerceIn(roiOffsetY, roiMaxY)) - roiOffsetY
                val ly1 = (y1.coerceIn(roiOffsetY, roiMaxY)) - roiOffsetY

                val tl = roiArgb[ly0 * roiWidth + lx0]
                val tr = roiArgb[ly0 * roiWidth + lx1]
                val bl = roiArgb[ly1 * roiWidth + lx0]
                val br = roiArgb[ly1 * roiWidth + lx1]

                fun interp(shift: Int): Float {
                    val cTl = ((tl ushr shift) and 0xFF).toDouble()
                    val cTr = ((tr ushr shift) and 0xFF).toDouble()
                    val cBl = ((bl ushr shift) and 0xFF).toDouble()
                    val cBr = ((br ushr shift) and 0xFF).toDouble()
                    val top = cTl * iwx + cTr * wx
                    val bot = cBl * iwx + cBr * wx
                    val value = top * iwy + bot * wy
                    return (value / 127.5 - 1.0).toFloat()
                }

                val outIdx = outRowBase + col
                // Paddle RecResizeImg order: BGR planar, (channel / 127.5 - 1.0).
                values[outIdx] = interp(0) // B
                values[planeSize + outIdx] = interp(8) // G
                values[2 * planeSize + outIdx] = interp(16) // R
            }
        }
        return PreparedTensor(
            chw = values,
            resizedWidth = plan.resizedWidth,
            bucketWidth = plan.bucketWidth,
            timeSteps = plan.timeSteps,
            rotatedCounterClockwise = plan.rotatedCounterClockwise,
        )
    }

    /**
     * Decodes top-4 `(id, prob)` per timestep from [NcnnBackend.ocrPpocrTop4].
     * Class `0` is CTC blank; classes `1..dictionary.size` map to `dictionary[id - 1]`.
     */
    fun decodeTop4(
        topIds: IntArray,
        topProbs: FloatArray,
        timeSteps: Int,
        dictionary: List<String>,
        languageModel: MangaNGram? = null,
    ): DecodedRead = decodeTop4WithTokens(topIds, topProbs, timeSteps, dictionary, languageModel).first

    fun decodeTop4WithSpans(
        topIds: IntArray,
        topProbs: FloatArray,
        timeSteps: Int,
        bucketWidth: Int,
        resizedWidth: Int,
        dictionary: List<String>,
        languageModel: MangaNGram? = null,
        rotatedCounterClockwise: Boolean = true,
    ): CharacterRead {
        val (read, tokens) = decodeTop4WithTokens(topIds, topProbs, timeSteps, dictionary, languageModel)
        if (resizedWidth <= 0 || tokens.isEmpty() || bucketWidth <= 0) {
            return CharacterRead(read, emptyList(), rotatedCounterClockwise)
        }
        val runs = ArrayList<IntRange>(tokens.size)
        var prevIdx = -1
        for (step in 0 until timeSteps) {
            val idx = topIds[step * NcnnBackend.PPOCR_TOP_K]
            if (idx > 0) {
                if (idx == prevIdx && runs.isNotEmpty()) {
                    val last = runs[runs.lastIndex]
                    runs[runs.lastIndex] = last.first..step
                } else {
                    runs.add(step..step)
                }
            }
            prevIdx = idx
        }
        if (tokens.size != runs.size) {
            return CharacterRead(read, emptyList(), rotatedCounterClockwise)
        }
        val columns = bucketWidth.toDouble() / timeSteps.toDouble()
        val width = resizedWidth.toDouble()
        val emitted = ArrayList<EmittedCharacter>(runs.size)
        for (i in runs.indices) {
            val run = runs[i]
            val start = min(1.0, run.first.toDouble() * columns / width)
            val end = min(1.0, (run.last + 1).toDouble() * columns / width)
            emitted.add(EmittedCharacter(tokens[i], start, end))
        }
        return CharacterRead(read, emitted, rotatedCounterClockwise)
    }

    private fun decodeTop4WithTokens(
        topIds: IntArray,
        topProbs: FloatArray,
        timeSteps: Int,
        dictionary: List<String>,
        languageModel: MangaNGram? = null,
    ): Pair<DecodedRead, List<String>> {
        require(timeSteps in 1..400 && dictionary.isNotEmpty()) {
            "Invalid PP-OCRv6 CTC decode shape: timeSteps=$timeSteps dict=${dictionary.size}"
        }
        require(topIds.size >= timeSteps * NcnnBackend.PPOCR_TOP_K && topProbs.size >= timeSteps * NcnnBackend.PPOCR_TOP_K) {
            "Top-4 CTC arrays too small for timeSteps=$timeSteps"
        }

        // First-emission greedy collapse.
        var prevIdx = -1
        val greedyTokens = ArrayList<String>()
        val sb = StringBuilder()
        var confSum = 0.0
        var tokenCount = 0
        for (step in 0 until timeSteps) {
            val base = step * NcnnBackend.PPOCR_TOP_K
            val idx = topIds[base]
            val prob = topProbs[base]
            check(idx in 0..dictionary.size && prob.isFinite() && prob in 0f..1.001f) {
                "Malformed PP-OCRv6 CTC step=$step idx=$idx prob=$prob dict=${dictionary.size}"
            }
            if (idx > 0 && idx != prevIdx) {
                val tok = dictionary[idx - 1]
                greedyTokens.add(tok)
                sb.append(tok)
                confSum += prob.toDouble()
                tokenCount++
            }
            prevIdx = idx
        }
        if (tokenCount == 0) {
            return DecodedRead("", 0.0) to emptyList()
        }
        val visualConfidence = confSum / tokenCount.toDouble()
        val greedyText = sb.toString()
        if (languageModel == null) {
            return DecodedRead(greedyText, visualConfidence) to greedyTokens
        }

        // Build per-emitted-token top-4 candidate lists from the strongest emission frame in each run.
        val candidates = ArrayList<List<MangaNGram.Choice>>(tokenCount)
        prevIdx = -1
        for (step in 0 until timeSteps) {
            val base = step * NcnnBackend.PPOCR_TOP_K
            val idx = topIds[base]
            val score = topProbs[base].toDouble()
            if (idx > 0) {
                val baseChoice = MangaNGram.Choice(dictionary[idx - 1], score)
                if (idx != prevIdx) {
                    candidates.add(listOf(baseChoice))
                }
                val currentPeak = candidates.last().first().probability
                if (score >= currentPeak) {
                    val choices = ArrayList<MangaNGram.Choice>(NcnnBackend.PPOCR_TOP_K)
                    choices.add(baseChoice)
                    val seen = HashSet<Int>(8)
                    seen.add(idx)
                    for (rank in 0 until NcnnBackend.PPOCR_TOP_K) {
                        val altId = topIds[base + rank]
                        val altProb = topProbs[base + rank]
                        check(altId in 0..dictionary.size && altProb.isFinite() && altProb in 0f..1.001f) {
                            "Malformed PP-OCRv6 top-4 rank=$rank step=$step id=$altId prob=$altProb"
                        }
                        if (altId > 0 && seen.add(altId)) {
                            choices.add(MangaNGram.Choice(dictionary[altId - 1], altProb.toDouble()))
                        }
                    }
                    candidates[candidates.size - 1] = choices
                }
            }
            prevIdx = idx
        }
        if (candidates.size != tokenCount) {
            return DecodedRead(greedyText, visualConfidence) to greedyTokens
        }
        val correction = languageModel.correct(candidates)
        if (correction.changedTokens <= 0) {
            return DecodedRead(greedyText, visualConfidence) to greedyTokens
        }
        val correctedTokens = ArrayList<String>(correction.choices.size)
        val correctedText = buildString(greedyText.length) {
            for (c in correction.choices) {
                correctedTokens.add(c.text)
                append(c.text)
            }
        }
        // Visual acceptance confidence is preserved unchanged.
        return DecodedRead(correctedText, visualConfidence) to correctedTokens
    }

    private fun makeQuad(polygon: List<Pt>): Array<Pt>? {
        if (polygon.size < 2 || polygon.any { !it.x.isFinite() || !it.y.isFinite() }) return null
        if (polygon.size == 4) {
            val quad = arrayOf(polygon[0], polygon[1], polygon[2], polygon[3])
            return if (abs(signedArea(quad)) > 0.5) quad else null
        }
        val minX = polygon.minOf { it.x }
        val maxX = polygon.maxOf { it.x }
        val minY = polygon.minOf { it.y }
        val maxY = polygon.maxOf { it.y }
        if (maxX - minX <= 1f || maxY - minY <= 1f) return null
        return arrayOf(
            Pt(minX, minY),
            Pt(maxX, minY),
            Pt(maxX, maxY),
            Pt(minX, maxY),
        )
    }

    private fun makeHomography(quad: Array<Pt>): Homography? {
        val x0 = quad[0].x.toDouble()
        val y0 = quad[0].y.toDouble()
        val x1 = quad[1].x.toDouble()
        val y1 = quad[1].y.toDouble()
        val x2 = quad[2].x.toDouble()
        val y2 = quad[2].y.toDouble()
        val x3 = quad[3].x.toDouble()
        val y3 = quad[3].y.toDouble()
        val dx1 = x1 - x2
        val dx2 = x3 - x2
        val dx3 = x0 - x1 + x2 - x3
        val dy1 = y1 - y2
        val dy2 = y3 - y2
        val dy3 = y0 - y1 + y2 - y3
        val g: Double
        val h: Double
        if (abs(dx3) < 1e-7 && abs(dy3) < 1e-7) {
            g = 0.0
            h = 0.0
        } else {
            val denom = dx1 * dy2 - dx2 * dy1
            if (abs(denom) <= 1e-7) return null
            g = (dx3 * dy2 - dx2 * dy3) / denom
            h = (dx1 * dy3 - dx3 * dy1) / denom
        }
        val hom = Homography(
            a = x1 - x0 + g * x1,
            b = x3 - x0 + h * x3,
            c = x0,
            d = y1 - y0 + g * y1,
            e = y3 - y0 + h * y3,
            f = y0,
            g = g,
            h = h,
        )
        return if (
            hom.a.isFinite() && hom.b.isFinite() && hom.c.isFinite() &&
            hom.d.isFinite() && hom.e.isFinite() && hom.f.isFinite() &&
            hom.g.isFinite() && hom.h.isFinite()
        ) {
            hom
        } else {
            null
        }
    }

    private fun signedArea(quad: Array<Pt>): Double {
        var area = 0.0
        for (i in quad.indices) {
            val next = quad[(i + 1) % quad.size]
            area += quad[i].x.toDouble() * next.y.toDouble() - next.x.toDouble() * quad[i].y.toDouble()
        }
        return 0.5 * area
    }

    private fun distance(a: Pt, b: Pt): Double =
        hypot(b.x.toDouble() - a.x.toDouble(), b.y.toDouble() - a.y.toDouble())
}
