package li.joye.yakuyomi.engine

import kotlinx.coroutines.ensureActive
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.roundToInt

/** Alternate source crops are bounded and affect recognition only, never removal geometry. */
internal data class OcrAttempt(val stripPad: Int, val bicubic: Boolean)

internal fun ocrRecoveryAttempts(stripPad: Int, bicubic: Boolean): List<OcrAttempt> {
    val pad = stripPad.coerceAtLeast(0)
    fun expanded(extra: Int): Int = (pad.toLong() + extra).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    return listOf(
        OcrAttempt(pad, bicubic),
        OcrAttempt(expanded(4), !bicubic),
        OcrAttempt(expanded(8), bicubic),
    ).distinct()
}

/**
 * The first nonblank recognition wins. Native/capacity failures and cancellation deliberately
 * propagate; they must never be relabelled as a blank or intentionally ignored line.
 * [recognize] returns true only for a deliberate ignore policy, which stops recovery.
 */
internal suspend fun recognizeWithRecovery(
    line: TextLine,
    attempts: List<OcrAttempt>,
    recognize: suspend (OcrAttempt, Boolean) -> Boolean,
): Boolean {
    if (line.text.isNotBlank()) return false
    for ((index, attempt) in attempts.withIndex()) {
        val intentionallyKept = recognize(attempt, index == 0)
        if (intentionallyKept) return true
        if (line.text.isNotBlank()) return false
    }
    return false
}

/** A selected model result from one inverted source crop, before committing to the real line. */
internal data class OcrPolarityCandidate(
    val text: String,
    val direction: String,
    val probability: Float,
    val sourceQuad: List<Pt>,
)

internal fun acceptsInvertedOcrCandidate(candidate: OcrPolarityCandidate, minProbability: Float): Boolean =
    candidate.text.isNotBlank() && (candidate.direction == "h" || candidate.direction == "v") &&
        candidate.probability.isFinite() && candidate.probability >= maxOf(minProbability, 0.99f) &&
        candidate.sourceQuad.size == 4 && candidate.sourceQuad.all { it.x.isFinite() && it.y.isFinite() }

/**
 * Ordinary crop recovery must finish first. Require two different padding requests to agree;
 * successful/intentional text never enters this path. Rejected candidates leave the source line
 * untouched, and native/capacity failures, cancellation and fatal errors remain failures.
 * Two crop attempts do not imply only two native forwards: context/body selection is unchanged.
 */
internal suspend fun recoverInvertedOcr(
    line: TextLine,
    intentionallyKept: Boolean,
    stripPad: Int,
    minProbability: Float,
    recognize: suspend (Int) -> OcrPolarityCandidate?,
): Boolean {
    if (intentionallyKept || line.text.isNotBlank()) return false
    val firstPad = stripPad.coerceAtLeast(0)
    val secondPad = (firstPad.toLong() + 4).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    if (firstPad == secondPad) return false
    val first = recognize(firstPad) ?: return false
    if (!acceptsInvertedOcrCandidate(first, minProbability)) return false
    val second = recognize(secondPad) ?: return false
    if (!acceptsInvertedOcrCandidate(second, minProbability) ||
        first.text != second.text || first.direction != second.direction
    ) return false
    // Different padding requests can clamp to the same page-edge crop. They do not supply
    // a second observation unless the actual ordered sampling coordinates differ.
    if (first.sourceQuad.indices.all { index ->
        first.sourceQuad[index].x.toRawBits() == second.sourceQuad[index].x.toRawBits() &&
            first.sourceQuad[index].y.toRawBits() == second.sourceQuad[index].y.toRawBits()
    }) return false
    kotlinx.coroutines.currentCoroutineContext().ensureActive()
    line.text = first.text
    line.direction = first.direction
    return true
}

internal const val AXIS_AWARE_READING_EXTRA_PAD = 10
internal const val AXIS_AWARE_ORTHOGONAL_MAX_PAD = 2
internal const val AXIS_AWARE_MIN_PROB = 0.65f

internal data class AxisAwareCropPlan(
    val orderedQuad: List<Pt>,
    val isVertical: Boolean,
    val readingPad: Int,
    val orthogonalPad: Int,
)

internal data class OcrAxisAwareCandidate(
    val text: String,
    val direction: String,
    val probability: Float,
    val sourceQuad: List<Pt>,
)

internal fun sameOrderedQuadBits(a: List<Pt>, b: List<Pt>): Boolean =
    a.size == b.size && a.indices.all { index ->
        a[index].x.toRawBits() == b[index].x.toRawBits() &&
            a[index].y.toRawBits() == b[index].y.toRawBits()
    }

/**
 * Post-exhaustion asymmetric crop recovery: expands along the line's authoritative reading axis
 * while capping orthogonal padding to avoid bleeding into adjacent lines.
 */
@OptIn(InternalEngineApi::class)
internal fun buildAxisAwareRecoveryCrop(
    sourceQuad: List<Pt>,
    priorOrderedQuads: List<List<Pt>>,
    configuredStripPad: Int,
    pageWidth: Int,
    pageHeight: Int,
    orderQuad: (List<Pt>) -> Pair<List<Pt>, Boolean>,
): AxisAwareCropPlan? {
    if (pageWidth <= 0 || pageHeight <= 0 || sourceQuad.size != 4 ||
        sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null
    if (Geometry.convexHull(sourceQuad).size != 4) return null
    val rect = Geometry.minAreaRect(sourceQuad) ?: return null
    if (!rect.cx.isFinite() || !rect.cy.isFinite() || !rect.ux.isFinite() || !rect.uy.isFinite() ||
        !rect.w.isFinite() || !rect.h.isFinite() || rect.w <= 0f || rect.h <= 0f
    ) return null
    val (orderedSource, isVertical) = orderQuad(sourceQuad)
    if (!nondegenerateCropQuad(orderedSource)) return null
    // sortPnts orders corners as [LT, RT, RB, LB].
    val dx: Double
    val dy: Double
    if (isVertical) {
        dx = ((orderedSource[3].x - orderedSource[0].x) + (orderedSource[2].x - orderedSource[1].x)) / 2.0
        dy = ((orderedSource[3].y - orderedSource[0].y) + (orderedSource[2].y - orderedSource[1].y)) / 2.0
    } else {
        dx = ((orderedSource[1].x - orderedSource[0].x) + (orderedSource[2].x - orderedSource[3].x)) / 2.0
        dy = ((orderedSource[1].y - orderedSource[0].y) + (orderedSource[2].y - orderedSource[3].y)) / 2.0
    }
    val length = hypot(dx, dy)
    if (!length.isFinite() || length <= 0.0) return null
    val alignmentU = abs(rect.ux * dx / length + rect.uy * dy / length)
    val alignmentV = abs(-rect.uy * dx / length + rect.ux * dy / length)
    if (!alignmentU.isFinite() || !alignmentV.isFinite() || abs(alignmentU - alignmentV) <= 1e-6) return null
    val basePad = configuredStripPad.coerceAtLeast(0)
    val readingPad = (basePad.toLong() + AXIS_AWARE_READING_EXTRA_PAD)
        .coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    val orthogonalPad = minOf(basePad, AXIS_AWARE_ORTHOGONAL_MAX_PAD)
    val padU = if (alignmentU > alignmentV) readingPad.toFloat() else orthogonalPad.toFloat()
    val padV = if (alignmentU > alignmentV) orthogonalPad.toFloat() else readingPad.toFloat()
    val newW = rect.w + 2f * padU
    val newH = rect.h + 2f * padV
    if (!newW.isFinite() || !newH.isFinite() || newW <= 0f || newH <= 0f) return null
    val maxX = (pageWidth - 1).toFloat()
    val maxY = (pageHeight - 1).toFloat()
    val expanded = RotRect(rect.cx, rect.cy, rect.ux, rect.uy, newW, newH).corners().map {
        Pt(it.x.coerceIn(0f, maxX), it.y.coerceIn(0f, maxY))
    }
    if (!nondegenerateCropQuad(expanded)) return null
    val (orderedCandidate, candidateIsVertical) = orderQuad(expanded)
    if (candidateIsVertical != isVertical || !nondegenerateCropQuad(orderedCandidate)) return null
    if (sameOrderedQuadBits(orderedCandidate, orderedSource) ||
        priorOrderedQuads.any { sameOrderedQuadBits(orderedCandidate, it) }
    ) return null
    return AxisAwareCropPlan(orderedCandidate, isVertical, readingPad, orthogonalPad)
}

internal fun acceptsAxisAwareOcrCandidate(
    candidate: OcrAxisAwareCandidate,
    minProbability: Float,
): Boolean =
    candidate.text.isNotBlank() &&
        (candidate.direction == "h" || candidate.direction == "v") &&
        candidate.probability.isFinite() &&
        minProbability.isFinite() &&
        candidate.probability >= maxOf(minProbability, AXIS_AWARE_MIN_PROB) &&
        candidate.sourceQuad.size == 4 &&
        candidate.sourceQuad.all { it.x.isFinite() && it.y.isFinite() }

/**
 * Runs only after ordinary recovery exhausts without intentional ignore.
 * Rejected candidates leave [line] untouched; cancellation and fatal/native errors propagate.
 */
internal suspend fun recoverAxisAwareOcr(
    line: TextLine,
    intentionallyKept: Boolean,
    minProbability: Float,
    recognize: suspend () -> OcrAxisAwareCandidate?,
): Boolean {
    if (intentionallyKept || line.text.isNotBlank()) return false
    val candidate = recognize() ?: return false
    if (!acceptsAxisAwareOcrCandidate(candidate, minProbability) ||
        isNearSquareRotationNoise(candidate.text, line.quad)
    ) {
        return false
    }
    kotlinx.coroutines.currentCoroutineContext().ensureActive()
    line.text = candidate.text
    line.direction = candidate.direction
    return true
}

internal const val ORTHOGONAL_MAX_ASPECT_RATIO = 1.65f
internal const val ORTHOGONAL_MIN_PROB = 0.72f

@OptIn(InternalEngineApi::class)
internal fun isNearSquareOrthogonalQuad(sourceQuad: List<Pt>): Boolean {
    if (sourceQuad.size != 4 || sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() }) return false
    if (Geometry.convexHull(sourceQuad).size != 4) return false
    val rect = Geometry.minAreaRect(sourceQuad) ?: return false
    if (!rect.cx.isFinite() || !rect.cy.isFinite() || !rect.ux.isFinite() || !rect.uy.isFinite() ||
        !rect.w.isFinite() || !rect.h.isFinite() || rect.w <= 0f || rect.h <= 0f
    ) {
        return false
    }
    val aspect = maxOf(rect.w, rect.h) / minOf(rect.w, rect.h)
    return aspect.isFinite() && aspect <= ORTHOGONAL_MAX_ASPECT_RATIO
}

private val NEAR_SQUARE_ROTATION_NOISE_CODE_POINTS = intArrayOf(
    '%'.code, 0xFF05, // % ％
    '/'.code, 0xFF0F, // / ／
    '\\'.code, 0xFF3C, // \ ＼
    '_'.code, 0xFF3F, // _ ＿
    '='.code, 0xFF1D, // = ＝
    '^'.code, '+'.code, 0xFF0B,
    '|'.code, 0xFF5C, // | ｜
    '#'.code, '@'.code, '$'.code, '&'.code, '*'.code,
    ';'.code, ':'.code, ','.code, '`'.code,
    '<'.code, '>'.code, '('.code, ')'.code, '['.code, ']'.code, '{'.code, '}'.code,
)

internal fun isNearSquareRotationNoiseText(text: String): Boolean {
    val trimmed = text.trim()
    if (trimmed.isEmpty()) return false
    var nonWsCount = 0
    var offset = 0
    while (offset < trimmed.length) {
        val cp = trimmed.codePointAt(offset)
        offset += Character.charCount(cp)
        if (Character.isWhitespace(cp)) continue
        nonWsCount++
        if (cp !in NEAR_SQUARE_ROTATION_NOISE_CODE_POINTS) return false
    }
    return nonWsCount > 0
}

internal fun isNearSquareRotationNoise(text: String, sourceQuad: List<Pt>): Boolean =
    isNearSquareRotationNoiseText(text) && isNearSquareOrthogonalQuad(sourceQuad)

internal data class OrthogonalCropPlan(
    val orderedQuad: List<Pt>,
    val isVertical: Boolean,
    val stripPad: Int,
)

internal data class OcrOrthogonalCandidate(
    val text: String,
    val direction: String,
    val probability: Float,
    val sourceQuad: List<Pt>,
)

/**
 * Post-exhaustion orthogonal-orientation recovery for near-square short bubbles whose aspect ratio
 * sits near the 1:1 sortPnts boundary. Keeps sortPnts's [LT, RT, RB, LB] ordering intact and flips
 * only [OrthogonalCropPlan.isVertical] so tilted quads rotate by a true +/-90 degrees.
 */
@OptIn(InternalEngineApi::class)
internal fun buildOrthogonalRecoveryCrop(
    sourceQuad: List<Pt>,
    configuredStripPad: Int,
    pageWidth: Int,
    pageHeight: Int,
    orderQuad: (List<Pt>) -> Pair<List<Pt>, Boolean>,
): OrthogonalCropPlan? {
    if (pageWidth <= 0 || pageHeight <= 0 || sourceQuad.size != 4 ||
        sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() }
    ) return null
    if (Geometry.convexHull(sourceQuad).size != 4) return null
    val rect = Geometry.minAreaRect(sourceQuad) ?: return null
    if (!rect.cx.isFinite() || !rect.cy.isFinite() || !rect.ux.isFinite() || !rect.uy.isFinite() ||
        !rect.w.isFinite() || !rect.h.isFinite() || rect.w <= 0f || rect.h <= 0f
    ) return null
    val srcLong = maxOf(rect.w, rect.h)
    val srcShort = minOf(rect.w, rect.h)
    val srcAspect = srcLong / srcShort
    if (!srcAspect.isFinite() || srcAspect > ORTHOGONAL_MAX_ASPECT_RATIO) return null
    val basePad = configuredStripPad.coerceAtLeast(0)
    val maxX = (pageWidth - 1).toFloat()
    val maxY = (pageHeight - 1).toFloat()
    val expanded = if (basePad > 0) {
        val newW = rect.w + 2f * basePad.toFloat()
        val newH = rect.h + 2f * basePad.toFloat()
        if (!newW.isFinite() || !newH.isFinite() || newW <= 0f || newH <= 0f) return null
        RotRect(rect.cx, rect.cy, rect.ux, rect.uy, newW, newH).corners().map {
            Pt(it.x.coerceIn(0f, maxX), it.y.coerceIn(0f, maxY))
        }
    } else {
        sourceQuad
    }
    val (ordered, origIsV) = orderQuad(expanded)
    if (!nondegenerateCropQuad(ordered)) return null
    // sortPnts orders corners as [LT, RT, RB, LB]; verify rightward top/bottom and downward left/right.
    val hdx = ((ordered[1].x - ordered[0].x) + (ordered[2].x - ordered[3].x)) / 2.0
    val hdy = ((ordered[1].y - ordered[0].y) + (ordered[2].y - ordered[3].y)) / 2.0
    val vdx = ((ordered[3].x - ordered[0].x) + (ordered[2].x - ordered[1].x)) / 2.0
    val vdy = ((ordered[3].y - ordered[0].y) + (ordered[2].y - ordered[1].y)) / 2.0
    val hLen = hypot(hdx, hdy)
    val vLen = hypot(vdx, vdy)
    if (!hLen.isFinite() || !vLen.isFinite() || hLen < 1e-3 || vLen < 1e-3) return null
    val expAspect = (maxOf(hLen, vLen) / minOf(hLen, vLen)).toFloat()
    if (!expAspect.isFinite() || expAspect > ORTHOGONAL_MAX_ASPECT_RATIO) return null
    if (hdx <= 0.0 || vdy <= 0.0) return null
    return OrthogonalCropPlan(
        orderedQuad = ordered,
        isVertical = !origIsV,
        stripPad = basePad,
    )
}

internal fun isSubstantiveOrthogonalText(text: String): Boolean {
    val trimmed = text.trim()
    if (trimmed.isEmpty()) return false
    var nonWsCount = 0
    var soleNonWsCp = -1
    var cjkOrKanaSubstantive = 0
    var alnumCount = 0
    var hasCompoundExclamQuestion = false
    var expressiveMarkCount = 0
    var offset = 0
    while (offset < trimmed.length) {
        val cp = trimmed.codePointAt(offset)
        offset += Character.charCount(cp)
        if (Character.isWhitespace(cp)) continue
        nonWsCount++
        if (nonWsCount == 1) soleNonWsCp = cp
        when {
            isSubstantiveCjkOrKana(cp) -> cjkOrKanaSubstantive++
            isOrthogonalAlnum(cp) -> alnumCount++
            isCompoundExclamQuestion(cp) -> {
                hasCompoundExclamQuestion = true
                expressiveMarkCount++
            }
            cp == '!'.code || cp == '?'.code || cp == 0xFF01 || cp == 0xFF1F -> {
                expressiveMarkCount++
            }
        }
    }
    if (nonWsCount == 0) return false
    if (nonWsCount == 1 && isRotationAmbiguousSingleStroke(soleNonWsCp)) return false
    return cjkOrKanaSubstantive >= 1 ||
        alnumCount >= 2 ||
        hasCompoundExclamQuestion ||
        (expressiveMarkCount >= 2 && expressiveMarkCount == nonWsCount)
}

private fun isSubstantiveCjkOrKana(cp: Int): Boolean =
    cp in 0x3041..0x3096 || cp in 0x309D..0x309F ||
        cp in 0x30A1..0x30FA || cp in 0x30FD..0x30FF ||
        cp in 0x31F0..0x31FF ||
        cp in 0xFF66..0xFF6F || cp in 0xFF71..0xFF9D ||
        cp in 0x4E00..0x9FFF || cp in 0x3400..0x4DBF || cp in 0xF900..0xFAFF ||
        cp in 0x20000..0x2A6DF || cp in 0x2A700..0x323AF || cp in 0x2F800..0x2FA1F ||
        cp in 0x3005..0x3007 ||
        cp in 0xAC00..0xD7AF

private fun isOrthogonalAlnum(cp: Int): Boolean =
    cp in '0'.code..'9'.code ||
        cp in 'A'.code..'Z'.code ||
        cp in 'a'.code..'z'.code ||
        cp in 0xFF10..0xFF19 ||
        cp in 0xFF21..0xFF3A ||
        cp in 0xFF41..0xFF5A

private fun isCompoundExclamQuestion(cp: Int): Boolean =
    cp == 0x203C || cp == 0x203D || cp == 0x2047 || cp == 0x2048 || cp == 0x2049

private fun isRotationAmbiguousSingleStroke(cp: Int): Boolean =
    cp == 0x4E00 || cp == 0x4E28 || cp == 0x4E3F || cp == 0x4E36 ||
        cp == 0x30CE || cp == 0x30FD || cp == 0x309D || cp == 0x3005 ||
        cp == 0x30FC || cp == 0xFF70

internal fun acceptsOrthogonalOcrCandidate(
    candidate: OcrOrthogonalCandidate,
    minProbability: Float,
): Boolean =
    isSubstantiveOrthogonalText(candidate.text) &&
        (candidate.direction == "h" || candidate.direction == "v") &&
        candidate.probability.isFinite() &&
        minProbability.isFinite() &&
        candidate.probability >= maxOf(minProbability, ORTHOGONAL_MIN_PROB) &&
        candidate.sourceQuad.size == 4 &&
        candidate.sourceQuad.all { it.x.isFinite() && it.y.isFinite() }

/**
 * Runs only after ordinary and axis-aware recovery exhaust without intentional ignore.
 * Rejected candidates leave [line] untouched; cancellation and fatal/native errors propagate.
 */
internal suspend fun recoverOrthogonalOcr(
    line: TextLine,
    intentionallyKept: Boolean,
    minProbability: Float,
    recognize: suspend () -> OcrOrthogonalCandidate?,
): Boolean {
    if (intentionallyKept || line.text.isNotBlank()) return false
    val candidate = recognize() ?: return false
    if (!acceptsOrthogonalOcrCandidate(candidate, minProbability)) return false
    kotlinx.coroutines.currentCoroutineContext().ensureActive()
    line.text = candidate.text
    line.direction = candidate.direction
    return true
}

private const val ORTHOGONAL_TIGHTEN_MIN_PAPER_LUM = 140
private const val ORTHOGONAL_TIGHTEN_INK_DELTA = 36
private const val ORTHOGONAL_TIGHTEN_MIN_SPAN_PX = 28f
private const val ORTHOGONAL_TIGHTEN_MIN_SPAN_FRACTION = 0.42f
private const val ORTHOGONAL_TIGHTEN_MAX_SPAN_FRACTION = 0.78f

/**
 * Tightens only cross-axis paper margin on bright backgrounds for an orthogonal recovery crop.
 * Returns normalized cross-axis `[u0, u1]` bounds inside `[0, 1]`, or `null` when the input is
 * invalid, dark-background, blank, or already well-filled across its cross axis.
 */
internal fun computeTightenedCrossAxisFractionBounds(
    argbPixels: IntArray,
    stride: Int,
    offsetX: Int,
    offsetY: Int,
    regionWidth: Int,
    regionHeight: Int,
    orderedQuad: List<Pt>,
    isVertical: Boolean,
    stripPad: Int,
): Pair<Float, Float>? {
    if (regionWidth < 2 || regionHeight < 2 || stride < regionWidth) return null
    val requiredSize = (regionHeight.toLong() - 1L) * stride.toLong() + regionWidth.toLong()
    if (requiredSize <= 0L || argbPixels.size.toLong() < requiredSize) return null
    if (!nondegenerateCropQuad(orderedQuad)) return null
    val p0 = orderedQuad[0]
    val p1 = orderedQuad[1]
    val p2 = orderedQuad[2]
    val p3 = orderedQuad[3]
    val topLen = hypot((p1.x - p0.x).toDouble(), (p1.y - p0.y).toDouble())
    val bottomLen = hypot((p2.x - p3.x).toDouble(), (p2.y - p3.y).toDouble())
    val leftLen = hypot((p3.x - p0.x).toDouble(), (p3.y - p0.y).toDouble())
    val rightLen = hypot((p2.x - p1.x).toDouble(), (p2.y - p1.y).toDouble())
    val topBottomLen = ((topLen + bottomLen) * 0.5).toFloat()
    val leftRightLen = ((leftLen + rightLen) * 0.5).toFloat()
    val crossLen = if (isVertical) topBottomLen else leftRightLen
    val readLen = if (isVertical) leftRightLen else topBottomLen
    if (!crossLen.isFinite() || !readLen.isFinite() || crossLen < 8f || readLen < 8f) return null

    val sCross = crossLen.roundToInt().coerceIn(16, 256)
    val sRead = readLen.roundToInt().coerceIn(16, 256)
    val totalSamples = sCross * sRead
    val hist = IntArray(256)
    val sliceLums = IntArray(totalSamples)
    val maxPx = regionWidth - 1
    val maxPy = regionHeight - 1
    for (c in 0 until sCross) {
        val u = (c + 0.5f) / sCross
        val ax: Float
        val ay: Float
        val bx: Float
        val by: Float
        if (isVertical) {
            ax = p0.x + (p1.x - p0.x) * u
            ay = p0.y + (p1.y - p0.y) * u
            bx = p3.x + (p2.x - p3.x) * u
            by = p3.y + (p2.y - p3.y) * u
        } else {
            ax = p0.x + (p3.x - p0.x) * u
            ay = p0.y + (p3.y - p0.y) * u
            bx = p1.x + (p2.x - p1.x) * u
            by = p1.y + (p2.y - p1.y) * u
        }
        val dx = bx - ax
        val dy = by - ay
        val rowBase = c * sRead
        for (s in 0 until sRead) {
            val v = (s + 0.5f) / sRead
            val px = ((ax + dx * v).roundToInt().toLong() - offsetX.toLong()).coerceIn(0L, maxPx.toLong()).toInt()
            val py = ((ay + dy * v).roundToInt().toLong() - offsetY.toLong()).coerceIn(0L, maxPy.toLong()).toInt()
            val pxVal = argbPixels[py * stride + px]
            val lum = (77 * ((pxVal shr 16) and 0xFF) + 150 * ((pxVal shr 8) and 0xFF) + 29 * (pxVal and 0xFF)) shr 8
            sliceLums[rowBase + s] = lum
            hist[lum]++
        }
    }

    val targetCount = (totalSamples * 85 + 99) / 100
    var cumulative = 0
    var paperLum = 255
    for (l in 0..255) {
        cumulative += hist[l]
        if (cumulative >= targetCount) {
            paperLum = l
            break
        }
    }
    if (paperLum < ORTHOGONAL_TIGHTEN_MIN_PAPER_LUM) return null

    val inkThreshold = paperLum - ORTHOGONAL_TIGHTEN_INK_DELTA
    var firstInkC = -1
    var lastInkC = -1
    for (c in 0 until sCross) {
        val rowBase = c * sRead
        var inkHits = 0
        for (s in 0 until sRead) {
            if (sliceLums[rowBase + s] <= inkThreshold) {
                inkHits++
                if (inkHits >= 2) break
            }
        }
        if (inkHits >= 2) {
            if (firstInkC < 0) firstInkC = c
            lastInkC = c
        }
    }
    if (firstInkC < 0) return null

    val padPx = maxOf(stripPad.coerceAtLeast(0), 4).toFloat()
    val inkStartPx = (firstInkC.toFloat() / sCross) * crossLen
    val inkEndPx = ((lastInkC + 1).toFloat() / sCross) * crossLen
    val rawStart = inkStartPx - padPx
    val rawEnd = inkEndPx + padPx
    val minSpan = maxOf(ORTHOGONAL_TIGHTEN_MIN_SPAN_PX, ORTHOGONAL_TIGHTEN_MIN_SPAN_FRACTION * crossLen)
    var start: Float
    var end: Float
    if (rawEnd - rawStart < minSpan) {
        val center = (rawStart + rawEnd) * 0.5f
        start = center - minSpan * 0.5f
        end = center + minSpan * 0.5f
    } else {
        start = rawStart
        end = rawEnd
    }
    start = start.coerceIn(0f, crossLen)
    end = end.coerceIn(0f, crossLen)
    if (end - start < minSpan && crossLen > minSpan) {
        if (start <= 0f) {
            start = 0f
            end = minSpan
        } else if (end >= crossLen) {
            end = crossLen
            start = crossLen - minSpan
        }
    }
    if (end - start > ORTHOGONAL_TIGHTEN_MAX_SPAN_FRACTION * crossLen) return null
    val u0 = (start / crossLen).coerceIn(0f, 1f)
    val u1 = (end / crossLen).coerceIn(0f, 1f)
    if (!u0.isFinite() || !u1.isFinite() || u1 <= u0) return null
    return u0 to u1
}

/**
 * Applies cross-axis whitespace tightening to [orderedQuad] (`[LT, RT, RB, LB]`) while preserving
 * winding order and reading-axis extent. Returns [orderedQuad] unchanged when tightening is skipped.
 */
internal fun tightenOrthogonalCrossAxisQuad(
    argbPixels: IntArray,
    stride: Int,
    offsetX: Int,
    offsetY: Int,
    regionWidth: Int,
    regionHeight: Int,
    orderedQuad: List<Pt>,
    isVertical: Boolean,
    stripPad: Int,
): List<Pt> {
    val bounds = computeTightenedCrossAxisFractionBounds(
        argbPixels = argbPixels,
        stride = stride,
        offsetX = offsetX,
        offsetY = offsetY,
        regionWidth = regionWidth,
        regionHeight = regionHeight,
        orderedQuad = orderedQuad,
        isVertical = isVertical,
        stripPad = stripPad,
    ) ?: return orderedQuad
    val (u0, u1) = bounds
    if (!u0.isFinite() || !u1.isFinite() || u1 - u0 <= 1e-4f) return orderedQuad
    val p0 = orderedQuad[0]
    val p1 = orderedQuad[1]
    val p2 = orderedQuad[2]
    val p3 = orderedQuad[3]
    val tightened = if (isVertical) {
        listOf(
            lerpPt(p0, p1, u0),
            lerpPt(p0, p1, u1),
            lerpPt(p3, p2, u1),
            lerpPt(p3, p2, u0),
        )
    } else {
        listOf(
            lerpPt(p0, p3, u0),
            lerpPt(p1, p2, u0),
            lerpPt(p1, p2, u1),
            lerpPt(p0, p3, u1),
        )
    }
    if (!nondegenerateCropQuad(tightened)) return orderedQuad
    val topLen = hypot((tightened[1].x - tightened[0].x).toDouble(), (tightened[1].y - tightened[0].y).toDouble())
    val bottomLen = hypot((tightened[2].x - tightened[3].x).toDouble(), (tightened[2].y - tightened[3].y).toDouble())
    val leftLen = hypot((tightened[3].x - tightened[0].x).toDouble(), (tightened[3].y - tightened[0].y).toDouble())
    val rightLen = hypot((tightened[2].x - tightened[1].x).toDouble(), (tightened[2].y - tightened[1].y).toDouble())
    val topBottomLen = (topLen + bottomLen) * 0.5
    val leftRightLen = (leftLen + rightLen) * 0.5
    if (!topBottomLen.isFinite() || !leftRightLen.isFinite() || topBottomLen <= 0.0 || leftRightLen <= 0.0) {
        return orderedQuad
    }
    return tightened
}

private fun lerpPt(a: Pt, b: Pt, t: Float): Pt = Pt(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)

internal const val SIBLING_OVERLAP_MIN_PROB = 0.65f

internal data class SiblingDeoverlapCropPlan(
    val orderedQuad: List<Pt>,
    val isVertical: Boolean,
    val stripPad: Int,
)

internal data class OcrSiblingDeoverlapCandidate(
    val text: String,
    val direction: String,
    val probability: Float,
    val sourceQuad: List<Pt>,
)

/**
 * Post-exhaustion sibling cross-axis de-overlap recovery: trims the intruded cross-axis side(s)
 * caused by an overlapping same-direction sibling line without flipping authoritative [isVertical].
 */
@OptIn(InternalEngineApi::class)
internal fun buildSiblingDeoverlapRecoveryCrop(
    sourceQuad: List<Pt>,
    siblingQuads: List<List<Pt>>,
    configuredStripPad: Int,
    pageWidth: Int,
    pageHeight: Int,
    orderQuad: (List<Pt>) -> Pair<List<Pt>, Boolean>,
): SiblingDeoverlapCropPlan? {
    if (pageWidth <= 0 || pageHeight <= 0 || sourceQuad.size != 4 ||
        sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() } || siblingQuads.isEmpty()
    ) return null
    val (ordered, isV) = orderQuad(sourceQuad)
    if (!nondegenerateCropQuad(ordered)) return null
    val lt = ordered[0]
    val rt = ordered[1]
    val rb = ordered[2]
    val lb = ordered[3]
    val crossDx: Double
    val crossDy: Double
    val readDx: Double
    val readDy: Double
    if (isV) {
        crossDx = ((rt.x - lt.x) + (rb.x - lb.x)) * 0.5
        crossDy = ((rt.y - lt.y) + (rb.y - lb.y)) * 0.5
        readDx = ((lb.x - lt.x) + (rb.x - rt.x)) * 0.5
        readDy = ((lb.y - lt.y) + (rb.y - rt.y)) * 0.5
    } else {
        crossDx = ((lb.x - lt.x) + (rb.x - rt.x)) * 0.5
        crossDy = ((lb.y - lt.y) + (rb.y - rt.y)) * 0.5
        readDx = ((rt.x - lt.x) + (rb.x - lb.x)) * 0.5
        readDy = ((rt.y - lt.y) + (rb.y - lb.y)) * 0.5
    }
    val crossLenD = hypot(crossDx, crossDy)
    val readLenD = hypot(readDx, readDy)
    val crossLen = crossLenD.toFloat()
    val readLen = readLenD.toFloat()
    if (!crossLen.isFinite() || !readLen.isFinite() || crossLen < 16f || readLen < 16f) return null
    val uCrossX = crossDx / crossLenD
    val uCrossY = crossDy / crossLenD
    val uReadX = readDx / readLenD
    val uReadY = readDy / readLenD
    val origin = lt

    val srcMinX = ordered.minOf { it.x }
    val srcMaxX = ordered.maxOf { it.x }
    val srcMinY = ordered.minOf { it.y }
    val srcMaxY = ordered.maxOf { it.y }

    var bestTrimStart = 0f
    var bestTrimEnd = crossLen
    var trimmedStart = false
    var trimmedEnd = false
    val startMin = 0.18f * crossLen
    val startMax = 0.75f * crossLen
    val endMin = 0.25f * crossLen
    val endMax = 0.82f * crossLen

    for (sib in siblingQuads) {
        if (sib === sourceQuad || sib.size != 4 || sib.any { !it.x.isFinite() || !it.y.isFinite() }) continue
        var sibMinX = Float.POSITIVE_INFINITY
        var sibMaxX = Float.NEGATIVE_INFINITY
        var sibMinY = Float.POSITIVE_INFINITY
        var sibMaxY = Float.NEGATIVE_INFINITY
        for (pt in sib) {
            if (pt.x < sibMinX) sibMinX = pt.x
            if (pt.x > sibMaxX) sibMaxX = pt.x
            if (pt.y < sibMinY) sibMinY = pt.y
            if (pt.y > sibMaxY) sibMaxY = pt.y
        }
        if (sibMaxX <= srcMinX || sibMinX >= srcMaxX || sibMaxY <= srcMinY || sibMinY >= srcMaxY) continue
        val (sibOrdered, sibIsV) = orderQuad(sib)
        if (sibIsV != isV || !nondegenerateCropQuad(sibOrdered)) continue

        var sibC0 = Float.POSITIVE_INFINITY
        var sibC1 = Float.NEGATIVE_INFINITY
        var sibR0 = Float.POSITIVE_INFINITY
        var sibR1 = Float.NEGATIVE_INFINITY
        for (pt in sib) {
            val dx = (pt.x - origin.x).toDouble()
            val dy = (pt.y - origin.y).toDouble()
            val c = (dx * uCrossX + dy * uCrossY).toFloat()
            val r = (dx * uReadX + dy * uReadY).toFloat()
            if (c < sibC0) sibC0 = c
            if (c > sibC1) sibC1 = c
            if (r < sibR0) sibR0 = r
            if (r > sibR1) sibR1 = r
        }
        val sibReadSpan = sibR1 - sibR0
        val minReadSpan = minOf(readLen, sibReadSpan)
        if (!minReadSpan.isFinite() || minReadSpan <= 0f) continue
        val readOverlap = minOf(readLen, sibR1) - maxOf(0f, sibR0)
        if (readOverlap < 0.50f * minReadSpan) continue

        if (sibC0 <= 2f && sibC1 in startMin..startMax) {
            bestTrimStart = maxOf(bestTrimStart, sibC1 - 2f)
            trimmedStart = true
        }
        if (sibC1 >= crossLen - 2f && sibC0 in endMin..endMax) {
            bestTrimEnd = minOf(bestTrimEnd, sibC0 + 2f)
            trimmedEnd = true
        }
    }

    if (!trimmedStart && !trimmedEnd) return null
    val remainingCross = bestTrimEnd - bestTrimStart
    if (!remainingCross.isFinite() || remainingCross < maxOf(14f, 0.35f * crossLen)) return null

    val basePad = configuredStripPad.coerceAtLeast(0)
    val c0 = if (trimmedStart) bestTrimStart.toDouble() else -basePad.toDouble()
    val c1 = if (trimmedEnd) bestTrimEnd.toDouble() else crossLenD + basePad.toDouble()
    val r0 = -basePad.toDouble()
    val r1 = readLenD + basePad.toDouble()
    val maxX = (pageWidth - 1).toDouble()
    val maxY = (pageHeight - 1).toDouble()
    fun corner(c: Double, r: Double): Pt = Pt(
        (origin.x + uCrossX * c + uReadX * r).coerceIn(0.0, maxX).toFloat(),
        (origin.y + uCrossY * c + uReadY * r).coerceIn(0.0, maxY).toFloat(),
    )
    val candidate = if (isV) {
        listOf(
            corner(c0, r0),
            corner(c1, r0),
            corner(c1, r1),
            corner(c0, r1),
        )
    } else {
        listOf(
            corner(c0, r0),
            corner(c0, r1),
            corner(c1, r1),
            corner(c1, r0),
        )
    }
    if (!nondegenerateCropQuad(candidate) || sameOrderedQuadBits(candidate, ordered)) return null
    return SiblingDeoverlapCropPlan(
        orderedQuad = candidate,
        isVertical = isV,
        stripPad = basePad,
    )
}

internal fun acceptsSiblingDeoverlapOcrCandidate(
    candidate: OcrSiblingDeoverlapCandidate,
    minProbability: Float,
): Boolean =
    candidate.text.isNotBlank() &&
        (candidate.direction == "h" || candidate.direction == "v") &&
        candidate.probability.isFinite() &&
        minProbability.isFinite() &&
        candidate.probability >= maxOf(minProbability, SIBLING_OVERLAP_MIN_PROB) &&
        candidate.sourceQuad.size == 4 &&
        candidate.sourceQuad.all { it.x.isFinite() && it.y.isFinite() }

/**
 * Runs only after ordinary, axis-aware, and orthogonal recovery exhaust without intentional ignore.
 * Rejected candidates leave [line] untouched; cancellation and fatal/native errors propagate.
 */
internal suspend fun recoverSiblingDeoverlapOcr(
    line: TextLine,
    intentionallyKept: Boolean,
    minProbability: Float,
    recognize: suspend () -> OcrSiblingDeoverlapCandidate?,
): Boolean {
    if (intentionallyKept || line.text.isNotBlank()) return false
    val candidate = recognize() ?: return false
    if (!acceptsSiblingDeoverlapOcrCandidate(candidate, minProbability)) return false
    kotlinx.coroutines.currentCoroutineContext().ensureActive()
    line.text = candidate.text
    line.direction = candidate.direction
    return true
}

internal data class OcrSlantedReverseCandidate(
    val text: String,
    val direction: String,
    val probability: Float,
    val sourceQuad: List<Pt>,
)

/**
 * A steeply slanted horizontal line tilted counter-clockwise past -45 degrees (bottom-left to
 * top-right) has |dx| <= |dy|, so sortPnts orders it as vertical top-right to bottom-left and
 * postRotate(-90) flips the warped strip 180 degrees upside down. Only elongated downward-leftward
 * vertical-ordered quads can hit this ambiguity; upright vertical and horizontal text skip it.
 */
internal fun isSlantedVerticalReverseCandidate(
    orderedQuad: List<Pt>,
    isVertical: Boolean,
): Boolean {
    if (!isVertical || orderedQuad.size != 4 ||
        orderedQuad.any { !it.x.isFinite() || !it.y.isFinite() }
    ) {
        return false
    }
    val dx = (orderedQuad[3].x - orderedQuad[0].x) + (orderedQuad[2].x - orderedQuad[1].x)
    val dy = (orderedQuad[3].y - orderedQuad[0].y) + (orderedQuad[2].y - orderedQuad[1].y)
    if (!dx.isFinite() || !dy.isFinite() || dy <= 0f || -dx < dy * 0.5f) return false
    val acrossX = (orderedQuad[1].x - orderedQuad[0].x) + (orderedQuad[2].x - orderedQuad[3].x)
    val acrossY = (orderedQuad[1].y - orderedQuad[0].y) + (orderedQuad[2].y - orderedQuad[3].y)
    if (!acrossX.isFinite() || !acrossY.isFinite()) return false
    val longLen = hypot(dx.toDouble(), dy.toDouble())
    val shortLen = hypot(acrossX.toDouble(), acrossY.toDouble())
    return longLen.isFinite() && shortLen.isFinite() && shortLen > 0.0 && longLen >= 2.0 * shortLen
}

internal const val SLANTED_REVERSE_REPLACE_MARGIN = 0.03f

internal fun canSkipReversedSlantedRead(
    originalText: String,
    originalProb: Float,
    minProbability: Float,
): Boolean =
    originalText.isNotBlank() &&
        originalProb.isFinite() &&
        minProbability.isFinite() &&
        originalProb >= minProbability &&
        isSubstantiveOrthogonalText(originalText) &&
        originalProb > 1.0f - SLANTED_REVERSE_REPLACE_MARGIN

internal fun shouldPreferReversedSlantedRead(
    originalText: String,
    originalProb: Float,
    reversedText: String,
    reversedProb: Float,
    minProbability: Float,
): Boolean {
    if (reversedText.isBlank() || !reversedProb.isFinite() || !minProbability.isFinite() ||
        reversedProb < minProbability
    ) {
        return false
    }
    val originalValid = originalText.isNotBlank() && originalProb.isFinite() && originalProb >= minProbability
    if (!originalValid) return true
    val reversedSubstantive = isSubstantiveOrthogonalText(reversedText)
    if (!isSubstantiveOrthogonalText(originalText)) {
        return reversedSubstantive || reversedProb > originalProb
    }
    return reversedSubstantive && reversedProb >= originalProb + SLANTED_REVERSE_REPLACE_MARGIN
}

/**
 * Checks a 180-degree-reversed strip on steeply slanted vertical-ordered quads right after
 * ordinary recovery. Only replaces an empty/low-confidence or strictly lower-confidence read.
 */
internal suspend fun recoverSlantedReversedOcr(
    line: TextLine,
    intentionallyKept: Boolean,
    preexisting: Boolean,
    originalProb: Float,
    minProbability: Float,
    recognize: suspend () -> OcrSlantedReverseCandidate?,
): Boolean {
    if (intentionallyKept || preexisting) return false
    val candidate = recognize() ?: return false
    if ((candidate.direction != "h" && candidate.direction != "v") ||
        candidate.sourceQuad.size != 4 ||
        candidate.sourceQuad.any { !it.x.isFinite() || !it.y.isFinite() } ||
        !shouldPreferReversedSlantedRead(
            originalText = line.text,
            originalProb = originalProb,
            reversedText = candidate.text,
            reversedProb = candidate.probability,
            minProbability = minProbability,
        )
    ) {
        return false
    }
    kotlinx.coroutines.currentCoroutineContext().ensureActive()
    line.text = candidate.text
    line.direction = candidate.direction
    return true
}
