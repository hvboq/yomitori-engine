package li.joye.yakuyomi.engine

import java.text.BreakIterator
import java.util.Locale

/** Keep platform graphemes intact, including emoji sequences on older Android break iterators. */
internal fun textClusters(text: String): List<String> {
    val iterator = BreakIterator.getCharacterInstance(Locale.ROOT).apply { setText(text) }
    val result = ArrayList<String>()
    var start = iterator.first()
    var end = iterator.next()
    while (end != BreakIterator.DONE) {
        val cluster = text.substring(start, end)
        val cp = cluster.codePointAt(0)
        val type = Character.getType(cp)
        val extension = type == Character.NON_SPACING_MARK.toInt() ||
            type == Character.COMBINING_SPACING_MARK.toInt() || type == Character.ENCLOSING_MARK.toInt() ||
            cp == 0x200D || cp in 0xFE00..0xFE0F || cp in 0xE0100..0xE01EF || cp in 0x1F3FB..0x1F3FF
        val previous = result.lastOrNull()
        val flagPair = cp in 0x1F1E6..0x1F1FF && previous != null &&
            previous.codePointCount(0, previous.length) == 1 && previous.codePointAt(0) in 0x1F1E6..0x1F1FF
        if (previous != null && (extension || previous.endsWith('\u200D') || flagPair)) {
            result[result.lastIndex] = previous + cluster
        } else {
            result.add(cluster)
        }
        start = end
        end = iterator.next()
    }
    return result
}

internal fun hasHangul(text: String): Boolean = text.any(::isHangulChar)

private fun isHangulChar(c: Char): Boolean =
    c.code in 0xAC00..0xD7A3 || c.code in 0x1100..0x11FF || c.code in 0x3130..0x318F ||
        c.code in 0xA960..0xA97F || c.code in 0xD7B0..0xD7FF

/** Padding must not consume most of a narrow Korean bubble's usable width. */
internal fun horizontalWrapWidth(width: Float, size: Int, rowTrim: Int): Float =
    width - minOf(rowTrim.coerceAtLeast(0) * size.toFloat(), width * 0.25f)

internal data class WrappedTranslation(val lines: List<String>, val midWordSplits: Int)

internal class PreparedParagraph(
    val fullText: String,
    val cellOffsets: IntArray,
    val isBlank: BooleanArray,
    val legalBreak: BooleanArray,
    val firstNonBlank: Int,
    val tailEnd: Int,
    val hangul: IntArray,
    val finalWordStart: Int,
) {
    val cellCount: Int get() = isBlank.size

    /** Exact equivalent of cells.subList(from, to).joinToString("").trimEnd() as char range [start, end). */
    fun trimmedCharEnd(from: Int, to: Int): Int {
        val start = cellOffsets[from]
        var end = cellOffsets[to]
        while (end > start && fullText[end - 1].isWhitespace()) end--
        return end
    }

    fun lineString(from: Int, to: Int): String = fullText.substring(cellOffsets[from], trimmedCharEnd(from, to))
}

internal class PreparedText(
    val paragraphs: List<PreparedParagraph>,
    val hasHangul: Boolean,
)

internal fun prepareTranslationText(text: String): PreparedText {
    val rawParagraphs = text.replace("\r\n", "\n").replace('\r', '\n').split('\n')
    val prepared = ArrayList<PreparedParagraph>(rawParagraphs.size)
    var anyHangul = false
    for (paragraph in rawParagraphs) {
        val item = prepareParagraph(textClusters(paragraph))
        if (item.tailEnd > 0 && item.hangul[0] > 0) anyHangul = true
        prepared.add(item)
    }
    return PreparedText(prepared, anyHangul)
}

internal fun prepareParagraph(cells: List<String>): PreparedParagraph {
    val n = cells.size
    if (n == 0) {
        return PreparedParagraph(
            fullText = "",
            cellOffsets = IntArray(1),
            isBlank = BooleanArray(0),
            legalBreak = BooleanArray(1) { true },
            firstNonBlank = 0,
            tailEnd = 0,
            hangul = IntArray(1),
            finalWordStart = 0,
        )
    }
    val cellOffsets = IntArray(n + 1)
    val isBlank = BooleanArray(n)
    val sb = StringBuilder(n)
    var firstNonBlank = -1
    var tailEnd = 0
    // Single pass over cells preserves O(N) cluster reads for custom List implementations.
    for (i in 0 until n) {
        val cell = cells[i]
        cellOffsets[i] = sb.length
        sb.append(cell)
        val blank = cell.isBlank()
        isBlank[i] = blank
        if (!blank) {
            if (firstNonBlank < 0) firstNonBlank = i
            tailEnd = i + 1
        }
    }
    cellOffsets[n] = sb.length
    val fullText = sb.toString()
    if (tailEnd == 0) {
        return PreparedParagraph(
            fullText = fullText,
            cellOffsets = cellOffsets,
            isBlank = isBlank,
            legalBreak = BooleanArray(n + 1) { true },
            firstNonBlank = 0,
            tailEnd = 0,
            hangul = IntArray(1),
            finalWordStart = 0,
        )
    }
    val hangul = IntArray(n + 1)
    var finalWordStart = 0
    for (i in tailEnd - 1 downTo 0) {
        val cStart = cellOffsets[i]
        val cEnd = cellOffsets[i + 1]
        var cellHasHangul = false
        var allNoLineStart = true
        for (k in cStart until cEnd) {
            val ch = fullText[k]
            if (!cellHasHangul && isHangulChar(ch)) cellHasHangul = true
            if (allNoLineStart && ch !in NO_LINE_START) allNoLineStart = false
        }
        hangul[i] = hangul[i + 1] + if (cellHasHangul) 1 else 0
        if (finalWordStart == 0 && !cellHasHangul && !allNoLineStart) finalWordStart = i + 1
    }
    val legalBreak = BooleanArray(n + 1)
    var lastNonBlankBadEnd = false
    for (at in 0..n) {
        if (at > 0 && !isBlank[at - 1]) {
            lastNonBlankBadEnd = fullText[cellOffsets[at] - 1] in NO_LINE_END
        }
        legalBreak[at] = !lastNonBlankBadEnd
    }
    var nextNonBlankBadStart = false
    for (at in n downTo 0) {
        if (at < n && !isBlank[at]) {
            nextNonBlankBadStart = fullText[cellOffsets[at]] in NO_LINE_START
        }
        if (nextNonBlankBadStart) legalBreak[at] = false
    }
    return PreparedParagraph(
        fullText = fullText,
        cellOffsets = cellOffsets,
        isBlank = isBlank,
        legalBreak = legalBreak,
        firstNonBlank = firstNonBlank,
        tailEnd = tailEnd,
        hangul = hangul,
        finalWordStart = finalWordStart,
    )
}

/**
 * Explicit newlines (including empty paragraphs) are retained. Soft-wrap boundary whitespace is
 * discarded, while every non-whitespace grapheme is retained. Prefer spaces, then legal character
 * boundaries; an unbreakable grapheme/punctuation group may exceed the width so the fitter rejects it.
 */
internal fun wrapTranslation(text: String, maxWidth: Float, measure: (String) -> Float): List<String> =
    wrapTranslationMeasured(text, maxWidth, measure).lines

internal fun wrapTranslationMeasured(
    text: String,
    maxWidth: Float,
    measure: (String) -> Float,
): WrappedTranslation {
    require(maxWidth.isFinite() && maxWidth > 0f)
    return wrapPreparedMeasured(
        prepared = prepareTranslationText(text),
        maxWidth = maxWidth,
        measureRange = { s, a, b -> measure(s.substring(a, b)) },
    )!!
}

internal fun wrapPreparedMeasured(
    prepared: PreparedText,
    maxWidth: Float,
    measureRange: (String, Int, Int) -> Float,
    maxLinesLimit: Int = Int.MAX_VALUE,
    balanceKorean: Boolean = true,
): WrappedTranslation? {
    require(maxWidth.isFinite() && maxWidth > 0f)
    val paragraphCount = prepared.paragraphs.size
    if (maxLinesLimit < paragraphCount) return null
    val lines = ArrayList<String>(paragraphCount)
    var midWordSplits = 0
    for (pIdx in 0 until paragraphCount) {
        val reservedAfter = paragraphCount - 1 - pIdx
        val remainingLimit = maxLinesLimit - lines.size - reservedAfter
        if (remainingLimit <= 0) return null
        val splits = wrapParagraphPrepared(
            paragraph = prepared.paragraphs[pIdx],
            maxWidth = maxWidth,
            measureRange = measureRange,
            lines = lines,
            maxLinesLimit = remainingLimit,
            balanceKorean = balanceKorean,
        )
        if (splits < 0) return null
        midWordSplits += splits
    }
    return WrappedTranslation(lines, midWordSplits)
}

internal fun wrapParagraph(
    cells: List<String>,
    maxWidth: Float,
    measure: (String) -> Float,
    lines: MutableList<String>,
) {
    wrapParagraphMeasured(cells, maxWidth, measure, lines)
}

internal fun wrapParagraphMeasured(
    cells: List<String>,
    maxWidth: Float,
    measure: (String) -> Float,
    lines: MutableList<String>,
): Int = wrapParagraphPrepared(
    paragraph = prepareParagraph(cells),
    maxWidth = maxWidth,
    measureRange = { s, a, b -> measure(s.substring(a, b)) },
    lines = lines,
    maxLinesLimit = Int.MAX_VALUE,
    balanceKorean = true,
)

private fun wrapParagraphPrepared(
    paragraph: PreparedParagraph,
    maxWidth: Float,
    measureRange: (String, Int, Int) -> Float,
    lines: MutableList<String>,
    maxLinesLimit: Int,
    balanceKorean: Boolean,
): Int {
    val tailEnd = paragraph.tailEnd
    if (tailEnd == 0) {
        if (maxLinesLimit < 1) return -1
        lines.add("")
        return 0
    }
    val fullText = paragraph.fullText
    val cellOffsets = paragraph.cellOffsets
    val isBlank = paragraph.isBlank
    val legalBreak = paragraph.legalBreak
    val hangul = paragraph.hangul
    val firstNonBlank = paragraph.firstNonBlank
    val fullW = measureRange(fullText, cellOffsets[firstNonBlank], paragraph.trimmedCharEnd(firstNonBlank, tailEnd))
    if (fullW <= maxWidth) {
        if (maxLinesLimit < 1) return -1
        lines.add(paragraph.lineString(firstNonBlank, tailEnd))
        return 0
    }
    fun fitsRange(from: Int, to: Int): Boolean =
        measureRange(fullText, cellOffsets[from], paragraph.trimmedCharEnd(from, to)) <= maxWidth

    val greedyLines = ArrayList<String>()
    var midWordSplits = 0
    var start = firstNonBlank
    while (start < tailEnd) {
        while (start < tailEnd && isBlank[start]) start++
        if (start == tailEnd) break
        var end = start
        if (end < tailEnd && fitsRange(start, end + 1)) {
            end++
            var step = 1
            while (end < tailEnd) {
                val probe = minOf(tailEnd, end + step)
                if (fitsRange(start, probe)) {
                    end = probe
                    if (end == tailEnd) break
                    val rem = tailEnd - end
                    step = if (step > rem ushr 1) rem else step shl 1
                } else {
                    var lo = end
                    var hi = probe
                    while (lo + 1 < hi) {
                        val mid = (lo + hi) ushr 1
                        if (fitsRange(start, mid)) lo = mid else hi = mid
                    }
                    end = lo
                    break
                }
            }
        }
        if (end == tailEnd) {
            if (greedyLines.size >= maxLinesLimit) return -1
            greedyLines.add(paragraph.lineString(start, tailEnd))
            break
        }
        var wordBoundary = -1
        for (pos in end downTo start + 1) {
            if (isBlank[pos] && legalBreak[pos]) {
                wordBoundary = pos
                break
            }
        }
        val boundary = if (wordBoundary >= 0) {
            wordBoundary
        } else {
            var legalPos = -1
            for (pos in end downTo start + 1) {
                if (legalBreak[pos]) {
                    legalPos = pos
                    break
                }
            }
            legalPos
        }
        if (boundary >= 0) {
            end = boundary
        } else {
            end = maxOf(start + 1, end)
            while (end < tailEnd && !legalBreak[end]) end++
        }
        if (wordBoundary < 0) {
            midWordSplits++
            // Only rebalance a forced split of the final Korean word. Never move a complete
            // word across a preferred space boundary or change an explicit paragraph break.
            if (start >= paragraph.finalWordStart && hangul[end] == 1) {
                var bestSplit = -1
                var bestDiff = Float.POSITIVE_INFINITY
                for (split in start + 1 until end) {
                    if (!legalBreak[split]) continue
                    if (hangul[start] - hangul[split] < 2 || hangul[split] < 2) continue
                    val w1 = measureRange(fullText, cellOffsets[start], paragraph.trimmedCharEnd(start, split))
                    if (!(w1 <= maxWidth)) continue
                    val w2 = measureRange(fullText, cellOffsets[split], paragraph.trimmedCharEnd(split, tailEnd))
                    if (!(w2 <= maxWidth)) continue
                    val diff = kotlin.math.abs(w1 - w2)
                    if (diff < bestDiff) {
                        bestDiff = diff
                        bestSplit = split
                    }
                }
                if (bestSplit >= 0) end = bestSplit
            }
        }
        if (greedyLines.size >= maxLinesLimit) return -1
        greedyLines.add(paragraph.lineString(start, end))
        start = end
    }
    if (greedyLines.size > maxLinesLimit) return -1
    val balanced = if (balanceKorean && hangul[0] > 0 && midWordSplits == 0 && greedyLines.size in 2..MAX_BALANCE_LINES) {
        balanceKoreanWordLines(
            paragraph = paragraph,
            maxWidth = maxWidth,
            maxLines = greedyLines.size,
            totalW = fullW,
            measureRange = measureRange,
        )
    } else {
        null
    }
    if (balanced != null) {
        lines.addAll(balanced)
        return 0
    }
    lines.addAll(greedyLines)
    return midWordSplits
}

private fun balanceKoreanWordLines(
    paragraph: PreparedParagraph,
    maxWidth: Float,
    maxLines: Int,
    totalW: Float,
    measureRange: (String, Int, Int) -> Float,
): List<String>? {
    val firstNonBlank = paragraph.firstNonBlank
    val tailEnd = paragraph.tailEnd
    if (firstNonBlank >= tailEnd) return null
    val fullText = paragraph.fullText
    val cellOffsets = paragraph.cellOffsets
    val isBlank = paragraph.isBlank
    val legalBreak = paragraph.legalBreak
    val hangul = paragraph.hangul

    val spanStarts = IntArray(MAX_BALANCE_SPANS)
    val spanEnds = IntArray(MAX_BALANCE_SPANS)
    var spanCount = 0
    var currentStart = firstNonBlank
    var pos = firstNonBlank
    while (pos < tailEnd) {
        if (isBlank[pos]) {
            val blankStart = pos
            while (pos < tailEnd && isBlank[pos]) pos++
            if (legalBreak[blankStart]) {
                if (spanCount >= MAX_BALANCE_SPANS) return null
                spanStarts[spanCount] = currentStart
                spanEnds[spanCount] = blankStart
                spanCount++
                currentStart = pos
            }
        } else {
            pos++
        }
    }
    if (spanCount >= MAX_BALANCE_SPANS) return null
    spanStarts[spanCount] = currentStart
    spanEnds[spanCount] = tailEnd
    spanCount++

    if (spanCount <= maxLines) return null

    val widths = FloatArray(spanCount * spanCount) { -1f }
    val maxEnd = IntArray(spanCount) { -1 }
    var sumSingleW = 0f
    for (i in 0 until spanCount) {
        for (j in i until spanCount) {
            val w = measureRange(
                fullText,
                cellOffsets[spanStarts[i]],
                paragraph.trimmedCharEnd(spanStarts[i], spanEnds[j]),
            )
            if (!w.isFinite() || w < 0f || w > maxWidth) break
            widths[i * spanCount + j] = w
            maxEnd[i] = j
        }
        val singleW = widths[i * spanCount + i]
        if (singleW < 0f) return null
        sumSingleW += singleW
    }

    val avgGapW = if (totalW.isFinite()) ((totalW - sumSingleW) / (spanCount - 1)).coerceAtLeast(0f) else 0f
    val expectedSumW = if (totalW.isFinite()) (totalW - (maxLines - 1) * avgGapW).coerceAtLeast(0f) else sumSingleW
    val targetW = (expectedSumW / maxLines).coerceIn(0f, maxWidth)

    fun lineCost(i: Int, j: Int, isLast: Boolean): Float {
        val w = widths[i * spanCount + j]
        val diff = (w - targetW) / maxWidth
        var cost = diff * diff
        if (isLast) {
            val lineHangul = hangul[spanStarts[i]] - hangul[spanEnds[j]]
            val singleShortWidow = i == j && (lineHangul == 1 || (targetW > 0f && w < targetW * 0.45f))
            val severelyShortLast = targetW > 0f && w < targetW * 0.35f
            if (singleShortWidow || severelyShortLast) {
                cost += WIDOW_PENALTY
            }
        } else {
            // Deterministic tie-breaker on symmetric widths: prefer slightly fuller upper lines.
            cost += TOP_HEAVY_TIE_BREAK * ((maxWidth - w) / maxWidth)
        }
        return cost
    }

    val dp = Array(maxLines) { FloatArray(spanCount) { Float.POSITIVE_INFINITY } }
    val nextBreak = Array(maxLines) { IntArray(spanCount) { -1 } }

    for (i in 0 until spanCount) {
        if (widths[i * spanCount + (spanCount - 1)] >= 0f) {
            dp[0][i] = lineCost(i, spanCount - 1, isLast = true)
            nextBreak[0][i] = spanCount
        }
    }

    for (l in 1 until maxLines) {
        val maxStart = spanCount - l - 1
        for (i in 0..maxStart) {
            val limitJ = minOf(maxEnd[i], spanCount - l - 1)
            var bestCost = Float.POSITIVE_INFINITY
            var bestNext = -1
            for (j in i..limitJ) {
                val rem = dp[l - 1][j + 1]
                if (!rem.isFinite()) continue
                val total = lineCost(i, j, isLast = false) + rem
                if (total < bestCost) {
                    bestCost = total
                    bestNext = j + 1
                }
            }
            dp[l][i] = bestCost
            nextBreak[l][i] = bestNext
        }
    }

    val bestL = (0 until maxLines).firstOrNull { dp[it][0].isFinite() } ?: return null
    val out = ArrayList<String>(bestL + 1)
    var idx = 0
    for (remLines in bestL downTo 0) {
        val next = nextBreak[remLines][idx]
        if (next !in (idx + 1)..spanCount) return null
        out.add(paragraph.lineString(spanStarts[idx], spanEnds[next - 1]))
        idx = next
    }
    return if (idx == spanCount) out else null
}

private const val NO_LINE_START = ",.!?:;%)]}、。，．：；！？”’）〕】｝」』》〉…‥ー~〜～―—ゝゞヽヾ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ‼⁉⁇⁈·・％"
private const val NO_LINE_END = "([{‘“（〔【｛「『《〈"
private const val MAX_BALANCE_SPANS = 64
private const val MAX_BALANCE_LINES = 16
private const val WIDOW_PENALTY = 0.15f
private const val TOP_HEAVY_TIE_BREAK = 1e-4f
