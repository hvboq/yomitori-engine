package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.max

/**
 * Conservative pixel-geometry verifier for a vertical trailing wave-dash (〜, U+301C)
 * misrecognized by 48px CTC as '_' (U+005F), '＿' (U+FF3F), or 'く' (U+304F) on a -90deg rotated strip.
 * Never performs blind string substitution; caller must also re-infer the body strip
 * and require exact body prefix agreement before committing U+301C.
 */
internal object OcrVerticalPunctuation {
    private const val AA_BRIDGE_THRESHOLD = 225
    private val ALLOWED_TRAILING_SUFFIX = setOf('！', '？', '!', '?', '‼', '⁇', '⁈', '⁉', '」', '』')

    data class ParsedCandidate(
        val prefix: String,
        val suffix: String,
        val isKanaMisread: Boolean = false,
    )

    data class WaveDash(
        val bodyEnd: Int,
        val left: Int,
        val top: Int,
        val right: Int,
        val bottom: Int,
        val componentPixels: IntArray,
    )

    private class ExtractedComponent(
        val seed: Int,
        val roiLeft: Int,
        val roiRight: Int,
        val pixels: IntArray,
        val left: Int,
        val right: Int,
        val top: Int,
        val bottom: Int,
        val inComp: BooleanArray,
    ) {
        val cw: Int get() = right - left + 1
        val ch: Int get() = bottom - top + 1

        fun contains(x: Int, y: Int): Boolean =
            x in left..right && y in top..bottom && inComp[(y - top) * cw + (x - left)]
    }

    private fun isTargetChar(ch: Char): Boolean = ch == '_' || ch == '\uFF3F' || ch == '\u304F'

    fun parseCandidate(text: String): ParsedCandidate? {
        if (text.length < 2) return null
        val last = text.last()
        val prefix: String
        val suffix: String
        val targetChar: Char
        if (isTargetChar(last)) {
            val clusters = textClusters(text)
            if (clusters.isEmpty() || clusters.last() != last.toString()) return null
            prefix = text.dropLast(1)
            suffix = ""
            targetChar = last
        } else if (text.length >= 3 && last in ALLOWED_TRAILING_SUFFIX) {
            val candidateTarget = text[text.length - 2]
            if (!isTargetChar(candidateTarget)) return null
            val clusters = textClusters(text)
            if (clusters.size < 3 ||
                clusters[clusters.size - 2] != candidateTarget.toString() ||
                clusters.last() != last.toString()
            ) {
                return null
            }
            prefix = text.dropLast(2)
            suffix = last.toString()
            targetChar = candidateTarget
        } else {
            return null
        }
        if (!isValidPrefix(prefix)) return null
        return ParsedCandidate(prefix, suffix, isKanaMisread = targetChar == '\u304F')
    }

    fun isCandidateText(text: String): Boolean = parseCandidate(text) != null

    fun findTrailingWaveDash(pixels: IntArray, width: Int, height: Int): WaveDash? =
        findWaveDash(pixels, width, height, "")

    fun findWaveDash(
        pixels: IntArray,
        width: Int,
        height: Int,
        suffix: String = "",
        requireSymmetricWave: Boolean = false,
    ): WaveDash? {
        if (height !in 16..128 || width < height || width.toLong() * height != pixels.size.toLong() ||
            pixels.size > 1_048_576
        ) return null
        val suffixRange = suffixComponentRange(suffix) ?: return null
        fun dark(index: Int, threshold: Int = 128): Boolean {
            val p = pixels[index]
            return (p ushr 24) == 255 && ((p ushr 16) and 255) < threshold &&
                ((p ushr 8) and 255) < threshold && (p and 255) < threshold
        }
        fun extractRawComponent(seed: Int, threshold: Int, roiLeft: Int, roiRight: Int): IntArray? {
            val roiWidth = roiRight - roiLeft
            val visited = BooleanArray(roiWidth * height)
            val queue = IntArray(height * height)
            var head = 0
            var count = 1
            queue[0] = seed
            visited[seed / width * roiWidth + seed % width - roiLeft] = true
            while (head < count) {
                val cell = queue[head++]
                val x = cell % width
                val y = cell / width
                for (dy in -1..1) for (dx in -1..1) {
                    val nx = x + dx
                    val ny = y + dy
                    if (ny !in 0 until height || nx !in 0 until width) continue
                    if (nx !in roiLeft until roiRight) {
                        if (dark(ny * width + nx, threshold)) return null
                        continue
                    }
                    val local = ny * roiWidth + nx - roiLeft
                    if (visited[local]) continue
                    visited[local] = true
                    val next = ny * width + nx
                    if (!dark(next, threshold)) continue
                    if (count == queue.size) return null
                    queue[count++] = next
                }
            }
            return queue.copyOf(count)
        }

        val maxComponents = suffixRange.last + 1
        val components = ArrayList<ExtractedComponent>(maxComponents)
        val ignoredBorderNoise = ArrayList<ExtractedComponent>(4)
        fun isClaimed(x: Int, y: Int): Boolean {
            for (i in components.indices) {
                if (components[i].contains(x, y)) return true
            }
            for (i in ignoredBorderNoise.indices) {
                if (ignoredBorderNoise[i].contains(x, y)) return true
            }
            return false
        }
        collect@ for (x in width - 1 downTo 0) {
            for (y in 0 until height) {
                val idx = y * width + x
                if (!dark(idx) || isClaimed(x, y)) continue
                val roiLeft = max(0, x - height * 2)
                val roiRight = minOf(width, x + 3)
                val raw = extractRawComponent(idx, 128, roiLeft, roiRight) ?: break@collect
                var left = width
                var right = -1
                var top = height
                var bottom = -1
                for (cell in raw) {
                    val cx = cell % width
                    val cy = cell / width
                    if (cx < left) left = cx
                    if (cx > right) right = cx
                    if (cy < top) top = cy
                    if (cy > bottom) bottom = cy
                }
                val cw = right - left + 1
                val ch = bottom - top + 1
                val inComp = BooleanArray(cw * ch)
                for (cell in raw) inComp[(cell / width - top) * cw + (cell % width - left)] = true
                val comp = ExtractedComponent(idx, roiLeft, roiRight, raw, left, right, top, bottom, inComp)
                val centerY = (top + bottom) * 0.5f
                if (ignoredBorderNoise.size < 4 &&
                    (top == 0 || bottom == height - 1) &&
                    cw <= height &&
                    centerY !in (height * 0.22f)..(height * 0.78f)
                ) {
                    ignoredBorderNoise += comp
                    continue
                }
                components += comp
                if (components.size == maxComponents) break@collect
            }
        }
        if (components.size <= suffixRange.first) return null

        fun evaluateCandidate(suffixCount: Int): WaveDash? {
            val core = components[suffixCount]
            val left = core.left
            val right = core.right
            val top = core.top
            val bottom = core.bottom
            val cw = core.cw
            val ch = core.ch
            if (suffixCount > 0) {
                val rightmostX = components[0].right
                var suffixMinLeft = width
                var suffixMaxRight = -1
                for (i in 0 until suffixCount) {
                    val sc = components[i]
                    if (sc.left <= sc.roiLeft || sc.right >= width - 1) return null
                    if (sc.left < suffixMinLeft) suffixMinLeft = sc.left
                    if (sc.right > suffixMaxRight) suffixMaxRight = sc.right
                    for (y in 0 until height) {
                        val row = y * width
                        for (x in sc.left..sc.right) {
                            val p = pixels[row + x]
                            val r = (p ushr 16) and 255
                            val g = (p ushr 8) and 255
                            val b = p and 255
                            if ((p ushr 24) != 255 || maxOf(r, g, b) - minOf(r, g, b) > 24) return null
                        }
                    }
                }
                if (suffixMaxRight >= width - 1) return null
                if (rightmostX - suffixMinLeft + 1 > (height * 1.15f).toInt()) return null
                if (suffixMinLeft <= left + cw / 4) return null
            }

            if (left <= core.roiLeft || right >= width - 1 || top < 1 || bottom > height - 2) return null
            val minW = max(10, (height * 0.25f).toInt())
            val maxW = (height * 1.45f).toInt()
            val minH = max(4, (height * 0.12f).toInt())
            val maxH = (height * 0.65f).toInt()
            if (cw !in minW..maxW || ch !in minH..maxH || cw.toFloat() / ch < 1.25f) return null
            val centerY = (top + bottom) / 2f
            if (centerY !in (height * 0.22f)..(height * 0.78f)) return null
            for (y in 0 until height) {
                val row = y * width
                for (x in left..right) {
                    val idx = row + x
                    val p = pixels[idx]
                    val r = (p ushr 16) and 255
                    val g = (p ushr 8) and 255
                    val b = p and 255
                    if ((p ushr 24) != 255 || maxOf(r, g, b) - minOf(r, g, b) > 24) return null
                    if (y in top..bottom && dark(idx) && !core.inComp[(y - top) * cw + (x - left)]) return null
                }
            }
            val fillRatio = core.pixels.size.toFloat() / (cw * ch)
            if (fillRatio !in 0.14f..0.68f) return null
            val colCount = IntArray(cw)
            val colMinY = IntArray(cw) { height }
            val colMaxY = IntArray(cw) { -1 }
            for (idx in core.pixels) {
                val col = (idx % width) - left
                val y = idx / width
                colCount[col]++
                if (y < colMinY[col]) colMinY[col] = y
                if (y > colMaxY[col]) colMaxY[col] = y
            }
            val colSpan = IntArray(cw)
            val colMidY = FloatArray(cw)
            var solidCols = 0
            for (i in 0 until cw) {
                if (colCount[i] == 0) return null
                val span = colMaxY[i] - colMinY[i] + 1
                colSpan[i] = span
                colMidY[i] = (colMinY[i] + colMaxY[i]) / 2f
                if (colCount[i] >= span * 0.70f) solidCols++
            }
            val sortedSpans = colSpan.sortedArray()
            val medianSpan = sortedSpans[cw / 2]
            if (medianSpan > max(6, (height * 0.22f).toInt()) || medianSpan > ch * 0.62f) return null
            if (solidCols < cw * 0.85f) return null
            val smoothY = FloatArray(cw) { i ->
                if (i == 0 || i == cw - 1) colMidY[i] else (colMidY[i - 1] + colMidY[i] + colMidY[i + 1]) / 3f
            }
            val waveAmplitude = smoothY.max() - smoothY.min()
            if (waveAmplitude < max(2.5f, height * 0.07f)) return null
            if (!hasWaveOscillation(smoothY, cw, height, requireSymmetricWave)) return null

            fun isSuffix(x: Int, y: Int): Boolean {
                for (i in 0 until suffixCount) {
                    if (components[i].contains(x, y)) return true
                }
                return false
            }

            val trailingNoise = ignoredBorderNoise.filter { noise ->
                noise.right >= left && (noise.top > bottom || noise.bottom < top)
            }
            fun isTrailingNoise(x: Int, y: Int): Boolean {
                for (i in trailingNoise.indices) {
                    if (trailingNoise[i].contains(x, y)) return true
                }
                return false
            }

            var bodyTop = height
            var bodyBottom = -1
            var bodyRight = -1
            for (y in 0 until height) {
                val row = y * width
                for (x in 0 until width) {
                    val idx = row + x
                    if (dark(idx) && !core.contains(x, y) && !isSuffix(x, y) && !isTrailingNoise(x, y)) {
                        bodyTop = minOf(bodyTop, y)
                        bodyBottom = maxOf(bodyBottom, y)
                        bodyRight = maxOf(bodyRight, x)
                    }
                }
            }
            if (bodyBottom < bodyTop || bodyBottom - bodyTop + 1 < height * 0.45f) return null
            if (bodyRight < height / 4 || bodyRight > left + cw / 4 || left - bodyRight > height * 0.85f) return null
            val antialiased = extractRawComponent(core.seed, AA_BRIDGE_THRESHOLD, core.roiLeft, core.roiRight)
                ?: return null
            if (antialiased.any {
                    val x = it % width
                    val y = it / width
                    x !in left - 2..right + 2 || y !in top - 2..bottom + 2 || (dark(it) && !core.contains(x, y))
                }
            ) return null
            val gap = left - bodyRight - 1
            val bodyEnd = if (gap >= max(2, height / 24)) (bodyRight + left + 1) / 2 else width
            val trailingNoiseParts = ArrayList<IntArray>(trailingNoise.size)
            for (noise in trailingNoise) {
                val aa = extractRawComponent(noise.seed, AA_BRIDGE_THRESHOLD, noise.roiLeft, noise.roiRight)
                val safeAa = if (aa != null && aa.all { cell ->
                        val nx = cell % width
                        val ny = cell / width
                        nx in noise.left - 2..noise.right + 2 && ny in noise.top - 2..noise.bottom + 2 &&
                            (!dark(cell) || noise.contains(nx, ny))
                    }
                ) {
                    aa
                } else {
                    noise.pixels
                }
                trailingNoiseParts += safeAa
            }

            fun mergeParts(extraParts: List<IntArray>): IntArray {
                if (extraParts.isEmpty()) return antialiased
                var totalPixels = antialiased.size
                for (part in extraParts) totalPixels += part.size
                val combined = IntArray(totalPixels)
                antialiased.copyInto(combined, 0)
                var offset = antialiased.size
                for (part in extraParts) {
                    part.copyInto(combined, offset)
                    offset += part.size
                }
                return combined
            }

            if (suffixCount == 0) {
                return WaveDash(bodyEnd, left, top, right, bottom, mergeParts(trailingNoiseParts))
            }
            val extraParts = ArrayList<IntArray>(suffixCount + trailingNoiseParts.size)
            for (i in 0 until suffixCount) {
                val sc = components[i]
                val scAa = extractRawComponent(sc.seed, AA_BRIDGE_THRESHOLD, sc.roiLeft, sc.roiRight) ?: return null
                for (cell in scAa) {
                    val x = cell % width
                    val y = cell / width
                    if (dark(cell) && !isSuffix(x, y)) return null
                    var nearAnySuffix = false
                    for (j in 0 until suffixCount) {
                        val other = components[j]
                        if (x in other.left - 2..other.right + 2 && y in other.top - 2..other.bottom + 2) {
                            nearAnySuffix = true
                            break
                        }
                    }
                    if (!nearAnySuffix) return null
                }
                extraParts += scAa
            }
            extraParts.addAll(trailingNoiseParts)
            return WaveDash(bodyEnd, left, top, right, bottom, mergeParts(extraParts))
        }

        val maxK = minOf(suffixRange.last, components.size - 1)
        for (k in suffixRange.first..maxK) {
            val matched = evaluateCandidate(k)
            if (matched != null) return matched
        }
        return null
    }

    /** Erase only the verified wave-dash (and any verified trailing suffix) to opaque white (-1). */
    fun withoutComponent(pixels: IntArray, waveDash: WaveDash): IntArray = pixels.copyOf().also { body ->
        for (index in waveDash.componentPixels) body[index] = -1
    }

    /** Require exact UTF-16 body prefix equality before emitting U+301C (+ optional trailing suffix). */
    fun reconcile(original: String, body: String): String? {
        val parsed = parseCandidate(original) ?: return null
        if (body != parsed.prefix) return null
        return "${parsed.prefix}\u301C${parsed.suffix}"
    }

    private fun hasWaveOscillation(
        smoothY: FloatArray,
        cw: Int,
        height: Int,
        requireSymmetricWave: Boolean,
    ): Boolean {
        if (cw < 2) return false
        var maxPosDev = 0f
        var posIdx = 0
        var maxNegDev = 0f
        var negIdx = 0
        val startY = smoothY[0]
        val deltaY = smoothY[cw - 1] - startY
        val denom = (cw - 1).toFloat()
        for (i in 0 until cw) {
            val chordY = startY + deltaY * (i / denom)
            val dev = smoothY[i] - chordY
            if (dev > maxPosDev) {
                maxPosDev = dev
                posIdx = i
            }
            if (-dev > maxNegDev) {
                maxNegDev = -dev
                negIdx = i
            }
        }
        val minChordSep = max(3, cw / 5)
        if (!requireSymmetricWave) {
            val minDev = max(1.2f, height * 0.03f)
            if (maxPosDev >= minDev && maxNegDev >= minDev && abs(posIdx - negIdx) >= minChordSep) {
                return true
            }
        } else {
            val minDev = max(2.2f, height * 0.05f)
            val smallerDev = minOf(maxPosDev, maxNegDev)
            val largerDev = maxOf(maxPosDev, maxNegDev)
            if (maxPosDev >= minDev &&
                maxNegDev >= minDev &&
                smallerDev >= 0.45f * largerDev &&
                abs(posIdx - negIdx) >= minChordSep
            ) {
                return true
            }
        }
        val minSwing = if (requireSymmetricWave) max(2.5f, height * 0.055f) else max(2.2f, height * 0.05f)
        val minStep = max(2, cw / 7)
        return hasFourSegmentAlternatingWave(smoothY, cw, minSwing, minStep)
    }

    private fun hasFourSegmentAlternatingWave(
        smoothY: FloatArray,
        cw: Int,
        minSwing: Float,
        minStep: Int,
    ): Boolean {
        if (cw < 2 * minStep + 3) return false
        val bestLeftW = FloatArray(cw) { Float.NEGATIVE_INFINITY }
        val bestLeftM = FloatArray(cw) { Float.POSITIVE_INFINITY }
        var prefixMin = smoothY[0]
        var prefixMax = smoothY[0]
        for (i in 1 until cw - 1) {
            val y = smoothY[i]
            bestLeftW[i] = if (y - prefixMin >= minSwing) max(bestLeftW[i - 1], y) else bestLeftW[i - 1]
            bestLeftM[i] = if (prefixMax - y >= minSwing) minOf(bestLeftM[i - 1], y) else bestLeftM[i - 1]
            if (y < prefixMin) prefixMin = y
            if (y > prefixMax) prefixMax = y
        }
        val bestRightW = FloatArray(cw) { Float.NEGATIVE_INFINITY }
        val bestRightM = FloatArray(cw) { Float.POSITIVE_INFINITY }
        var suffixMin = smoothY[cw - 1]
        var suffixMax = smoothY[cw - 1]
        for (i in cw - 2 downTo 1) {
            val y = smoothY[i]
            bestRightW[i] = if (y - suffixMin >= minSwing) max(bestRightW[i + 1], y) else bestRightW[i + 1]
            bestRightM[i] = if (suffixMax - y >= minSwing) minOf(bestRightM[i + 1], y) else bestRightM[i + 1]
            if (y < suffixMin) suffixMin = y
            if (y > suffixMax) suffixMax = y
        }
        for (e2 in (1 + minStep)..(cw - 2 - minStep)) {
            val y = smoothY[e2]
            val wMatch = bestLeftW[e2 - minStep] - y >= minSwing && bestRightW[e2 + minStep] - y >= minSwing
            val mMatch = y - bestLeftM[e2 - minStep] >= minSwing && y - bestRightM[e2 + minStep] >= minSwing
            if (wMatch || mMatch) return true
        }
        return false
    }

    private fun suffixComponentRange(suffix: String): IntRange? {
        if (suffix.isEmpty()) return 0..0
        if (suffix.length != 1) return null
        return when (suffix[0]) {
            '」', '』' -> 1..1
            '！', '？', '!', '?' -> 1..2
            '‼', '⁇', '⁈', '⁉' -> 1..4
            else -> null
        }
    }

    private fun isValidPrefix(prefix: String): Boolean {
        if (prefix.isBlank()) return false
        val prev = prefix.last()
        if (prev == '_' || prev == '\uFF3F' ||
            prev in '0'..'9' || prev in 'A'..'Z' || prev in 'a'..'z' ||
            prev in '\uFF10'..'\uFF19' || prev in '\uFF21'..'\uFF3A' || prev in '\uFF41'..'\uFF5A' ||
            prev == '-' || prev == '/' || prev == '.'
        ) return false
        var offset = 0
        while (offset < prefix.length) {
            val cp = prefix.codePointAt(offset)
            if (isJapaneseKanaOrKanji(cp)) return true
            offset += Character.charCount(cp)
        }
        return false
    }

    private fun isJapaneseKanaOrKanji(cp: Int): Boolean =
        cp in 0x3040..0x309F || // Hiragana
            cp in 0x30A0..0x30FF || // Katakana
            cp in 0x31F0..0x31FF || // Katakana Phonetic Extensions
            cp in 0xFF66..0xFF9F || // Halfwidth Katakana
            cp in 0x4E00..0x9FFF || // CJK Unified Ideographs
            cp in 0x3400..0x4DBF || // CJK Extension A
            cp in 0xF900..0xFAFF || // CJK Compatibility Ideographs
            cp in 0x20000..0x2A6DF || // CJK Extension B
            cp in 0x2A700..0x323AF || // CJK Extensions C-I
            cp in 0x2F800..0x2FA1F || // CJK Compatibility Ideographs Supplement
            cp in 0x3005..0x3007 // 々, 〆, 〇
}
