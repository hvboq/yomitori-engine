package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

private const val POLARITY_DARK_MAX_P65 = 105
private const val POLARITY_BRIGHT_MIN_P65 = 195
private const val POLARITY_MIN_CONTRAST = 100
private const val POLARITY_SPLIT_THRESHOLD = 140
private const val MAX_POLARITY_LINE_PIXELS = 2_000_000L
private const val MAX_POLARITY_READ_PIXELS = 8_000_000L

private const val FURIGANA_MAX_LENGTH = 8
private const val FURIGANA_MAX_ANGLE_DIFF = 10f
private const val FURIGANA_MAX_CROSS_RATIO = 0.52f
private const val FURIGANA_CONTAINMENT_SLACK = 0.15f
private const val FURIGANA_MIN_CONTAINMENT = 0.80f
private const val FURIGANA_MIN_GAP_RATIO = -0.45f
private const val FURIGANA_MAX_GAP_RATIO = 0.25f
private const val FURIGANA_PAD_SAFETY_MARGIN = 2

/**
 * Splits multi-line regions whose constituent lines sit on sharply opposite background polarities
 * (e.g. a dark header capsule merged geometrically with an adjacent bright heading), so an
 * unreadable dark line cannot block a clean bright heading as OCR_PENDING.
 */
internal fun splitOppositePolarityRegions(
    regions: List<TextRegion>,
    width: Int,
    height: Int,
    readArgbRow: (x: Int, y: Int, pixels: IntArray) -> Unit,
    checkActive: () -> Unit = {},
    readArgbRect: ((x: Int, y: Int, w: Int, h: Int, dst: IntArray) -> Unit)? = null,
): List<TextRegion> {
    if (width <= 0 || height <= 0 || regions.isEmpty()) return regions
    var readPixels = 0L
    var changed = false
    val out = ArrayList<TextRegion>(regions.size)
    for (region in regions) {
        checkActive()
        if (region.preserveOriginal || region.lines.size < 2 || !hasValidQuads(region, width, height)) {
            out.add(region)
            continue
        }
        val p65s = IntArray(region.lines.size)
        var measurable = true
        for (i in region.lines.indices) {
            checkActive()
            val quad = region.lines[i].quad
            val left = floor(quad.minOf { it.x }).toInt().coerceIn(0, width)
            val top = floor(quad.minOf { it.y }).toInt().coerceIn(0, height)
            val right = ceil(quad.maxOf { it.x }).toInt().coerceIn(0, width)
            val bottom = ceil(quad.maxOf { it.y }).toInt().coerceIn(0, height)
            val rw = right - left
            val rh = bottom - top
            if (rw <= 0 || rh <= 0) {
                measurable = false
                break
            }
            val area = rw.toLong() * rh.toLong()
            if (area > MAX_POLARITY_LINE_PIXELS || readPixels > MAX_POLARITY_READ_PIXELS - area) {
                measurable = false
                break
            }
            readPixels += area
            val hist = IntArray(256)
            var count = 0L
            if (readArgbRect != null) {
                val chunkRows = minOf(64, rh)
                val chunk = IntArray(rw * chunkRows)
                var y = top
                while (y < bottom) {
                    checkActive()
                    val rows = minOf(chunkRows, bottom - y)
                    readArgbRect(left, y, rw, rows, chunk)
                    val pixelsInChunk = rw * rows
                    for (idx in 0 until pixelsInChunk) {
                        val argb = chunk[idx]
                        val r = (argb ushr 16) and 0xFF
                        val g = (argb ushr 8) and 0xFF
                        val b = argb and 0xFF
                        val lum = ((299 * r + 587 * g + 114 * b + 500) / 1000).coerceIn(0, 255)
                        hist[lum]++
                        count++
                    }
                    y += rows
                }
            } else {
                val row = IntArray(rw)
                for (y in top until bottom) {
                    if ((y - top) % 32 == 0) checkActive()
                    readArgbRow(left, y, row)
                    for (x in 0 until rw) {
                        val argb = row[x]
                        val r = (argb ushr 16) and 0xFF
                        val g = (argb ushr 8) and 0xFF
                        val b = argb and 0xFF
                        val lum = ((299 * r + 587 * g + 114 * b + 500) / 1000).coerceIn(0, 255)
                        hist[lum]++
                        count++
                    }
                }
            }
            val target = ((count * 65L + 99L) / 100L).coerceAtLeast(1L)
            var acc = 0L
            var p65 = 255
            for (v in 0 until 256) {
                acc += hist[v]
                if (acc >= target) {
                    p65 = v
                    break
                }
            }
            p65s[i] = p65
        }
        if (!measurable) {
            out.add(region)
            continue
        }
        var minP65 = Int.MAX_VALUE
        var maxP65 = Int.MIN_VALUE
        for (v in p65s) {
            if (v < minP65) minP65 = v
            if (v > maxP65) maxP65 = v
        }
        if (minP65 <= POLARITY_DARK_MAX_P65 &&
            maxP65 >= POLARITY_BRIGHT_MIN_P65 &&
            maxP65 - minP65 >= POLARITY_MIN_CONTRAST
        ) {
            var runStart = 0
            var runIsDark = p65s[0] <= POLARITY_SPLIT_THRESHOLD
            for (i in 1 until region.lines.size) {
                val isDark = p65s[i] <= POLARITY_SPLIT_THRESHOLD
                if (isDark != runIsDark) {
                    out.add(buildSplitSubRegion(region, region.lines.subList(runStart, i).toList()))
                    runStart = i
                    runIsDark = isDark
                }
            }
            out.add(buildSplitSubRegion(region, region.lines.subList(runStart, region.lines.size).toList()))
            changed = true
        } else {
            out.add(region)
        }
    }
    return if (changed) out else regions
}

/**
 * Suppresses small pure-kana furigana ruby regions that sit tightly on the standard ruby side of
 * a parent kanji region and fall completely within the parent's safe [inpaintBboxPad] erasure reach,
 * preventing independent translation and overlapping rendering.
 */
internal fun suppressAttachedFuriganaRegions(
    regions: List<TextRegion>,
    inpaintBboxPad: Int,
): List<TextRegion> {
    if (regions.size < 2) return regions
    val maxOutside = (inpaintBboxPad - FURIGANA_PAD_SAFETY_MARGIN).coerceAtLeast(0).toFloat()
    var suppressedAny = false
    val kept = ArrayList<TextRegion>(regions.size)
    for (ruby in regions) {
        if (isAttachedFurigana(ruby, regions, maxOutside)) {
            suppressedAny = true
        } else {
            kept.add(ruby)
        }
    }
    return if (suppressedAny) kept else regions
}

private fun hasValidQuads(region: TextRegion, width: Int, height: Int): Boolean =
    region.lines.all { line ->
        line.quad.size == 4 && line.quad.all { pt ->
            pt.x.isFinite() && pt.y.isFinite() &&
                pt.x >= 0f && pt.x <= width &&
                pt.y >= 0f && pt.y <= height
        }
    }

private fun buildSplitSubRegion(template: TextRegion, lines: List<TextLine>): TextRegion {
    val pts = lines.flatMap { it.quad }
    val cx = pts.map { it.x }.average().toFloat()
    val cy = pts.map { it.y }.average().toFloat()
    val (bw, bh) = Grouping.orientedBox(pts, cx, cy, template.angle)
    val direction = majoritySplitDirection(lines, template.direction)
    return TextRegion(lines, direction, template.angle, cx, cy, bw, bh)
}

private fun majoritySplitDirection(lines: List<TextLine>, fallback: String): String {
    var hCount = 0
    var vCount = 0
    for (line in lines) {
        when (line.direction) {
            "h" -> hCount++
            "v" -> vCount++
        }
    }
    return when {
        hCount > vCount -> "h"
        vCount > hCount -> "v"
        else -> fallback
    }
}

private fun isAttachedFurigana(
    ruby: TextRegion,
    regions: List<TextRegion>,
    maxOutside: Float,
): Boolean {
    if (ruby.preserveOriginal || ruby.lines.size != 1) return false
    if (ruby.direction != "h" && ruby.direction != "v") return false
    if (!ruby.angle.isFinite() || !hasFiniteBounds(ruby)) return false
    val rubyLine = ruby.lines.single()
    val rubyQuad = rubyLine.quad
    if (rubyQuad.size != 4 || rubyQuad.any { !it.x.isFinite() || !it.y.isFinite() }) return false
    val rubyLineText = rubyLine.text
    if (rubyLineText.isBlank()) return false
    val rubyText = ruby.sourceText.trim()
    if (!isPureKanaRuby(rubyText)) return false
    // Do not suppress ruby that overlaps any protected region, because clearProtectedMask prevents erasing it.
    if (regions.any { other -> other !== ruby && other.preserveOriginal && overlapsProtectedRegion(ruby, rubyQuad, other) }) {
        return false
    }

    return regions.any { parent ->
        parent !== ruby && matchesFuriganaParent(ruby, rubyQuad, parent, maxOutside)
    }
}

@OptIn(InternalEngineApi::class)
private fun overlapsProtectedRegion(
    ruby: TextRegion,
    rubyQuad: List<Pt>,
    protectedRegion: TextRegion,
): Boolean {
    if (!hasFiniteBounds(protectedRegion)) return true
    val rx0 = floor(ruby.x0).toInt()
    val ry0 = floor(ruby.y0).toInt()
    val rx1 = ceil(ruby.x1).toInt()
    val ry1 = ceil(ruby.y1).toInt()
    val px0 = floor(protectedRegion.x0).toInt()
    val py0 = floor(protectedRegion.y0).toInt()
    val px1 = ceil(protectedRegion.x1).toInt()
    val py1 = ceil(protectedRegion.y1).toInt()
    if (rx1 <= px0 || px1 <= rx0 || ry1 <= py0 || py1 <= ry0) return false
    val box = obliqueRegionBox(protectedRegion) ?: return true
    return Geometry.polyDistance(rubyQuad, box.expand(1.5f).corners()) == 0f
}

private fun matchesFuriganaParent(
    ruby: TextRegion,
    rubyQuad: List<Pt>,
    parent: TextRegion,
    maxOutside: Float,
): Boolean {
    if (parent.preserveOriginal || parent.lines.isEmpty()) return false
    if (parent.direction != ruby.direction) return false
    if (!parent.angle.isFinite() || abs(ruby.angle - parent.angle) > FURIGANA_MAX_ANGLE_DIFF) return false
    if (!hasFiniteBounds(parent)) return false
    if (!parent.lines.all { it.text.isNotBlank() }) return false
    // Every pixel of the suppressed ruby must fall inside the parent's safe erasure reach.
    if (parent.x0 - ruby.x0 > maxOutside ||
        ruby.x1 - parent.x1 > maxOutside ||
        parent.y0 - ruby.y0 > maxOutside ||
        ruby.y1 - parent.y1 > maxOutside
    ) {
        return false
    }
    val parentOblique = obliqueRegionBox(parent)
    if (parentOblique != null) {
        val halfU = parentOblique.w * 0.5f + maxOutside
        val halfV = parentOblique.h * 0.5f + maxOutside
        for (pt in rubyQuad) {
            val dx = pt.x - parentOblique.cx
            val dy = pt.y - parentOblique.cy
            val u = dx * parentOblique.ux + dy * parentOblique.uy
            val v = -dx * parentOblique.uy + dy * parentOblique.ux
            if (abs(u) > halfU || abs(v) > halfV) return false
        }
    }

    val tilted = abs(parent.angle) >= 1f
    val cosA: Float
    val sinA: Float
    if (tilted) {
        val rad = Math.toRadians(parent.angle.toDouble())
        cosA = cos(rad).toFloat()
        sinA = sin(rad).toFloat()
    } else {
        cosA = 1f
        sinA = 0f
    }
    var rx0 = Float.POSITIVE_INFINITY
    var ry0 = Float.POSITIVE_INFINITY
    var rx1 = Float.NEGATIVE_INFINITY
    var ry1 = Float.NEGATIVE_INFINITY
    for (pt in rubyQuad) {
        val px = cosA * pt.x + sinA * pt.y
        val py = -sinA * pt.x + cosA * pt.y
        if (px < rx0) rx0 = px
        if (py < ry0) ry0 = py
        if (px > rx1) rx1 = px
        if (py > ry1) ry1 = py
    }

    val isHorizontal = ruby.direction == "h"
    val rubyCross = if (isHorizontal) ry1 - ry0 else rx1 - rx0
    val r0 = if (isHorizontal) rx0 else ry0
    val r1 = if (isHorizontal) rx1 else ry1
    val rubySpan = r1 - r0
    if (rubyCross <= 0f || rubySpan <= 0f) return false

    return parent.lines.any { parentLine ->
        matchesFuriganaParentLine(rx0, ry0, rx1, ry1, rubyCross, r0, r1, rubySpan, isHorizontal, cosA, sinA, parentLine)
    }
}

private fun matchesFuriganaParentLine(
    rx0: Float,
    ry0: Float,
    rx1: Float,
    ry1: Float,
    rubyCross: Float,
    r0: Float,
    r1: Float,
    rubySpan: Float,
    isHorizontal: Boolean,
    cosA: Float,
    sinA: Float,
    parentLine: TextLine,
): Boolean {
    if (parentLine.quad.size != 4 || !containsCjkKanji(parentLine.text)) return false
    var lx0 = Float.POSITIVE_INFINITY
    var ly0 = Float.POSITIVE_INFINITY
    var lx1 = Float.NEGATIVE_INFINITY
    var ly1 = Float.NEGATIVE_INFINITY
    for (pt in parentLine.quad) {
        if (!pt.x.isFinite() || !pt.y.isFinite()) return false
        val px = cosA * pt.x + sinA * pt.y
        val py = -sinA * pt.x + cosA * pt.y
        if (px < lx0) lx0 = px
        if (py < ly0) ly0 = py
        if (px > lx1) lx1 = px
        if (py > ly1) ly1 = py
    }

    val lineCross = if (isHorizontal) ly1 - ly0 else lx1 - lx0
    if (lineCross <= 0f || rubyCross > lineCross * FURIGANA_MAX_CROSS_RATIO) return false

    val p0 = if (isHorizontal) lx0 else ly0
    val p1 = if (isHorizontal) lx1 else ly1
    val slack = FURIGANA_CONTAINMENT_SLACK * lineCross
    val overlap = min(r1, p1 + slack) - max(r0, p0 - slack)
    if (overlap < FURIGANA_MIN_CONTAINMENT * rubySpan) return false

    return if (isHorizontal) {
        val rubyMidY = (ry0 + ry1) * 0.5f
        val lineMidY = (ly0 + ly1) * 0.5f
        val gap = ly0 - ry1
        rubyMidY < lineMidY &&
            gap >= FURIGANA_MIN_GAP_RATIO * lineCross &&
            gap <= FURIGANA_MAX_GAP_RATIO * lineCross
    } else {
        val rubyMidX = (rx0 + rx1) * 0.5f
        val lineMidX = (lx0 + lx1) * 0.5f
        val gap = rx0 - lx1
        rubyMidX > lineMidX &&
            gap >= FURIGANA_MIN_GAP_RATIO * lineCross &&
            gap <= FURIGANA_MAX_GAP_RATIO * lineCross
    }
}

private fun hasFiniteBounds(region: TextRegion): Boolean =
    region.x0.isFinite() && region.y0.isFinite() && region.x1.isFinite() && region.y1.isFinite()

private fun isPureKanaRuby(text: String): Boolean {
    if (text.isEmpty()) return false
    var offset = 0
    var count = 0
    while (offset < text.length) {
        val cp = Character.codePointAt(text, offset)
        val isKana = cp in 0x3041..0x3096 ||
            cp in 0x309D..0x309F ||
            cp in 0x30A1..0x30FA ||
            cp in 0x30FC..0x30FF ||
            cp in 0x31F0..0x31FF
        if (!isKana) return false
        count++
        if (count > FURIGANA_MAX_LENGTH) return false
        offset += Character.charCount(cp)
    }
    return count >= 1
}

private fun containsCjkKanji(text: String): Boolean {
    var offset = 0
    while (offset < text.length) {
        val cp = Character.codePointAt(text, offset)
        if (cp in 0x4E00..0x9FFF ||
            cp in 0x3400..0x4DBF ||
            cp in 0xF900..0xFAFF ||
            cp in 0x20000..0x2A6DF ||
            cp in 0x2A700..0x323AF ||
            cp in 0x2F800..0x2FA1F ||
            cp in 0x3005..0x3007
        ) {
            return true
        }
        offset += Character.charCount(cp)
    }
    return false
}
