package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.roundToInt

/** AUTO follows source direction, except Korean translations use natural horizontal typesetting. */
enum class TextOrientation { VERTICAL, HORIZONTAL, AUTO }

/**
 * 排版（純文字框法，可靠）：定位 + 大小都用文字框，框適度放大（[RenderConfig.expandW]/[RenderConfig.expandH]）給呼吸空間。
 * 對齊 parity/typeset_parity.py（§4 第二層：同輸入近輸出）。
 *   不靠氣泡 flood-fill——相鄰氣泡會連通成一塊、整個算錯，已棄用。
 *   直排：CJK 上→下、欄右→左、向上對齊、每欄少 [RenderConfig.colTrim] 字（縮短欄長、減少凸出）、標點旋轉、短 ASCII 串縱中橫（tate-chu-yoko，見 [RenderConfig.tateChuYoko]）。
 *   橫排：左→右、上→下、向上對齊。
 *   文字色：[RenderConfig.colorMode]=auto 取去字後背景亮度判黑/白字（白底黑字、黑底白字）；OCR color head 色相太雜不採用。
 * ★ 後續：字型可選。
 */
object Renderer {

    @JvmOverloads
    fun render(
        page: Bitmap,
        regions: List<TextRegion>,
        cfg: RenderConfig = RenderConfig(),
        tf: Typeface? = null,
        targetLangName: String? = null,
    ): Bitmap = try {
        renderAttempt(page, regions, cfg, tf, avoidProtected = false, targetLangName = targetLangName)
    } catch (_: ProtectedPixelOverlap) {
        // Preserve every previously valid layout. Only an actual protected-pixel change
        // permits one fresh rendering pass with stricter font fitting; no OCR or API work repeats.
        renderAttempt(page, regions, cfg, tf, avoidProtected = true, targetLangName = targetLangName)
    }

    private class ProtectedPixelOverlap : IllegalStateException(
        "Translation overlaps a region whose original pixels must be preserved",
    )

    private fun renderAttempt(
        page: Bitmap,
        regions: List<TextRegion>,
        cfg: RenderConfig,
        tf: Typeface?,
        avoidProtected: Boolean,
        targetLangName: String?,
    ): Bitmap {
        val out = page.copy(Bitmap.Config.ARGB_8888, true)
        try {
            val canvas = Canvas(out)
            val face = tf ?: Typeface.DEFAULT
            val fill = Paint().apply { color = Color.BLACK; isAntiAlias = true; typeface = face }
            val stroke = Paint().apply {
                color = Color.WHITE; style = Paint.Style.STROKE; strokeWidth = 4f
                isAntiAlias = true; typeface = face
            }
            val reflow = horizontalReflow(page, regions, cfg, targetLangName)
            val reserved = reflow.map { RectF(it.bounds.left.toFloat(), it.bounds.top.toFloat(), it.bounds.right.toFloat(), it.bounds.bottom.toFloat()) }
            // The ordinary pass keeps its existing pixel acceptance, including whitespace and
            // rotated glyph gaps. Conservative bounds constrain only a recovery that was needed.
            val protection = protectedAreas(regions, page.width, page.height)
            val protected = if (avoidProtected) {
                val rectangles = protection.upright.map {
                    RectF(
                        (it.left - 1).coerceAtLeast(0).toFloat(),
                        (it.top - 1).coerceAtLeast(0).toFloat(),
                        (it.right + 1).coerceAtMost(page.width).toFloat(),
                        (it.bottom + 1).coerceAtMost(page.height).toFloat(),
                    )
                }
                val oblique = protection.oblique.map { region ->
                    val bounds = RectF(
                        (region.clip.left - 1).coerceAtLeast(0).toFloat(),
                        (region.clip.top - 1).coerceAtLeast(0).toFloat(),
                        (region.clip.right + 1).coerceAtMost(page.width).toFloat(),
                        (region.clip.bottom + 1).coerceAtMost(page.height).toFloat(),
                    )
                    val clip = Path().apply { addRect(bounds, Path.Direction.CW) }
                    // Leave room for pixel coverage and antialiasing during the fitting retry.
                    val shape = region.box.expand(2f).toPath()
                    ObliqueInkExclusion(bounds, if (shape.op(clip, Path.Op.INTERSECT)) shape else clip)
                }
                InkExclusions(rectangles, oblique)
            } else InkExclusions()
            val forbidden = protected.copy(rectangles = reserved + protected.rectangles)
            val scratch = RenderScratch()
            val reflowByMember = HashMap<Int, ReflowArea>()
            val reflowLeaders = HashSet<Int>(reflow.size)
            for (area in reflow) {
                val leader = area.members.minOrNull() ?: continue
                reflowLeaders.add(leader)
                for (member in area.members) {
                    reflowByMember.putIfAbsent(member, area)
                }
            }
            for ((index, region) in regions.withIndex()) {
                if (region.preserveOriginal) continue
                val area = reflowByMember[index]
                if (area != null && index !in reflowLeaders) continue
                val text = area?.text
                    ?: region.translatedText.takeIf { it.isNotBlank() }?.let { displayTextForRender(it, targetLangName) }
                    ?: region.sourceText
                if (text.isBlank()) continue
                check(region.x1 - region.x0 >= 8f && region.y1 - region.y0 >= 8f) {
                    "Translation region is too small to render"
                }
                val (fillColor, outlineColor) = textColors(page, region, cfg, scratch)
                fill.color = fillColor
                stroke.color = outlineColor
                if (area != null) {
                    val bounds = RectF(area.bounds.left.toFloat(), area.bounds.top.toFloat(), area.bounds.right.toFloat(), area.bounds.bottom.toFloat())
                    drawHorizontal(
                        canvas, bounds.left, bounds.top, bounds.right, bounds.bottom, text, fill, stroke,
                        // The verified band already has a pixel inset; another character-count trim
                        // would needlessly split short Korean words inside a safely widened balloon.
                        cfg.copy(expandW = 1f, expandH = 1f, rowTrim = 0), false, bounds, protected,
                        scratch = scratch,
                    )
                    continue
                }
                val vertical = when (cfg.orientation) {
                    TextOrientation.AUTO -> region.direction == "v" && !hasHangul(text)
                    TextOrientation.VERTICAL -> true
                    TextOrientation.HORIZONTAL -> false
                }
                // 斜框：繞區域中心旋轉畫布、用去傾斜框排版。
                // 旋轉方向經 PCA 量測對齊 m-i-t 樣本：region 正角＝文字右端下斜。
                // Android Canvas 正角＝順時針（y 朝下）＝右端下斜 → 直接 +angle（parity 用 PIL、正角逆時針故取 -angle）。
                val rotate = abs(region.angle) >= 1f
                val x0: Float; val y0: Float; val x1: Float; val y1: Float
                if (rotate) {
                    check(region.boxW > 0f && region.boxH > 0f) {
                        "Rotated translation region has non-positive box dimensions"
                    }
                    x0 = region.cx - region.boxW / 2f; y0 = region.cy - region.boxH / 2f
                    x1 = region.cx + region.boxW / 2f; y1 = region.cy + region.boxH / 2f
                    canvas.save(); canvas.rotate(region.angle, region.cx, region.cy)
                } else {
                    x0 = region.x0; y0 = region.y0; x1 = region.x1; y1 = region.y1
                }
                if (vertical) drawVertical(canvas, x0, y0, x1, y1, text, fill, stroke, cfg, region.onArt, forbidden, scratch)
                else drawHorizontal(
                    canvas, x0, y0, x1, y1, text, fill, stroke, cfg, region.onArt,
                    forbidden = forbidden, sourceVertical = region.direction == "v", scratch = scratch,
                )
                if (rotate) canvas.restore()
            }
            checkProtectedPixels(page, out, protection.bounds)
            return out
        } catch (error: Throwable) {
            out.recycle()
            throw error
        }
    }

    private fun horizontalReflow(
        page: Bitmap,
        regions: List<TextRegion>,
        cfg: RenderConfig,
        targetLangName: String?,
    ): List<ReflowArea> {
        if (cfg.orientation == TextOrientation.VERTICAL) return emptyList()
        fun bounds(region: TextRegion, expand: Boolean): PixelBounds {
            val padX = if (expand) (region.x1 - region.x0) * maxOf(0f, cfg.expandW - 1f) / 2f else 0f
            val padY = if (expand) (region.y1 - region.y0) * maxOf(0f, cfg.expandH - 1f) / 2f else 0f
            return PixelBounds(
                floor(region.x0 - padX).toInt().coerceIn(0, page.width),
                floor(region.y0 - padY).toInt().coerceIn(0, page.height),
                ceil(region.x1 + padX).toInt().coerceIn(0, page.width),
                ceil(region.y1 + padY).toInt().coerceIn(0, page.height),
            )
        }
        // Reuse one bounded tile buffer (256 KiB); O(1) memory even on 40 MP pages.
        val buf = IntArray(REFLOW_TILE_PIXELS)
        val scanner = object : ReflowClearScanner {
            override fun isRectClear(box: PixelBounds): Boolean {
                val w = box.width
                val h = box.bottom - box.top
                if (w <= 0 || h <= 0) return true
                val scanBuf = if (w > buf.size) IntArray(w) else buf
                val rowsPerChunk = maxOf(1, scanBuf.size / w)
                var y = box.top
                while (y < box.bottom) {
                    val rows = minOf(rowsPerChunk, box.bottom - y)
                    page.getPixels(scanBuf, 0, w, box.left, y, w, rows)
                    val count = w * rows
                    for (i in 0 until count) {
                        if (!isReflowClearWhite(scanBuf[i])) return false
                    }
                    y += rows
                }
                return true
            }

            override fun scanLeft(
                startX: Int,
                minX: Int,
                top: Int,
                bottom: Int,
                isBlockedX: (Int) -> Boolean,
            ): WallScan {
                var effectiveMinX = startX
                while (effectiveMinX > minX && !isBlockedX(effectiveMinX - 1)) {
                    effectiveMinX--
                }
                val bandH = bottom - top
                if (bandH <= 0 || effectiveMinX >= startX) {
                    return WallScan(effectiveMinX, hitWall = false)
                }
                if (bandH > buf.size) {
                    var x = startX - 1
                    while (x >= effectiveMinX) {
                        var y = top
                        while (y < bottom) {
                            val rows = minOf(buf.size, bottom - y)
                            page.getPixels(buf, 0, 1, x, y, 1, rows)
                            for (i in 0 until rows) {
                                if (!isReflowClearWhite(buf[i])) return WallScan(x + 1, hitWall = true)
                            }
                            y += rows
                        }
                        x--
                    }
                    return WallScan(effectiveMinX, hitWall = false)
                }
                val chunkW = maxOf(1, buf.size / bandH)
                var rightEdge = startX
                while (rightEdge > effectiveMinX) {
                    val w = minOf(chunkW, rightEdge - effectiveMinX)
                    val chunkLeft = rightEdge - w
                    page.getPixels(buf, 0, w, chunkLeft, top, w, bandH)
                    for (dx in w - 1 downTo 0) {
                        var idx = dx
                        for (dy in 0 until bandH) {
                            if (!isReflowClearWhite(buf[idx])) {
                                return WallScan(chunkLeft + dx + 1, hitWall = true)
                            }
                            idx += w
                        }
                    }
                    rightEdge = chunkLeft
                }
                return WallScan(effectiveMinX, hitWall = false)
            }

            override fun scanRight(
                startX: Int,
                maxX: Int,
                top: Int,
                bottom: Int,
                isBlockedX: (Int) -> Boolean,
            ): WallScan {
                var effectiveMaxX = startX
                while (effectiveMaxX < maxX && !isBlockedX(effectiveMaxX)) {
                    effectiveMaxX++
                }
                val bandH = bottom - top
                if (bandH <= 0 || effectiveMaxX <= startX) {
                    return WallScan(effectiveMaxX, hitWall = false)
                }
                if (bandH > buf.size) {
                    var x = startX
                    while (x < effectiveMaxX) {
                        var y = top
                        while (y < bottom) {
                            val rows = minOf(buf.size, bottom - y)
                            page.getPixels(buf, 0, 1, x, y, 1, rows)
                            for (i in 0 until rows) {
                                if (!isReflowClearWhite(buf[i])) return WallScan(x, hitWall = true)
                            }
                            y += rows
                        }
                        x++
                    }
                    return WallScan(effectiveMaxX, hitWall = false)
                }
                val chunkW = maxOf(1, buf.size / bandH)
                var leftEdge = startX
                while (leftEdge < effectiveMaxX) {
                    val w = minOf(chunkW, effectiveMaxX - leftEdge)
                    page.getPixels(buf, 0, w, leftEdge, top, w, bandH)
                    for (dx in 0 until w) {
                        var idx = dx
                        for (dy in 0 until bandH) {
                            if (!isReflowClearWhite(buf[idx])) {
                                return WallScan(leftEdge + dx, hitWall = true)
                            }
                            idx += w
                        }
                    }
                    leftEdge += w
                }
                return WallScan(effectiveMaxX, hitWall = false)
            }
        }
        fun trimmedFlatWhiteSeed(box: PixelBounds, region: TextRegion): PixelBounds {
            if (region.onArt || region.dbgWhite < 245f || scanner.isRectClear(box)) return box
            val bw = box.width
            val bh = box.bottom - box.top
            val dy = minOf(bh / 8, 20)
            val dx = minOf(bw / 8, 8)
            val trials = listOfNotNull(
                if (dy > 0 && bh - 2 * dy >= 8) PixelBounds(box.left, box.top + dy, box.right, box.bottom - dy) else null,
                if (dx > 0 && bw - 2 * dx >= 8) PixelBounds(box.left + dx, box.top, box.right - dx, box.bottom) else null,
                if (dx > 0 && dy > 0 && bw - 2 * dx >= 8 && bh - 2 * dy >= 8) {
                    PixelBounds(box.left + dx, box.top + dy, box.right - dx, box.bottom - dy)
                } else null,
            )
            return trials.firstOrNull { scanner.isRectClear(it) } ?: box
        }
        val columns = regions.mapIndexedNotNull { index, region ->
            val text = region.translatedText.takeIf { it.isNotBlank() }
                ?.let { displayTextForRender(it, targetLangName) }
                .orEmpty()
            val rawBox = bounds(region, false)
            if (region.preserveOriginal || region.direction != "v" || abs(region.angle) >= 1f ||
                !hasHangul(text) || rawBox.width < 8 || rawBox.bottom - rawBox.top < 8
            ) null else {
                val seedBox = trimmedFlatWhiteSeed(rawBox, region)
                ReflowColumn(index, seedBox, text)
            }
        }
        if (columns.isEmpty()) return emptyList()
        val obstacles = regions.mapIndexed { index, region -> index to bounds(region, !region.preserveOriginal) }.toMap()
        return planBubbleReflow(columns, obstacles, page.width, page.height, scanner)
    }

    /** A neighboring translation may expand across a protected caption; never commit such a page. */
    private fun checkProtectedPixels(source: Bitmap, rendered: Bitmap, bounds: List<PixelBounds>) {
        val maxWidth = bounds.maxOfOrNull { it.width } ?: return
        val maxChunkRows = minOf(64, bounds.maxOf { (it.bottom - it.top).coerceAtLeast(1) })
        val before = IntArray(maxWidth * maxChunkRows)
        val after = IntArray(maxWidth * maxChunkRows)
        for (box in bounds) {
            val boxW = box.width
            if (boxW <= 0 || box.top >= box.bottom) continue
            var y = box.top
            while (y < box.bottom) {
                val rows = minOf(maxChunkRows, box.bottom - y)
                source.getPixels(before, 0, boxW, box.left, y, boxW, rows)
                rendered.getPixels(after, 0, boxW, box.left, y, boxW, rows)
                val count = boxW * rows
                for (i in 0 until count) {
                    if (before[i] != after[i]) throw ProtectedPixelOverlap()
                }
                y += rows
            }
        }
    }

    private class RenderScratch {
        val matrix = Matrix()
        val glyphs = Path()
        val ink = Path()
        val overlap = Path()
        val rect = Rect()
        val rectF = RectF()
        val conservative = RectF()
        val fallback = RectF()
        var lumBuf: IntArray? = null

        fun lumBuffer(width: Int): IntArray {
            val existing = lumBuf
            if (existing != null && existing.size >= width) return existing
            val allocated = IntArray(maxOf(LUM_SCRATCH_PIXELS, width))
            if (existing == null && allocated.size == LUM_SCRATCH_PIXELS) {
                lumBuf = allocated
            }
            return allocated
        }
    }

    private fun buildInkFromGlyphs(paint: Paint, x: Float, baseline: Float, scratch: RenderScratch) {
        // Always rewind before both stroke and fill passes so bitmap-only emoji lines never retain stale paths.
        scratch.ink.rewind()
        if (!scratch.glyphs.isEmpty) {
            // getFillPath expands STROKE geometry, including joins, rather than assuming half-width padding.
            paint.getFillPath(scratch.glyphs, scratch.ink)
        }
        if (!scratch.rect.isEmpty) {
            scratch.fallback.set(scratch.rect)
            scratch.fallback.offset(x, baseline)
            if (paint.style != Paint.Style.FILL) {
                scratch.fallback.inset(-paint.strokeWidth / 2f, -paint.strokeWidth / 2f)
            }
            scratch.ink.addRect(scratch.fallback, Path.Direction.CW)
        }
    }

    private fun preparedInkFits(
        canvas: Canvas,
        x: Float,
        baseline: Float,
        paint: Paint,
        includePage: Boolean,
        allowed: RectF?,
        forbidden: InkExclusions,
        scratch: RenderScratch,
    ): Boolean {
        buildInkFromGlyphs(paint, x, baseline, scratch)
        if (scratch.ink.isEmpty) return true
        if (includePage) {
            scratch.ink.transform(scratch.matrix)
            scratch.ink.computeBounds(scratch.rectF, true)
            val bounds = scratch.rectF
            return bounds.left >= 0f && bounds.top >= 0f &&
                bounds.right <= canvas.width && bounds.bottom <= canvas.height &&
                (allowed == null || allowed.contains(bounds)) &&
                !forbidden.overlaps(scratch.ink, bounds, scratch.overlap)
        }
        scratch.ink.computeBounds(scratch.rectF, true)
        return allowed == null || allowed.contains(scratch.rectF)
    }

    private fun drawLineInsidePage(
        canvas: Canvas,
        text: String,
        x: Float,
        baseline: Float,
        fill: Paint,
        stroke: Paint,
        border: Boolean,
        allowed: RectF?,
        forbidden: InkExclusions,
        scratch: RenderScratch,
    ) {
        @Suppress("DEPRECATION")
        canvas.getMatrix(scratch.matrix)
        scratch.glyphs.rewind()
        fill.getTextPath(text, 0, text.length, x, baseline, scratch.glyphs)
        fill.getTextBounds(text, 0, text.length, scratch.rect)
        if (border) {
            verifyAndDrawPreparedLine(canvas, text, x, baseline, stroke, allowed, forbidden, scratch)
        }
        verifyAndDrawPreparedLine(canvas, text, x, baseline, fill, allowed, forbidden, scratch)
    }

    private fun verifyAndDrawPreparedLine(
        canvas: Canvas,
        text: String,
        x: Float,
        baseline: Float,
        paint: Paint,
        allowed: RectF?,
        forbidden: InkExclusions,
        scratch: RenderScratch,
    ) {
        buildInkFromGlyphs(paint, x, baseline, scratch)
        if (!scratch.ink.isEmpty) {
            scratch.ink.transform(scratch.matrix)
            scratch.ink.computeBounds(scratch.rectF, true)
            val bounds = scratch.rectF
            check(bounds.left >= 0f && bounds.top >= 0f && bounds.right <= canvas.width && bounds.bottom <= canvas.height) {
                "Translation glyphs or outline extend beyond the page; " +
                    "fontSize=${paint.textSize}; paint=${paint.style}; " +
                    "ink=[${bounds.left},${bounds.top},${bounds.right},${bounds.bottom}]; " +
                    "page=[${canvas.width},${canvas.height}]"
            }
            check(allowed == null || allowed.contains(bounds)) {
                "Translation glyphs or outline extend beyond the verified clear background"
            }
            check(!forbidden.overlaps(scratch.ink, bounds, scratch.overlap)) {
                "Translation glyphs or outline overlap another reflow area or a protected original region"
            }
        }
        canvas.drawText(text, x, baseline, paint)
    }

    private fun prepareScratchGlyphsForPaint(
        canvas: Canvas,
        text: String,
        x: Float,
        baseline: Float,
        paint: Paint,
        scratch: RenderScratch,
    ) {
        @Suppress("DEPRECATION")
        canvas.getMatrix(scratch.matrix)
        scratch.glyphs.rewind()
        paint.getTextPath(text, 0, text.length, x, baseline, scratch.glyphs)
        paint.getTextBounds(text, 0, text.length, scratch.rect)
    }

    private fun scratchTextFitsInsidePage(
        canvas: Canvas,
        text: String,
        x: Float,
        baseline: Float,
        paint: Paint,
        allowed: RectF? = null,
        forbidden: InkExclusions = InkExclusions(),
        scratch: RenderScratch,
    ): Boolean {
        prepareScratchGlyphsForPaint(canvas, text, x, baseline, paint, scratch)
        return preparedInkFits(canvas, x, baseline, paint, includePage = true, allowed = allowed, forbidden = forbidden, scratch = scratch)
    }

    private fun scratchDrawTextInsidePage(
        canvas: Canvas,
        text: String,
        x: Float,
        baseline: Float,
        paint: Paint,
        allowed: RectF? = null,
        forbidden: InkExclusions = InkExclusions(),
        scratch: RenderScratch,
    ) {
        prepareScratchGlyphsForPaint(canvas, text, x, baseline, paint, scratch)
        verifyAndDrawPreparedLine(canvas, text, x, baseline, paint, allowed, forbidden, scratch)
    }

    /** Shared ink geometry for fitting and final validation, including bitmap-glyph bounds. */
    private fun textInkPath(text: String, x: Float, baseline: Float, paint: Paint): Path {
        val glyphs = Path()
        paint.getTextPath(text, 0, text.length, x, baseline, glyphs)
        val ink = Path()
        if (!glyphs.isEmpty) {
            // getFillPath expands STROKE geometry, including joins, rather than assuming half-width padding.
            paint.getFillPath(glyphs, ink)
        }
        // Always include full-run bounds: a Korean + bitmap-emoji run can have a nonempty
        // vector path that covers only its Korean glyphs. The rectangle is conservative
        // under rotation; vector geometry above still supplies precise outline joins.
        val runBounds = Rect()
        paint.getTextBounds(text, 0, text.length, runBounds)
        if (!runBounds.isEmpty) {
            val fallback = RectF(runBounds).apply {
                offset(x, baseline)
                if (paint.style != Paint.Style.FILL) inset(-paint.strokeWidth / 2f, -paint.strokeWidth / 2f)
            }
            ink.addRect(fallback, Path.Direction.CW)
        }
        return ink
    }

    /** Check actual glyph ink, including outlines and the current rotation/scale, before drawing. */
    private fun drawTextInsidePage(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint, allowed: RectF? = null, forbidden: InkExclusions = InkExclusions()) {
        val ink = transformedInk(canvas, text, x, baseline, paint)
        if (ink != null) {
            val bounds = ink.bounds
            check(bounds.left >= 0f && bounds.top >= 0f && bounds.right <= canvas.width && bounds.bottom <= canvas.height) {
                "Translation glyphs or outline extend beyond the page; " +
                    "fontSize=${paint.textSize}; paint=${paint.style}; " +
                    "ink=[${bounds.left},${bounds.top},${bounds.right},${bounds.bottom}]; " +
                    "page=[${canvas.width},${canvas.height}]"
            }
            check(allowed == null || allowed.contains(bounds)) {
                "Translation glyphs or outline extend beyond the verified clear background"
            }
            check(!forbidden.overlaps(ink)) {
                "Translation glyphs or outline overlap another reflow area or a protected original region"
            }
        }
        canvas.drawText(text, x, baseline, paint)
    }

    private data class GlyphInk(val path: Path, val bounds: RectF)

    private data class ObliqueInkExclusion(val bounds: RectF, val shape: Path)

    private data class InkExclusions(
        val rectangles: List<RectF> = emptyList(),
        val oblique: List<ObliqueInkExclusion> = emptyList(),
    ) {
        fun overlaps(ink: GlyphInk): Boolean = overlaps(ink.path, ink.bounds, Path())

        fun overlaps(path: Path, bounds: RectF, overlapScratch: Path): Boolean {
            if (rectangles.any { RectF.intersects(it, bounds) }) return true
            for (area in oblique) {
                if (!RectF.intersects(area.bounds, bounds)) continue
                overlapScratch.rewind()
                if (!overlapScratch.op(path, area.shape, Path.Op.INTERSECT) || !overlapScratch.isEmpty) return true
            }
            return false
        }
    }

    private fun transformedInk(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint): GlyphInk? {
        val ink = textInkPath(text, x, baseline, paint)
        if (ink.isEmpty) return null
        @Suppress("DEPRECATION")
        val transform = canvas.matrix
        ink.transform(transform)
        return GlyphInk(ink, RectF().also { ink.computeBounds(it, true) })
    }

    /** Use exactly the final draw guard's ink, transforms and constraints while selecting a size. */
    private fun textFitsInsidePage(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint, allowed: RectF? = null, forbidden: InkExclusions = InkExclusions()): Boolean {
        val ink = transformedInk(canvas, text, x, baseline, paint) ?: return true
        val bounds = ink.bounds
        return bounds.left >= 0f && bounds.top >= 0f && bounds.right <= canvas.width && bounds.bottom <= canvas.height &&
            (allowed == null || allowed.contains(bounds)) && !forbidden.overlaps(ink)
    }

    private fun fitInkAtOrBelow(preferred: Int, minimum: Int, fits: (Int) -> Boolean): Int? =
        (preferred downTo minimum).firstOrNull(fits)

    /** Maximum width of a centered horizontal line after the current canvas transformation. */
    private fun centeredPageWidth(canvas: Canvas, cx: Float, cy: Float): Float {
        @Suppress("DEPRECATION")
        val transform = canvas.matrix
        val center = floatArrayOf(cx, cy)
        val axis = floatArrayOf(1f, 0f)
        transform.mapPoints(center)
        transform.mapVectors(axis)
        if (center[0] < 0f || center[0] > canvas.width || center[1] < 0f || center[1] > canvas.height) return 0f
        val halfX = if (abs(axis[0]) > 0.000001f) minOf(center[0], canvas.width - center[0]) / abs(axis[0]) else Float.POSITIVE_INFINITY
        val halfY = if (abs(axis[1]) > 0.000001f) minOf(center[1], canvas.height - center[1]) / abs(axis[1]) else Float.POSITIVE_INFINITY
        return 2f * minOf(halfX, halfY)
    }

    /** 文字色 (fill, outline)：auto＝取去字後背景亮度（暗底白字、亮底黑字，對齊 parity auto_colors）；mono＝黑字白邊。 */
    private fun textColors(page: Bitmap, r: TextRegion, cfg: RenderConfig, scratch: RenderScratch): Pair<Int, Int> {
        if (cfg.colorMode == "mono") return Color.BLACK to Color.WHITE
        // 壓在畫面上(lama 重建的 busy 背景)：一律黑字+粗白邊。白邊把字框出來，任何雜亂背景都讀得到（對齊 m-i-t 做法）。
        if (r.onArt) return Color.BLACK to Color.WHITE
        val lum = bgLuminance(page, r.x0, r.y0, r.x1, r.y1, scratch)
        return if (lum < cfg.bgDark) Color.WHITE to Color.BLACK else Color.BLACK to Color.WHITE
    }

    /** 去字後背景在文字框內的平均亮度（Rec.601）。 */
    private fun bgLuminance(
        page: Bitmap,
        rx0: Float,
        ry0: Float,
        rx1: Float,
        ry1: Float,
        scratch: RenderScratch,
    ): Float {
        val w = page.width
        val h = page.height
        val x0 = rx0.toInt().coerceIn(0, w - 1)
        val y0 = ry0.toInt().coerceIn(0, h - 1)
        val x1 = rx1.toInt().coerceIn(x0 + 1, w)
        val y1 = ry1.toInt().coerceIn(y0 + 1, h)
        val bw = x1 - x0
        val bh = y1 - y0
        val buf = scratch.lumBuffer(bw)
        val rowsPerChunk = maxOf(1, buf.size / bw)
        var sum = 0.0
        var y = y0
        while (y < y1) {
            val rows = minOf(rowsPerChunk, y1 - y)
            AnalysisRgb.readWhitePixels(page, buf, 0, bw, x0, y, bw, rows)
            val count = bw * rows
            for (i in 0 until count) {
                val p = buf[i]
                sum += 0.299 * ((p shr 16) and 0xFF) + 0.587 * ((p shr 8) and 0xFF) + 0.114 * (p and 0xFF)
            }
            y += rows
        }
        return (sum / (bw.toLong() * bh.toLong())).toFloat()
    }

    /** 直排：欄右→左、格上→下、向上對齊；大小填滿放大後的文字框、每欄少 colTrim 格。每格＝1 字或 1 個縱中橫短串。 */
    private fun drawVertical(
        canvas: Canvas,
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float,
        text: String,
        fill: Paint,
        stroke: Paint,
        cfg: RenderConfig,
        onArt: Boolean = false,
        forbidden: InkExclusions = InkExclusions(),
        scratch: RenderScratch = RenderScratch(),
    ) {
        val paragraphs = text.replace("\r\n", "\n").replace('\r', '\n').split('\n')
            .map { toVerticalCells(it, cfg.tateChuYoko) }
        fun columnsAt(cpc: Int): List<List<String>> = paragraphs.flatMap {
            if (it.isEmpty()) listOf(emptyList()) else splitColumnsV(it, cpc)
        }
        val bw = (x1 - x0) * cfg.expandW         // 寬：放大後的文字框寬
        val colRoom = (y1 - y0) * cfg.expandH    // 直欄可用高（從文字框頂往下）
        fun fitsLayout(s: Int): Boolean {
            val lh = s * 1.05f; val cw = s * 1.1f
            val cpc = maxOf(1, (colRoom / lh).toInt() - cfg.colTrim)
            val columns = columnsAt(cpc)
            return columns.size * cw <= bw && columns.maxOf { it.size } * lh <= colRoom
        }
        fun configureSize(size: Int) {
            fill.textSize = size.toFloat(); stroke.textSize = size.toFloat()
            stroke.strokeWidth = maxOf(2f, size * (if (onArt) cfg.artStrokeRatio else STROKE_RATIO))
        }
        fun visitCells(size: Int, draw: Boolean): Boolean {
            val lh = size * 1.05f; val cw = size * 1.1f
            val cpc = maxOf(1, (colRoom / lh).toInt() - cfg.colTrim)
            val columns = columnsAt(cpc)
            val cols = columns.size
            val tcx = (x0 + x1) / 2f
            val rightCx = tcx + cols * cw / 2f - cw / 2f
            val blockH = columns.maxOf { it.size } * lh
            val startCy = (y0 + y1) / 2f - blockH / 2f
            for (col in 0 until cols) {
                val cx = rightCx - col * cw
                var cy = startCy
                for (cell in columns[col]) {
                    val fits = if (cell.length in 2..MAX_TCY && cell.all(::isTcyChar)) {
                        drawTateChuYoko(canvas, cell, cx, cy + lh / 2f, cw, fill, stroke, cfg.fontBorder, forbidden, draw, scratch)
                    } else {
                        drawCharVertical(canvas, cell, cx, cy + lh / 2f, fill, stroke, cfg.fontBorder, forbidden, draw, scratch)
                    }
                    if (!fits) return false
                    cy += lh
                }
            }
            return true
        }
        val preferred = fittingFontSize(cfg.fontSizeMin, min(colRoom.toInt(), cfg.fontSizeMax), cfg.fontScale, ::fitsLayout)
        val size = fitInkAtOrBelow(preferred, cfg.fontSizeMin) { candidate ->
            configureSize(candidate)
            fitsLayout(candidate) && visitCells(candidate, draw = false)
        } ?: preferred
        configureSize(size)
        visitCells(size, draw = true)
    }

    /**
     * 直排切格：一般字一格；連續短 ASCII 串（2–[MAX_TCY] 字的數字/字母/!?）併成一個縱中橫格（tate-chu-yoko）。
     * 單字 ASCII（如獨立「5」）維持單格；過長串（> MAX_TCY，如英文長詞）退回逐字（避免水平壓太扁）。
     */
    private fun toVerticalCells(chars: String, enabled: Boolean): List<String> {
        val graphemes = textClusters(chars)
        if (!enabled) return graphemes
        val cells = ArrayList<String>()
        var i = 0
        val n = graphemes.size
        while (i < n) {
            if (graphemes[i].length == 1 && isTcyChar(graphemes[i][0])) {
                var j = i + 1
                while (j < n && graphemes[j].length == 1 && isTcyChar(graphemes[j][0])) j++
                if (j - i in 2..MAX_TCY) {
                    cells.add(graphemes.subList(i, j).joinToString(""))
                } else {
                    cells.addAll(graphemes.subList(i, j))
                }
                i = j
            } else {
                cells.add(graphemes[i]); i++
            }
        }
        return cells
    }

    private fun isTcyChar(c: Char): Boolean =
        c in '0'..'9' || c in 'A'..'Z' || c in 'a'..'z' || c == '!' || c == '?'

    /** Keep opening marks with the next body and closing marks with the previous vertical cell. */
    private fun splitColumnsV(cells: List<String>, cpc: Int): List<List<String>> {
        val cols = ArrayList<List<String>>()
        var i = 0
        // Lookahead only advances, including across blank-only columns.
        var next = 0
        val n = cells.size
        while (i < n) {
            var end = minOf(i + cpc, n)
            if (end < n) {
                var previous = end - 1
                while (previous >= i && cells[previous].isBlank()) previous--
                if (previous >= i && cells[previous].firstOrNull()?.let { it in NO_END } == true) {
                    do {
                        end = previous
                        previous--
                        while (previous >= i && cells[previous].isBlank()) previous--
                    } while (previous >= i && cells[previous].firstOrNull()?.let { it in NO_END } == true)
                    if (previous < i) {
                        end = minOf(i + cpc, n)
                        while (end < n && (cells[end - 1].isBlank() || cells[end - 1].firstOrNull()?.let { it in NO_END } == true)) end++
                    }
                }
            }
            // Do not split a grapheme/TCY cell or a longer punctuation run; the fitter may reject it.
            next = maxOf(next, end)
            while (next < n && cells[next].isBlank()) next++
            while (next < n && cells[next].firstOrNull()?.let { it in NO_START } == true) {
                end = next + 1
                next = end
                while (next < n && cells[next].isBlank()) next++
            }
            cols.add(cells.subList(i, end).toList())
            i = end
        }
        return cols
    }

    /** 縱中橫：把短 ASCII 串在一個直排格內水平並排、置中於欄心；超出格寬只橫向壓縮（高度不變、與鄰字視覺一致）。 */
    private fun drawTateChuYoko(
        canvas: Canvas,
        group: String,
        cx: Float,
        cyc: Float,
        cellW: Float,
        fill: Paint,
        stroke: Paint,
        border: Boolean,
        forbidden: InkExclusions = InkExclusions(),
        draw: Boolean = true,
        scratch: RenderScratch = RenderScratch(),
    ): Boolean {
        val w = fill.measureText(group)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val target = cellW * 0.92f
        val scaleX = if (w > target) target / w else 1f
        canvas.save()
        try {
            if (scaleX != 1f) canvas.scale(scaleX, 1f, cx, baseline)
            val tx = cx - w / 2f
            if (!draw) {
                return (!border || scratchTextFitsInsidePage(canvas, group, tx, baseline, stroke, forbidden = forbidden, scratch = scratch)) &&
                    scratchTextFitsInsidePage(canvas, group, tx, baseline, fill, forbidden = forbidden, scratch = scratch)
            }
            if (border) scratchDrawTextInsidePage(canvas, group, tx, baseline, stroke, forbidden = forbidden, scratch = scratch)
            scratchDrawTextInsidePage(canvas, group, tx, baseline, fill, forbidden = forbidden, scratch = scratch)
            return true
        } finally {
            canvas.restore()
        }
    }

    /** 橫排：列上→下、字左→右、向上對齊；大小填滿放大後的文字框。 */
    private fun drawHorizontal(
        canvas: Canvas,
        x0: Float,
        y0: Float,
        x1: Float,
        y1: Float,
        text: String,
        fill: Paint,
        stroke: Paint,
        cfg: RenderConfig,
        onArt: Boolean = false,
        allowed: RectF? = null,
        forbidden: InkExclusions = InkExclusions(),
        sourceVertical: Boolean = false,
        scratch: RenderScratch = RenderScratch(),
    ) {
        val prepared = prepareTranslationText(text)
        val measureRange: (String, Int, Int) -> Float = { s, a, b -> fill.measureText(s, a, b) }
        val bw = (x1 - x0) * cfg.expandW
        val effectiveExpandH = if (
            sourceVertical && allowed == null && cfg.fontSizeMin < cfg.fontSizeMax &&
            (y1 - y0) > (x1 - x0) * 1.2f
        ) {
            minOf(cfg.expandH, 1.08f)
        } else {
            cfg.expandH
        }
        val rowRoom = (y1 - y0) * effectiveExpandH
        var wrapRoom = bw
        var pageWrap = false
        var cachedSize = -1
        var cachedWrapRoom = Float.NaN
        var cachedPageWrap = false
        var cachedWrap: WrappedTranslation? = null
        fun configureSize(size: Int) {
            fill.textSize = size.toFloat()
            stroke.textSize = size.toFloat()
            stroke.strokeWidth = maxOf(2f, size * (if (onArt) cfg.artStrokeRatio else STROKE_RATIO))
        }
        fun wrapWidth(size: Int): Float {
            // A measured advance excludes outlines. Reserve their diameter for verified bands;
            // actual overhangs/joins are additionally checked with the same geometry as drawing.
            val room = wrapRoom - if ((allowed != null || pageWrap) && cfg.fontBorder) stroke.strokeWidth else 0f
            return horizontalWrapWidth(room, size, cfg.rowTrim)
        }
        fun maxLinesFor(lh: Float): Int {
            if (!lh.isFinite() || lh <= 0f) return Int.MAX_VALUE
            var limit = floor(rowRoom / lh).toInt().coerceAtLeast(0)
            while (limit < Int.MAX_VALUE && (limit + 1) * lh <= rowRoom) limit++
            return limit
        }
        fun wrapBalanced(size: Int, maxLinesLimit: Int): WrappedTranslation? {
            val cached = cachedWrap
            if (cached != null && cachedSize == size && cachedWrapRoom == wrapRoom && cachedPageWrap == pageWrap) {
                return if (cached.lines.size <= maxLinesLimit) cached else null
            }
            val width = wrapWidth(size)
            if (!width.isFinite() || width <= 0f) return null
            val wrap = wrapPreparedMeasured(prepared, width, measureRange, maxLinesLimit, balanceKorean = true)
                ?: return null
            cachedSize = size
            cachedWrapRoom = wrapRoom
            cachedPageWrap = pageWrap
            cachedWrap = wrap
            return wrap
        }
        fun fitsInk(lines: List<String>, includePage: Boolean): Boolean {
            if (allowed == null && !includePage) return true
            val lh = horizontalLineHeight(fill)
            val fm = fill.fontMetrics
            val tcx = (x0 + x1) / 2f
            var baseline = (y0 + y1) / 2f - lines.size * lh / 2f + (lh - fm.descent - fm.ascent) / 2f
            @Suppress("DEPRECATION")
            canvas.getMatrix(scratch.matrix)
            val isIdentity = scratch.matrix.isIdentity
            val margin = 4f + if (cfg.fontBorder) stroke.strokeWidth * maxOf(stroke.strokeMiter, 1f) else 0f
            val fallbackMargin = (if (cfg.fontBorder) stroke.strokeWidth / 2f else 0f) + 2f
            val pageW = canvas.width.toFloat()
            val pageH = canvas.height.toFloat()
            for (line in lines) {
                val lineW = fill.measureText(line)
                val tx = tcx - lineW / 2f
                fill.getTextBounds(line, 0, line.length, scratch.rect)
                if (isIdentity && !scratch.rect.isEmpty) {
                    scratch.conservative.set(scratch.rect)
                    scratch.conservative.offset(tx, baseline)
                    scratch.conservative.inset(-margin, -margin)
                    scratch.fallback.set(tx, baseline + fm.ascent, tx + lineW, baseline + fm.descent)
                    scratch.fallback.inset(-fallbackMargin, -fallbackMargin)
                    scratch.conservative.union(scratch.fallback)
                    val fitsPage = !includePage || (
                        scratch.conservative.left >= 0f &&
                            scratch.conservative.top >= 0f &&
                            scratch.conservative.right <= pageW &&
                            scratch.conservative.bottom <= pageH
                        )
                    val fitsAllowed = allowed == null || allowed.contains(scratch.conservative)
                    val fitsForbidden = !includePage || (
                        forbidden.rectangles.none { RectF.intersects(it, scratch.conservative) } &&
                            forbidden.oblique.none { RectF.intersects(it.bounds, scratch.conservative) }
                        )
                    if (fitsPage && fitsAllowed && fitsForbidden) {
                        baseline += lh
                        continue
                    }
                }
                scratch.glyphs.rewind()
                fill.getTextPath(line, 0, line.length, tx, baseline, scratch.glyphs)
                if (!preparedInkFits(canvas, tx, baseline, fill, includePage, allowed, forbidden, scratch)) return false
                if (cfg.fontBorder &&
                    !preparedInkFits(canvas, tx, baseline, stroke, includePage, allowed, forbidden, scratch)
                ) {
                    return false
                }
                baseline += lh
            }
            return true
        }
        fun fitsLayout(s: Int, includePage: Boolean): Boolean {
            configureSize(s)
            val lh = horizontalLineHeight(fill)
            if (prepared.paragraphs.size * lh > rowRoom) return false
            val width = wrapWidth(s)
            if (!width.isFinite() || width <= 0f) return false
            val maxLinesLimit = maxLinesFor(lh)
            val balance = allowed != null || includePage
            val wrap = if (balance) {
                wrapBalanced(s, maxLinesLimit)
            } else {
                wrapPreparedMeasured(prepared, width, measureRange, maxLinesLimit, balanceKorean = false)
            } ?: return false
            val ls = wrap.lines
            val maxW = ls.maxOfOrNull { fill.measureText(it) } ?: 0f
            return ls.size * lh <= rowRoom && maxW <= wrapRoom && fitsInk(ls, includePage)
        }
        val maxByParagraphs = if (prepared.paragraphs.isNotEmpty()) {
            maxOf(cfg.fontSizeMin, floor(rowRoom / (prepared.paragraphs.size * 1.18f)).toInt() + 1)
        } else {
            cfg.fontSizeMax
        }
        val preferred = fittingFontSize(cfg.fontSizeMin, minOf(rowRoom.toInt(), cfg.fontSizeMax, maxByParagraphs), cfg.fontScale) { fitsLayout(it, includePage = false) }
        var fitted = fitInkAtOrBelow(preferred, cfg.fontSizeMin) { fitsLayout(it, includePage = true) }
        if (fitted == null && cfg.fontSizeMin < cfg.fontSizeMax) {
            val pageRoom = centeredPageWidth(canvas, (x0 + x1) / 2f, (y0 + y1) / 2f)
            if (pageRoom > 0f && pageRoom < bw) {
                // Try one bounded rewrap at the same center and rotation, keeping every glyph
                // and the configured minimum. The actual transformed ink still decides safety.
                wrapRoom = pageRoom
                pageWrap = true
                fitted = fitInkAtOrBelow(preferred, cfg.fontSizeMin) { fitsLayout(it, includePage = true) }
                if (fitted == null) {
                    wrapRoom = bw
                    pageWrap = false
                }
            }
        }
        var bestWrap: WrappedTranslation? = null
        if (fitted != null && !pageWrap && cfg.fontSizeMin < cfg.fontSizeMax && prepared.hasHangul) {
            configureSize(fitted)
            val baseWrap = wrapBalanced(fitted, Int.MAX_VALUE)
            bestWrap = baseWrap
            if (baseWrap != null && baseWrap.midWordSplits > 0) {
                val floorSize = maxOf(cfg.fontSizeMin, (fitted * 0.60f).roundToInt())
                val zeroSplitFloor = maxOf(cfg.fontSizeMin, 14)
                val partialSplitFloor = maxOf(cfg.fontSizeMin, 16)
                var bestSize = fitted
                var bestSplits = baseWrap.midWordSplits
                for (candidate in fitted - 1 downTo floorSize) {
                    configureSize(candidate)
                    val lh = horizontalLineHeight(fill)
                    if (prepared.paragraphs.size * lh > rowRoom) continue
                    val width = wrapWidth(candidate)
                    if (!width.isFinite() || width <= 0f) continue
                    val maxLinesLimit = maxLinesFor(lh)
                    val wrap = wrapBalanced(candidate, maxLinesLimit) ?: continue
                    val improvesToZero = wrap.midWordSplits == 0 && candidate >= zeroSplitFloor
                    val improvesPartial = wrap.midWordSplits < bestSplits && candidate >= partialSplitFloor
                    if (!improvesToZero && !improvesPartial) continue
                    val ls = wrap.lines
                    val maxW = ls.maxOfOrNull { fill.measureText(it) } ?: 0f
                    if (ls.size * lh > rowRoom || maxW > wrapRoom || !fitsInk(ls, includePage = true)) continue
                    if (improvesToZero) {
                        bestSize = candidate
                        bestWrap = wrap
                        break
                    }
                    bestSize = candidate
                    bestSplits = wrap.midWordSplits
                    bestWrap = wrap
                }
                fitted = bestSize
            }
        }
        // Preserve the existing final guard and precise error if neither layout can fit.
        val size = fitted ?: preferred
        configureSize(size)
        val rawLines = bestWrap?.lines
            ?: cachedWrap?.takeIf {
                cachedSize == size && cachedWrapRoom == wrapRoom && cachedPageWrap == pageWrap
            }?.lines
            ?: wrapPreparedMeasured(prepared, wrapWidth(size), measureRange, balanceKorean = true)!!.lines
        val lh = horizontalLineHeight(fill)
        val lines = if (rawLines.size >= 2) {
            tidyWrapPreparedIfBetter(prepared, rawLines, wrapWidth(size), measureRange)?.takeIf { candidate ->
                candidate.size * lh <= rowRoom &&
                    candidate.all { line -> fill.measureText(line) <= wrapRoom } &&
                    fitsInk(candidate, includePage = true)
            } ?: rawLines
        } else {
            rawLines
        }
        val fm = fill.fontMetrics
        val tcx = (x0 + x1) / 2f
        var baseline = (y0 + y1) / 2f - lines.size * lh / 2f + (lh - fm.descent - fm.ascent) / 2f
        for (ln in lines) {
            val tx = tcx - fill.measureText(ln) / 2f
            drawLineInsidePage(canvas, ln, tx, baseline, fill, stroke, cfg.fontBorder, allowed, forbidden, scratch)
            baseline += lh
        }
    }

    private fun horizontalLineHeight(paint: Paint): Float = paint.fontMetrics.let {
        maxOf(paint.textSize * 1.18f, it.descent - it.ascent + it.leading)
    }

    private fun drawCharVertical(
        canvas: Canvas,
        s: String,
        cx: Float,
        cyc: Float,
        fill: Paint,
        stroke: Paint,
        border: Boolean,
        forbidden: InkExclusions = InkExclusions(),
        draw: Boolean = true,
        scratch: RenderScratch = RenderScratch(),
    ): Boolean {
        val w = fill.measureText(s)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val rotate = s.length == 1 && s[0] in ROTATE_CHARS
        if (rotate) { canvas.save(); canvas.rotate(90f, cx, cyc) }
        try {
            if (!draw) {
                return (!border || scratchTextFitsInsidePage(canvas, s, cx - w / 2f, baseline, stroke, forbidden = forbidden, scratch = scratch)) &&
                    scratchTextFitsInsidePage(canvas, s, cx - w / 2f, baseline, fill, forbidden = forbidden, scratch = scratch)
            }
            if (border) scratchDrawTextInsidePage(canvas, s, cx - w / 2f, baseline, stroke, forbidden = forbidden, scratch = scratch)
            scratchDrawTextInsidePage(canvas, s, cx - w / 2f, baseline, fill, forbidden = forbidden, scratch = scratch)
            return true
        } finally {
            if (rotate) canvas.restore()
        }
    }

    private const val REFLOW_TILE_PIXELS = 65_536
    private const val LUM_SCRATCH_PIXELS = 8_192
    private const val STROKE_RATIO = 0.10f  // 描邊寬＝字級×此比例（隨字級縮放）
    private const val MAX_TCY = 4  // 縱中橫一格最多併幾個 ASCII（涵蓋 2 位數年齡、4 位數年份；更長退回逐字避免壓太扁）
    private const val ROTATE_CHARS = "ー－—―‐~〜～…‥（）()「」『』【】〔〕［］｛｝〈〉《》＜＞<>｜|：;"
    // 行頭禁則：不可置於欄/行開頭（收尾標點、小假名）→ 併回前一欄/行（kinsoku）
    private const val NO_START = ",.!?:;%)]}、。，．：；！？”’）〕】｝」』》〉…‥ーゝゞヽヾ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ‼⁉⁇⁈·・％"
    private const val NO_END = "([{‘“（〔【｛「『《〈"
}
