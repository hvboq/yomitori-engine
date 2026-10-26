package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Typeface
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min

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

    fun render(
        page: Bitmap,
        regions: List<TextRegion>,
        cfg: RenderConfig = RenderConfig(),
        tf: Typeface? = null,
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
            val reflow = horizontalReflow(page, regions, cfg)
            val reserved = reflow.map { RectF(it.bounds.left.toFloat(), it.bounds.top.toFloat(), it.bounds.right.toFloat(), it.bounds.bottom.toFloat()) }
            for ((index, region) in regions.withIndex()) {
                if (region.preserveOriginal) continue
                val area = reflow.firstOrNull { index in it.members }
                if (area != null && index != area.members.minOrNull()) continue
                val text = area?.text ?: region.translatedText.ifBlank { region.sourceText }
                if (text.isBlank()) continue
                check(region.x1 - region.x0 >= 8f && region.y1 - region.y0 >= 8f) {
                    "Translation region is too small to render"
                }
                val (fillColor, outlineColor) = textColors(page, region, cfg)
                fill.color = fillColor
                stroke.color = outlineColor
                if (area != null) {
                    val bounds = RectF(area.bounds.left.toFloat(), area.bounds.top.toFloat(), area.bounds.right.toFloat(), area.bounds.bottom.toFloat())
                    drawHorizontal(canvas, bounds.left, bounds.top, bounds.right, bounds.bottom, text, fill, stroke,
                        // The verified band already has a pixel inset; another character-count trim
                        // would needlessly split short Korean words inside a safely widened balloon.
                        cfg.copy(expandW = 1f, expandH = 1f, rowTrim = 0), false, bounds)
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
                    x0 = region.cx - region.boxW / 2f; y0 = region.cy - region.boxH / 2f
                    x1 = region.cx + region.boxW / 2f; y1 = region.cy + region.boxH / 2f
                    canvas.save(); canvas.rotate(region.angle, region.cx, region.cy)
                } else {
                    x0 = region.x0; y0 = region.y0; x1 = region.x1; y1 = region.y1
                }
                if (vertical) drawVertical(canvas, x0, y0, x1, y1, text, fill, stroke, cfg, region.onArt, reserved)
                else drawHorizontal(canvas, x0, y0, x1, y1, text, fill, stroke, cfg, region.onArt, forbidden = reserved)
                if (rotate) canvas.restore()
            }
            checkProtectedPixels(page, out, regions)
            return out
        } catch (error: Throwable) {
            out.recycle()
            throw error
        }
    }

    private fun horizontalReflow(page: Bitmap, regions: List<TextRegion>, cfg: RenderConfig): List<ReflowArea> {
        if (cfg.orientation == TextOrientation.VERTICAL) return emptyList()
        fun bounds(region: TextRegion, expand: Boolean): PixelBounds {
            val padX = if (expand) (region.x1 - region.x0) * maxOf(0f, cfg.expandW - 1f) / 2f else 0f
            val padY = if (expand) (region.y1 - region.y0) * maxOf(0f, cfg.expandH - 1f) / 2f else 0f
            return PixelBounds(floor(region.x0 - padX).toInt(), floor(region.y0 - padY).toInt(),
                ceil(region.x1 + padX).toInt(), ceil(region.y1 + padY).toInt())
        }
        val columns = regions.mapIndexedNotNull { index, region ->
            val text = region.translatedText
            val box = bounds(region, false)
            if (region.preserveOriginal || region.direction != "v" || abs(region.angle) >= 1f ||
                !hasHangul(text) || box.width < 8 || box.bottom - box.top < 8
            ) null else ReflowColumn(index, box, text)
        }
        if (columns.isEmpty()) return emptyList()
        val obstacles = regions.mapIndexed { index, region -> index to bounds(region, !region.preserveOriginal) }.toMap()
        // Reuse one scan buffer; avoid allocating another full-page bitmap/pixel array for reflow.
        val pixels = IntArray(maxOf(page.width, page.height))
        fun plain(count: Int): Boolean = (0 until count).all {
            val p = pixels[it]
            val r = (p ushr 16) and 255
            val g = (p ushr 8) and 255
            val b = p and 255
            (p ushr 24) == 255 && minOf(r, g, b) >= 250 && maxOf(r, g, b) - minOf(r, g, b) <= 3
        }
        return planBubbleReflow(columns, obstacles, page.width, page.height) { box ->
            if (box.width == 1) {
                val height = box.bottom - box.top
                page.getPixels(pixels, 0, 1, box.left, box.top, 1, height)
                plain(height)
            } else {
                (box.top until box.bottom).all { y ->
                    page.getPixels(pixels, 0, box.width, box.left, y, box.width, 1)
                    plain(box.width)
                }
            }
        }
    }

    /** A neighboring translation may expand across a protected caption; never commit such a page. */
    private fun checkProtectedPixels(source: Bitmap, rendered: Bitmap, regions: List<TextRegion>) {
        val bounds = protectedRegionBounds(regions, source.width, source.height)
        val maxWidth = bounds.maxOfOrNull { it.width } ?: return
        val before = IntArray(maxWidth)
        val after = IntArray(maxWidth)
        for (box in bounds) {
            for (y in box.top until box.bottom) {
                source.getPixels(before, 0, box.width, box.left, y, box.width, 1)
                rendered.getPixels(after, 0, box.width, box.left, y, box.width, 1)
                check((0 until box.width).all { before[it] == after[it] }) {
                    "Translation overlaps a region whose original pixels must be preserved"
                }
            }
        }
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
    private fun drawTextInsidePage(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint, allowed: RectF? = null, forbidden: List<RectF> = emptyList()) {
        val bounds = transformedInkBounds(canvas, text, x, baseline, paint)
        if (bounds != null) {
            check(bounds.left >= 0f && bounds.top >= 0f && bounds.right <= canvas.width && bounds.bottom <= canvas.height) {
                "Translation glyphs or outline extend beyond the page; " +
                    "fontSize=${paint.textSize}; paint=${paint.style}; " +
                    "ink=[${bounds.left},${bounds.top},${bounds.right},${bounds.bottom}]; " +
                    "page=[${canvas.width},${canvas.height}]"
            }
            check(allowed == null || allowed.contains(bounds)) {
                "Translation glyphs or outline extend beyond the verified clear background"
            }
            check(forbidden.none { RectF.intersects(it, bounds) }) {
                "Translation glyphs or outline overlap another reflow area"
            }
        }
        canvas.drawText(text, x, baseline, paint)
    }

    private fun transformedInkBounds(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint): RectF? {
        val ink = textInkPath(text, x, baseline, paint)
        if (ink.isEmpty) return null
        @Suppress("DEPRECATION")
        val transform = canvas.matrix
        ink.transform(transform)
        return RectF().also { ink.computeBounds(it, true) }
    }

    /** Use exactly the final draw guard's ink, transforms and constraints while selecting a size. */
    private fun textFitsInsidePage(canvas: Canvas, text: String, x: Float, baseline: Float, paint: Paint, allowed: RectF? = null, forbidden: List<RectF> = emptyList()): Boolean {
        val bounds = transformedInkBounds(canvas, text, x, baseline, paint) ?: return true
        return bounds.left >= 0f && bounds.top >= 0f && bounds.right <= canvas.width && bounds.bottom <= canvas.height &&
            (allowed == null || allowed.contains(bounds)) && forbidden.none { RectF.intersects(it, bounds) }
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
    private fun textColors(page: Bitmap, r: TextRegion, cfg: RenderConfig): Pair<Int, Int> {
        if (cfg.colorMode == "mono") return Color.BLACK to Color.WHITE
        // 壓在畫面上(lama 重建的 busy 背景)：一律黑字+粗白邊。白邊把字框出來，任何雜亂背景都讀得到（對齊 m-i-t 做法）。
        if (r.onArt) return Color.BLACK to Color.WHITE
        val lum = bgLuminance(page, r.x0, r.y0, r.x1, r.y1)
        return if (lum < cfg.bgDark) Color.WHITE to Color.BLACK else Color.BLACK to Color.WHITE
    }

    /** 去字後背景在文字框內的平均亮度（Rec.601）。 */
    private fun bgLuminance(page: Bitmap, rx0: Float, ry0: Float, rx1: Float, ry1: Float): Float {
        val w = page.width
        val h = page.height
        val x0 = rx0.toInt().coerceIn(0, w - 1)
        val y0 = ry0.toInt().coerceIn(0, h - 1)
        val x1 = rx1.toInt().coerceIn(x0 + 1, w)
        val y1 = ry1.toInt().coerceIn(y0 + 1, h)
        val bw = x1 - x0
        val bh = y1 - y0
        val px = IntArray(bw * bh)
        AnalysisRgb.readWhitePixels(page, px, 0, bw, x0, y0, bw, bh)
        var sum = 0.0
        for (p in px) {
            sum += 0.299 * ((p shr 16) and 0xFF) + 0.587 * ((p shr 8) and 0xFF) + 0.114 * (p and 0xFF)
        }
        return (sum / px.size).toFloat()
    }

    /** 直排：欄右→左、格上→下、向上對齊；大小填滿放大後的文字框、每欄少 colTrim 格。每格＝1 字或 1 個縱中橫短串。 */
    private fun drawVertical(canvas: Canvas, x0: Float, y0: Float, x1: Float, y1: Float, text: String, fill: Paint, stroke: Paint, cfg: RenderConfig, onArt: Boolean = false, forbidden: List<RectF> = emptyList()) {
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
                        drawTateChuYoko(canvas, cell, cx, cy + lh / 2f, cw, fill, stroke, cfg.fontBorder, forbidden, draw)
                    } else {
                        drawCharVertical(canvas, cell, cx, cy + lh / 2f, fill, stroke, cfg.fontBorder, forbidden, draw)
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

    /** 直排切欄＋行頭禁則：禁則字（單字標點）不置於欄頭、併回前一欄（最多 +2，避免暴衝）。 */
    private fun splitColumnsV(cells: List<String>, cpc: Int): List<List<String>> {
        val cols = ArrayList<List<String>>()
        var i = 0
        val n = cells.size
        while (i < n) {
            var end = minOf(i + cpc, n)
            var ext = 0
            while (end < n && cells[end].length == 1 && cells[end][0] in NO_START && ext < 2) { end++; ext++ }
            cols.add(cells.subList(i, end).toList())
            i = end
        }
        return cols
    }

    /** 縱中橫：把短 ASCII 串在一個直排格內水平並排、置中於欄心；超出格寬只橫向壓縮（高度不變、與鄰字視覺一致）。 */
    private fun drawTateChuYoko(canvas: Canvas, group: String, cx: Float, cyc: Float, cellW: Float, fill: Paint, stroke: Paint, border: Boolean, forbidden: List<RectF> = emptyList(), draw: Boolean = true): Boolean {
        val w = fill.measureText(group)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val target = cellW * 0.92f
        val scaleX = if (w > target) target / w else 1f
        canvas.save()
        try {
            if (scaleX != 1f) canvas.scale(scaleX, 1f, cx, baseline)
            val tx = cx - w / 2f
            if (!draw) return (!border || textFitsInsidePage(canvas, group, tx, baseline, stroke, forbidden = forbidden)) &&
                textFitsInsidePage(canvas, group, tx, baseline, fill, forbidden = forbidden)
            if (border) drawTextInsidePage(canvas, group, tx, baseline, stroke, forbidden = forbidden)
            drawTextInsidePage(canvas, group, tx, baseline, fill, forbidden = forbidden)
            return true
        } finally {
            canvas.restore()
        }
    }

    /** 橫排：列上→下、字左→右、向上對齊；大小填滿放大後的文字框。 */
    private fun drawHorizontal(canvas: Canvas, x0: Float, y0: Float, x1: Float, y1: Float, text: String, fill: Paint, stroke: Paint, cfg: RenderConfig, onArt: Boolean = false, allowed: RectF? = null, forbidden: List<RectF> = emptyList()) {
        val bw = (x1 - x0) * cfg.expandW
        val rowRoom = (y1 - y0) * cfg.expandH
        var wrapRoom = bw
        var pageWrap = false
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
        fun fitsInk(lines: List<String>, includePage: Boolean): Boolean {
            if (allowed == null && !includePage) return true
            val lh = horizontalLineHeight(fill)
            val fm = fill.fontMetrics
            var baseline = (y0 + y1) / 2f - lines.size * lh / 2f + (lh - fm.descent - fm.ascent) / 2f
            for (line in lines) {
                val tx = (x0 + x1) / 2f - fill.measureText(line) / 2f
                for (paint in if (cfg.fontBorder) listOf(fill, stroke) else listOf(fill)) {
                    if (includePage) {
                        if (!textFitsInsidePage(canvas, line, tx, baseline, paint, allowed, forbidden)) return false
                        continue
                    }
                    val ink = textInkPath(line, tx, baseline, paint)
                    if (!ink.isEmpty) {
                        val bounds = RectF()
                        ink.computeBounds(bounds, true)
                        if (allowed != null && !allowed.contains(bounds)) return false
                    }
                }
                baseline += lh
            }
            return true
        }
        fun fitsLayout(s: Int, includePage: Boolean): Boolean {
            configureSize(s)
            val width = wrapWidth(s)
            if (pageWrap && (!width.isFinite() || width <= 0f)) return false
            val ls = wrapTranslation(text, width, fill::measureText)
            val maxW = ls.maxOfOrNull { fill.measureText(it) } ?: 0f
            return ls.size * horizontalLineHeight(fill) <= rowRoom && maxW <= wrapRoom && fitsInk(ls, includePage)
        }
        val preferred = fittingFontSize(cfg.fontSizeMin, min(rowRoom.toInt(), cfg.fontSizeMax), cfg.fontScale) { fitsLayout(it, includePage = false) }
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
        // Preserve the existing final guard and precise error if neither layout can fit.
        val size = fitted ?: preferred
        configureSize(size)
        val lines = wrapTranslation(text, wrapWidth(size), fill::measureText)
        val lh = horizontalLineHeight(fill)
        val fm = fill.fontMetrics
        val tcx = (x0 + x1) / 2f
        var baseline = (y0 + y1) / 2f - lines.size * lh / 2f + (lh - fm.descent - fm.ascent) / 2f
        for (ln in lines) {
            val tx = tcx - fill.measureText(ln) / 2f
            if (cfg.fontBorder) drawTextInsidePage(canvas, ln, tx, baseline, stroke, allowed, forbidden)
            drawTextInsidePage(canvas, ln, tx, baseline, fill, allowed, forbidden)
            baseline += lh
        }
    }

    private fun horizontalLineHeight(paint: Paint): Float = paint.fontMetrics.let {
        maxOf(paint.textSize * 1.18f, it.descent - it.ascent + it.leading)
    }

    private fun drawCharVertical(canvas: Canvas, s: String, cx: Float, cyc: Float, fill: Paint, stroke: Paint, border: Boolean, forbidden: List<RectF> = emptyList(), draw: Boolean = true): Boolean {
        val w = fill.measureText(s)
        val fm = fill.fontMetrics
        val baseline = cyc - (fm.ascent + fm.descent) / 2f
        val rotate = s.length == 1 && s[0] in ROTATE_CHARS
        if (rotate) { canvas.save(); canvas.rotate(90f, cx, cyc) }
        try {
            if (!draw) return (!border || textFitsInsidePage(canvas, s, cx - w / 2f, baseline, stroke, forbidden = forbidden)) &&
                textFitsInsidePage(canvas, s, cx - w / 2f, baseline, fill, forbidden = forbidden)
            if (border) drawTextInsidePage(canvas, s, cx - w / 2f, baseline, stroke, forbidden = forbidden)
            drawTextInsidePage(canvas, s, cx - w / 2f, baseline, fill, forbidden = forbidden)
            return true
        } finally {
            if (rotate) canvas.restore()
        }
    }

    private const val STROKE_RATIO = 0.10f  // 描邊寬＝字級×此比例（隨字級縮放）
    private const val MAX_TCY = 4  // 縱中橫一格最多併幾個 ASCII（涵蓋 2 位數年齡、4 位數年份；更長退回逐字避免壓太扁）
    private const val ROTATE_CHARS = "ー－—―‐~〜～…‥（）()「」『』【】〔〕［］｛｝〈〉《》＜＞<>｜|：;"
    // 行頭禁則：不可置於欄/行開頭（收尾標點、小假名）→ 併回前一欄/行（kinsoku）
    private const val NO_START = "、。，．：；！？”’）〕】｝」』》〉…‥ーゝゞヽヾ々ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ"
}
