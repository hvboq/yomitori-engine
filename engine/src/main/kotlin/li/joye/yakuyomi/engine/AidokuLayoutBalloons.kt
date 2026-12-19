package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt

/** Balloon filling, widening, spilling, confining, and art-avoidance passes for S9 ([AidokuLayout]). */
internal object AidokuLayoutBalloons {
    fun balloonSpan(balloon: AidokuRect, height: Double, margin: Double): Double {
        val t = min(1.0, (height + 2.0 * margin) / max(balloon.height, 1.0))
        return max(0.0, balloon.width * (1.0 - t.pow(AidokuLayout.BALLOON_ROUNDNESS)).pow(1.0 / AidokuLayout.BALLOON_ROUNDNESS) - 2.0 * margin)
    }

    fun insideEllipse(frame: AidokuRect, balloon: AidokuRect, margin: Double): Boolean {
        val a = balloon.width * 0.5 - margin
        val b = balloon.height * 0.5 - margin
        if (a <= 0.0 || b <= 0.0) return false
        val xs = doubleArrayOf(frame.minX, frame.maxX)
        val ys = doubleArrayOf(frame.minY, frame.maxY)
        for (x in xs) {
            for (y in ys) {
                val lhs = (abs(x - balloon.midX) / a).pow(AidokuLayout.BALLOON_ROUNDNESS) +
                    (abs(y - balloon.midY) / b).pow(AidokuLayout.BALLOON_ROUNDNESS)
                if (lhs > 1.0001) return false
            }
        }
        return true
    }

    fun keepsClear(frame: AidokuRect, was: AidokuRect, others: List<AidokuRect>, clearance: Double): Boolean {
        fun near(a: AidokuRect, b: AidokuRect): Double? =
            if (min(a.maxY, b.maxY) > max(a.minY, b.minY)) max(b.minX - a.maxX, a.minX - b.maxX) else null
        return others.all { other ->
            val after = near(frame, other) ?: return@all true
            after >= min(clearance, near(was, other) ?: clearance) - 0.5
        }
    }

    private fun balloonKey(r: AidokuRect): String = "${r.minX},${r.minY},${r.width},${r.height}"

    fun fillBalloons(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
        keep: Set<Int> = emptySet(),
    ) {
        val counts = HashMap<String, Int>()
        for (i in placed.indices) {
            val det = blocks[i].detectedBalloon ?: continue
            val k = balloonKey(det)
            counts[k] = (counts[k] ?: 0) + 1
        }
        for (index in placed.indices) {
            if (index in keep) continue
            val cur = placed[index]
            val size = cur.fontPixels
            val det = blocks[index].detectedBalloon ?: continue
            val balloon = det.intersectOrEmpty(page)
            if (balloon.isEmpty || cur.vertical || cur.angle != null || cur.lines.size < 2 || (counts[balloonKey(det)] ?: 0) > 1) {
                continue
            }
            val stroke = ctx.strokeWidth(blocks[index], size)
            val margin = AidokuLayout.BALLOON_MARGIN * size
            var bestFit: AidokuLayoutFit? = null
            var bestFrame: AidokuRect? = null
            var width = min(balloon.width - 2.0 * margin, max(cur.frame.width, AidokuLayout.ROW_LINE_CAP * size))
            while (width > cur.frame.width * 0.5) {
                val fit = AidokuLayout.horizontalFit(ctx, texts[index], size, width - 2.0 * stroke)
                width -= size * 0.25
                val w = fit.width + 2.0 * stroke
                val h = fit.height + 2.0 * stroke
                if (fit.split || h > balloon.height - 2.0 * margin || w > balloonSpan(balloon, h, margin)) continue
                val prev = bestFit
                if (prev != null && fit.lines.size > prev.lines.size) break
                bestFit = fit
                bestFrame = AidokuRect.fromXYWH(balloon.midX - w * 0.5, balloon.midY - h * 0.5, w, h)
            }
            val fit = bestFit ?: continue
            val frame = bestFrame ?: continue
            if (fit.lines.size >= cur.lines.size || !page.containsRect(frame.insetByOrNull(0.5, 0.5))) continue
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            if (AidokuLayout.intersectsAny(frame, others) || !keepsClear(frame, cur.bounds, others, AidokuLayout.SIDE_GAP * size)) continue
            placed[index] = cur.copy(frame = frame, lines = fit.lines)
        }
    }

    fun spreadRows(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
    ) {
        val upright = placed.indices.filter { !placed[it].vertical && placed[it].angle == null && placed[it].lines.isNotEmpty() }
        val parent = IntArray(placed.size) { it }
        fun root(x: Int): Int {
            var r = x
            while (parent[r] != r) r = parent[r]
            return r
        }
        for (a in upright) {
            for (b in upright) {
                if (b <= a || blocks[a].panel != blocks[b].panel) continue
                val one = placed[a].frame
                val two = placed[b].frame
                if (min(one.maxY, two.maxY) - max(one.minY, two.minY) > 0.5 * min(one.height, two.height)) {
                    parent[root(a)] = root(b)
                }
            }
        }
        for (group in upright.groupBy { root(it) }.values) {
            val row = group.sortedBy { placed[it].frame.minX }
            if (row.size < 2 || row.none { placed[it].lines.size >= 2 }) continue
            if ((0 until row.size - 1).any { placed[row[it]].frame.maxX > placed[row[it + 1]].frame.minX + 0.5 }) continue
            val clearance = AidokuLayout.SIDE_GAP * row.maxOf { placed[it].fontPixels }
            val band = row.map { placed[it].frame }.reduce { a, b -> a.union(b) }
            val rest = placed.indices.filter { it !in row }
            val panel = (blocks[row[0]].panel ?: page).intersectOrEmpty(page)
            var left = panel.minX
            var right = panel.maxX
            var blocked = false
            val rawObs = rest.map { placed[it].bounds } + rest.map { blocks[it].bounds } +
                rest.mapNotNull { blocks[it].detectedBalloon } + ctx.fixedObstacles
            for (o in rawObs) {
                val padded = o.insetBy(-clearance, 0.0)
                if (min(padded.maxY, band.maxY) <= max(padded.minY, band.minY)) continue
                when {
                    padded.maxX <= band.minX -> left = max(left, padded.maxX)
                    padded.minX >= band.maxX -> right = min(right, padded.minX)
                    row.any { blocks[it].detectedBalloon == null } -> blocked = true
                }
            }
            if (blocked) continue
            fun room(i: Int, height: Double): Pair<Double, Double> {
                val idx = row[i]
                val f = placed[idx].frame
                val det = blocks[idx].detectedBalloon
                if (det == null) {
                    val edge = AidokuLayoutAlign.inner(page, blocks[idx].bounds, placed[idx].fontPixels)
                    return min(max(left, edge.minX), f.minX) to max(min(right, edge.maxX), f.maxX)
                }
                val half = balloonSpan(det, height, AidokuLayout.BALLOON_MARGIN * placed[idx].fontPixels) * 0.5
                return min(det.midX - half, f.minX) to max(det.midX + half, f.maxX)
            }
            fun aim(i: Int): Double = blocks[row[i]].detectedBalloon?.midX ?: placed[row[i]].frame.midX
            fun bounds(widths: DoubleArray, heights: DoubleArray): Pair<DoubleArray, DoubleArray>? {
                val low = DoubleArray(row.size)
                val high = DoubleArray(row.size)
                for (i in row.indices) {
                    val r = room(i, heights[i])
                    low[i] = r.first
                    high[i] = r.second - widths[i]
                }
                for (i in 1 until row.size) low[i] = max(low[i], low[i - 1] + widths[i - 1] + clearance)
                for (i in row.size - 2 downTo 0) high[i] = min(high[i], high[i + 1] - widths[i] - clearance)
                return if (row.indices.all { low[it] <= high[it] + 0.01 }) low to high else null
            }
            data class Option(val width: Double, val height: Double, val lines: List<String>)
            val options = row.map { idx ->
                val cur = placed[idx]
                val size = cur.fontPixels
                val stroke = ctx.strokeWidth(blocks[idx], size)
                val allowSplit = cur.frame.height >= AidokuLayout.SPLIT_COLUMN * size &&
                    AidokuLayout.horizontalFit(ctx, texts[idx], size, cur.frame.width - 2.0 * stroke).split
                val found = ArrayList<Option>()
                val passes = if (allowSplit) booleanArrayOf(false, true) else booleanArrayOf(false)
                for (split in passes) {
                    var width = found.lastOrNull()?.width ?: cur.frame.width
                    while (width + size * 0.25 <= max(cur.frame.width, AidokuLayout.ROW_LINE_CAP * size)) {
                        val last = found.lastOrNull() ?: Option(cur.frame.width, cur.frame.height, cur.lines)
                        if (last.lines.size <= 1) break
                        width += size * 0.25
                        val fit = AidokuLayout.horizontalFit(ctx, texts[idx], size, width - 2.0 * stroke)
                        val h = fit.height + 2.0 * stroke
                        if ((!split && fit.split) || fit.lines.size >= last.lines.size || h >= last.height - 0.5) continue
                        found.add(Option(max(last.width, fit.width + 2.0 * stroke), h, fit.lines))
                    }
                }
                found
            }
            val choice = IntArray(row.size) { -1 }
            val widths = DoubleArray(row.size) { placed[row[it]].frame.width }
            val heights = DoubleArray(row.size) { placed[row[it]].frame.height }
            if (bounds(widths, heights) == null) continue
            while (true) {
                val next = row.indices.sortedByDescending { heights[it] }.firstOrNull { m ->
                    if (choice[m] + 1 >= options[m].size) return@firstOrNull false
                    val w = widths.copyOf()
                    val h = heights.copyOf()
                    val opt = options[m][choice[m] + 1]
                    w[m] = opt.width
                    h[m] = opt.height
                    bounds(w, h) != null
                } ?: break
                choice[next]++
                widths[next] = options[next][choice[next]].width
                heights[next] = options[next][choice[next]].height
            }
            if (choice.none { it >= 0 }) continue
            val (low, high) = bounds(widths, heights) ?: continue
            val trial = placed.toMutableList()
            var end = Double.NEGATIVE_INFINITY
            for (i in row.indices) {
                val idx = row[i]
                val x = min(max(aim(i) - widths[i] * 0.5, max(low[i], end + if (i > 0) clearance else 0.0)), high[i])
                val lines = if (choice[i] >= 0) options[i][choice[i]].lines else trial[idx].lines
                trial[idx] = trial[idx].copy(frame = AidokuRect.fromXYWH(x, placed[idx].frame.minY, widths[i], heights[i]), lines = lines)
                end = x + widths[i]
            }
            if (row.all { blocks[it].detectedBalloon == null && blocks[it].role == AidokuRole.NARRATION && blocks[it].vertical && blocks[it].lines.size == 1 }) {
                val span = row.map { trial[it].frame }.reduce { a, b -> a.union(b) }
                var shift = band.midX - span.midX
                for (i in row.indices) {
                    val idx = row[i]
                    shift = min(max(shift, low[i] - trial[idx].frame.minX), high[i] - trial[idx].frame.minX)
                }
                if (row.indices.all { i ->
                        val x = trial[row[i]].frame.minX + shift
                        x >= low[i] - 0.01 && x <= high[i] + 0.01
                    }
                ) {
                    for (idx in row) trial[idx] = trial[idx].copy(frame = trial[idx].frame.offsetBy(shift, 0.0))
                }
            }
            val restBounds = ctx.withFixed(rest.map { placed[it].bounds })
            if (row.all { page.containsRect(trial[it].frame.insetByOrNull(0.5, 0.5)) && keepsClear(trial[it].bounds, placed[it].bounds, restBounds, clearance) }) {
                for (i in placed.indices) placed[i] = trial[i]
            }
        }
    }

    fun centreInBalloons(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
        keep: Set<Int> = emptySet(),
    ) {
        val groups = placed.indices
            .filter { blocks[it].detectedBalloon != null && placed[it].angle == null && it !in keep }
            .groupBy { balloonKey(blocks[it].detectedBalloon!!) }
        for (members in groups.values.sortedBy { it[0] }) {
            val det = blocks[members[0]].detectedBalloon ?: continue
            val balloon = det.intersectOrEmpty(page)
            if (balloon.isEmpty) continue
            val union = members.map { placed[it].frame }.reduce { a, b -> a.union(b) }
            if (union.height > balloon.height) continue
            val dy = balloon.midY - union.midY
            val dx = if (union.width <= balloon.width && members.all { !placed[it].vertical }) balloon.midX - union.midX else 0.0
            val others = ctx.withFixed(placed.indices.filter { it !in members }.map { placed[it].bounds })
            for ((sx, sy) in listOf(dx to dy, 0.0 to dy)) {
                if (abs(sx) <= 0.5 && abs(sy) <= 0.5) continue
                val moved = members.map { placed[it].frame.offsetBy(sx, sy) }
                if (moved.all { page.containsRect(it.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(it, others) }) {
                    for (k in members.indices) placed[members[k]] = placed[members[k]].copy(frame = moved[k])
                    break
                }
            }
        }
    }

    fun widen(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
        sources: DoubleArray,
        late: Boolean = false,
        rewrapped: Set<Int> = emptySet(),
    ) {
        for (index in placed.indices) {
            val block = blocks[index]
            val cur = placed[index]
            if (block.balloon == null || cur.vertical || cur.angle != null || cur.lines.size < 2) continue
            if (late && (block.detectedBalloon != null || cur.frame.width >= 3.0 * cur.fontPixels)) continue
            val minLines = if (block.detectedBalloon == null && !block.vertical) min(block.lines.size, cur.lines.size) else 0
            val saved = cur
            fun maybeRestore() {
                if (placed[index].lines.size < minLines) placed[index] = saved
            }
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            val em = cur.fontPixels
            fun stacks(frame: AidokuRect): Boolean {
                if (block.detectedBalloon != null) return false
                return placed.indices.any { o ->
                    if (o == index) return@any false
                    val near = placed[o].bounds
                    val them = blocks[o].bounds
                    val shared = min(near.maxX, frame.maxX) - max(near.minX, frame.minX)
                    val later = blocks[o].readingOrder > block.readingOrder
                    val over = if (later) abs(frame.minY - near.maxY) < em else abs(near.minY - frame.maxY) < em
                    val acrossCur = min(near.maxX, cur.bounds.maxX) > max(near.minX, cur.bounds.minX)
                    val acrossThem = min(them.maxX, block.bounds.maxX) > max(them.minX, block.bounds.minX)
                    shared >= em && shared < min(near.width, frame.width) * 0.5 && !acrossCur && !acrossThem && over
                }
            }
            fun crowds(frame: AidokuRect) = AidokuLayout.intersectsAny(frame, others) || stacks(frame)
            fun holds(frame: AidokuRect) = block.detectedBalloon?.let { insideEllipse(frame, it, -AidokuLayout.BALLOON_OVERFLOW * em) } ?: true
            val stacked = others.filter {
                (it.maxY <= cur.frame.minY + 0.5 || cur.frame.maxY <= it.minY + 0.5) &&
                    min(it.maxX, cur.frame.maxX) > max(it.minX, cur.frame.minX)
            }
            fun anchored(w: Double): Double = when {
                stacked.any { abs(it.minX - cur.frame.minX) < 2.0 } -> cur.frame.minX
                stacked.any { abs(it.maxX - cur.frame.maxX) < 2.0 } -> cur.frame.maxX - w
                else -> cur.frame.midX - w * 0.5
            }
            val lettering = AidokuLayout.targetBox(ctx, block, page, sources[index], emptyList())
            var box = lettering
            if (block.detectedBalloon == null) {
                val reach = AidokuLayout.OUTSIDE_REACH * sources[index]
                val blocked = others + blocks.indices.filter { it != index }.flatMap { o ->
                    val list = ArrayList<AidokuRect>(2)
                    list.add(blocks[o].bounds)
                    blocks[o].detectedBalloon?.let(list::add)
                    list
                }
                val wide = lettering.insetBy(-reach, 0.0)
                    .intersectOrEmpty(block.panel?.union(lettering) ?: page)
                    .intersectOrEmpty(AidokuLayoutAlign.inner(page, block.bounds, em).union(lettering))
                box = AidokuLayout.clipExpansion(lettering, wide, blocked)
                val most = cur.frame.width * AidokuLayout.OUTSIDE_GROWTH
                if (box.width > most) {
                    val x = min(max(cur.frame.midX - most * 0.5, box.minX), box.maxX - most)
                    box = AidokuRect.fromXYWH(x, box.minY, most, box.height)
                }
            }
            if (cur.lines.all { !it.contains(' ') }) {
                val gap = AidokuLayout.SIDE_GAP * em
                val blocked = others.map { it.insetBy(-gap, 0.0) } + blocks.indices.filter { it != index }.flatMap { o ->
                    val list = ArrayList<AidokuRect>(2)
                    list.add(blocks[o].bounds)
                    val db = blocks[o].detectedBalloon
                    if (db != null && db != block.detectedBalloon) list.add(db)
                    list
                }
                val wide = box.insetBy(-AidokuLayout.ONE_WORD_REACH * sources[index], 0.0)
                    .intersectOrEmpty(block.panel?.union(box) ?: page).intersectOrEmpty(page)
                box = AidokuLayout.clipExpansion(box, wide, blocked)
            }
            fun clearSpot(frame: AidokuRect): AidokuRect? {
                if (!crowds(frame)) return frame
                val gap = AidokuLayout.SIDE_GAP * em
                val xs = others.filter { min(it.maxY, frame.maxY) > max(it.minY, frame.minY) }
                    .flatMap { listOf(it.maxX + gap, it.minX - gap - frame.width, it.maxX, it.minX - frame.width) }
                return xs.map { min(max(it, box.minX), box.maxX - frame.width) }
                    .map { AidokuRect.fromXYWH(it, frame.minY, frame.width, frame.height) }
                    .filter { !crowds(it) && box.insetBy(-1.0, -1.0).containsRect(it) }
                    .minByOrNull { abs(it.minX - frame.minX) }
            }
            val stroke = ctx.strokeWidth(block, em)
            if (!late && block.lines.size == 1) {
                val line = AidokuLayout.horizontalFit(ctx, texts[index], em, Double.MAX_VALUE)
                val w = line.width + 2.0 * stroke
                val h = line.height + 2.0 * stroke
                if (line.lines.size == 1 && w <= box.width && h <= box.height) {
                    val x = min(max(anchored(w), box.minX), box.maxX - w)
                    val shared = others.any { abs(it.minY - cur.bounds.minY) < 0.5 }
                    val y = min(max(if (shared) cur.frame.minY else cur.frame.midY - h * 0.5, box.minY), box.maxY - h)
                    val f = clearSpot(AidokuRect.fromXYWH(x, y, w, h))
                    if (f != null && holds(f)) {
                        placed[index] = cur.copy(frame = f, lines = line.lines)
                        maybeRestore()
                        continue
                    }
                }
            }
            val rows = block.rows
            fun span(cy: Double): Pair<AidokuLayoutFit, Double>? =
                rows?.let { AidokuLayout.spanFit(texts[index], em, it, cy, stroke, whole = true) }
            var spanned = span(cur.frame.midY)
            if (spanned != null) {
                val keptCy = cur.frame.minY + stroke + spanned.first.height * 0.5
                val again = span(keptCy)
                if (again != null && again.first.lines.size == spanned.first.lines.size &&
                    abs(again.second - stroke - cur.frame.minY) < 0.5
                ) {
                    spanned = again
                }
            }
            val onLine = placed.indices.any { it != index && abs(placed[it].frame.minY - cur.frame.minY) < 0.5 && !placed[it].vertical }
            if (!late && rows != null && spanned != null && spanned.first.lines.size < cur.lines.size &&
                (!onLine || block.detectedBalloon != null || abs(spanned.second - stroke - cur.frame.minY) < 2.0 * em)
            ) {
                var frame = AidokuRect.fromXYWH(
                    rows.centre - spanned.first.width * 0.5 - stroke,
                    spanned.second - stroke,
                    spanned.first.width + 2.0 * stroke,
                    spanned.first.height + 2.0 * stroke,
                )
                if (onLine && block.detectedBalloon == null && abs(frame.minY - cur.frame.minY) >= 0.5) {
                    val level = AidokuRect.fromXYWH(frame.minX, cur.frame.minY, frame.width, frame.height)
                    if (page.containsRect(level.insetByOrNull(0.5, 0.5)) && !crowds(level) && holds(level)) frame = level
                }
                if (page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !crowds(frame) && holds(frame)) {
                    placed[index] = cur.copy(frame = frame, lines = spanned.first.lines)
                    maybeRestore()
                    continue
                }
            }
            val full = AidokuLayout.horizontalFit(ctx, texts[index], em, max(1.0, box.width - 2.0 * stroke))
            if (full.split || !AidokuLayout.fits(full, box.width - 2.0 * stroke, box.height - 2.0 * stroke)) continue
            val wideFit = AidokuLayout.compact(ctx, full, texts[index], box, stroke, block.bounds.height, wide = true)
            if (wideFit.lines.size >= cur.lines.size) continue
            val w = wideFit.width + 2.0 * stroke
            val h = wideFit.height + 2.0 * stroke
            val start = AidokuRect.fromXYWH(min(max(anchored(w), box.minX), box.maxX - w), cur.frame.minY, w, h)
            val alone = others.none { min(it.maxY, cur.frame.maxY) > max(it.minY, cur.frame.minY) }
            val edges = AidokuLayoutAlign.inner(page, block.bounds, em).insetBy(-0.5, -0.5)
            fun onPage(f: AidokuRect) = block.detectedBalloon != null || !alone || edges.containsRect(f) || !edges.containsRect(cur.frame)
            if (!late) {
                val f = clearSpot(start)
                if (f != null && box.insetBy(-1.0, -1.0).containsRect(f) && holds(f) && onPage(f)) {
                    placed[index] = cur.copy(frame = f, lines = wideFit.lines)
                    maybeRestore()
                    continue
                }
            }
            if (!late && block.detectedBalloon == null && rewrapped.any { it != index && placed[it].frame.intersects(start) }) {
                val gap = AidokuLayout.SIDE_GAP * em
                var left = box.minX
                var right = box.maxX
                for (o in others) {
                    if (o.maxY > cur.frame.minY && o.minY < box.maxY) {
                        if (o.midX < cur.frame.midX) left = max(left, o.maxX + gap) else right = min(right, o.minX - gap)
                    }
                }
                if (right - left > cur.frame.width) {
                    val fit = AidokuLayout.horizontalFit(ctx, texts[index], em, right - left - 2.0 * stroke)
                    val fw = fit.width + 2.0 * stroke
                    val fh = fit.height + 2.0 * stroke
                    val f = AidokuRect.fromXYWH(min(max(anchored(fw), left), right - fw), cur.frame.minY, fw, fh)
                    if (fit.lines.size < cur.lines.size && !fit.split && fw <= right - left &&
                        box.insetBy(-1.0, -1.0).containsRect(f) && !crowds(f) && holds(f) && onPage(f)
                    ) {
                        placed[index] = cur.copy(frame = f, lines = fit.lines)
                        maybeRestore()
                        continue
                    }
                }
            }
            if (block.detectedBalloon != null) continue
            fun pushes(other: Int, push: Double, frame: AidokuRect): Boolean {
                val moved = placed[other].frame.offsetBy(push, 0.0)
                val rest = ctx.withFixed(placed.indices.filter { it != index && it != other }.map { placed[it].bounds })
                if (!AidokuLayoutAlign.inner(page, blocks[other].bounds, placed[other].fontPixels).containsRect(moved) ||
                    AidokuLayout.intersectsAny(moved, rest + frame) || AidokuLayout.intersectsAny(frame, rest)
                ) {
                    return false
                }
                val prev = placed[other]
                placed[other] = prev.copy(frame = moved)
                if (stacks(frame)) {
                    placed[other] = prev
                    return false
                }
                return true
            }
            val spots = if (late) emptyList() else (listOf(start.minX) + others.filter { min(it.maxY, start.maxY) > max(it.minY, start.minY) }
                .flatMap { listOf(it.maxX, it.minX - w) })
                .map { AidokuRect.fromXYWH(min(max(it, box.minX), box.maxX - w), start.minY, w, h) }
            for (frame in spots.sortedBy { abs(it.minX - start.minX) }) {
                if (!box.insetBy(-1.0, -1.0).containsRect(frame) || !holds(frame) || AidokuLayout.intersectsAny(frame, others)) continue
                val blocking = placed.indices.filter { o ->
                    o != index && blocks[o].detectedBalloon == null && !placed[o].vertical && placed[o].angle == null &&
                        min(placed[o].bounds.maxX, frame.maxX) - max(placed[o].bounds.minX, frame.minX) >= em &&
                        min(placed[o].bounds.maxY, frame.maxY + em) > max(placed[o].bounds.minY, frame.minY - em)
                }
                if (blocking.size != 1) continue
                val other = blocking[0]
                val near = placed[other].bounds
                val push = if (near.midX >= frame.midX) frame.maxX - em + 1.0 - near.minX else -(near.maxX - (frame.minX + em - 1.0))
                if (abs(push) <= em && pushes(other, push, frame)) {
                    placed[index] = cur.copy(frame = frame, lines = wideFit.lines)
                    break
                }
            }
            if (!late) {
                maybeRestore()
                continue
            }
            val gap = AidokuLayout.SIDE_GAP * em
            val wraps = ArrayList<AidokuLayoutFit>()
            var limit = wideFit.width
            while (limit > em) {
                val fit = AidokuLayout.horizontalFit(ctx, texts[index], em, limit)
                if (fit.split || fit.lines.size >= cur.lines.size) break
                if (wraps.lastOrNull()?.lines != fit.lines) wraps.add(fit)
                limit = fit.width - 0.25 * em
            }
            search@ for (fit in wraps) {
                val fw = fit.width + 2.0 * stroke
                val fh = fit.height + 2.0 * stroke
                val first = min(max(anchored(fw), box.minX), box.maxX - fw)
                val cands = listOf(first, box.minX, box.maxX - fw)
                    .map { AidokuRect.fromXYWH(it, cur.frame.minY, fw, fh) }
                    .sortedBy { abs(it.midX - cur.frame.midX) }
                for (frame in cands) {
                    if (!box.insetBy(-1.0, -1.0).containsRect(frame) || !holds(frame) || !onPage(frame)) continue
                    val padded = frame.insetBy(-gap, 0.0)
                    if (ctx.fixedObstacles.any { it.intersects(padded) }) continue
                    val hit = placed.indices.filter { it != index && placed[it].bounds.intersects(padded) }
                    if (hit.size != 1) continue
                    val other = hit[0]
                    if (blocks[other].detectedBalloon != null || placed[other].vertical || placed[other].angle != null) continue
                    val near = placed[other].bounds
                    val push = if (near.midX >= frame.midX) frame.maxX + gap - near.minX else -(near.maxX + gap - frame.minX)
                    if (abs(push) <= em && pushes(other, push, frame)) {
                        placed[index] = cur.copy(frame = frame, lines = fit.lines)
                        break@search
                    }
                }
            }
            maybeRestore()
        }
    }

    fun spill(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        plan: AidokuCohort.Plan,
        page: AidokuRect,
        obstacles: (Int) -> List<AidokuRect>,
        balloons: (Int) -> List<AidokuRect>,
    ) {
        val inFamily = plan.cohorts.flatten().toHashSet()
        val groups = plan.cohorts + blocks.indices.filter { it !in inFamily }.map { listOf(it) }
        val baseAligned = AidokuLayoutAlign.alignedPairs(ctx, placed, blocks, plan, page)
        for (group in groups) {
            if (group.none { blocks[it].detectedBalloon != null && blocks[it].balloon != null }) continue
            val free = group.any { blocks[it].detectedBalloon == null || blocks[it].balloon == null }
            val size = group.minOfOrNull { placed[it].fontPixels } ?: 0.0
            val source = group.minOfOrNull { plan.sources[it] } ?: 0.0
            if (size >= source - 0.5 || group.any { placed[it].angle != null }) continue
            val cap = group.minOfOrNull { plan.caps[it] } ?: 0.0
            val candidates = (AidokuCohort.STEPS + AidokuLayout.SPILL_STEPS)
                .map { floor(cap * it * 4.0) / 4.0 }
                .filter { it > size + 0.01 && it <= source + 0.01 }
            for (candidate in candidates) {
                val trial = placed.toMutableList()
                var reached = true
                var novel = false
                for (index in group) {
                    val others = ctx.withFixed(trial.indices.filter { it != index }.map { trial[it].bounds })
                    var res = AidokuLayout.placeBlock(
                        ctx, blocks[index], texts[index], page,
                        obstacles = obstacles(index) + others,
                        placedFrames = others,
                        source = plan.sources[index],
                        cap = plan.caps[index],
                        limit = candidate,
                        balloons = balloons(index),
                        spill = true,
                    )
                    if (res.fontPixels < candidate - 0.01 &&
                        texts[index].paragraphs.any { p -> p.any { it.characters.size >= AidokuLayout.SPLIT_WORD_LENGTH } }
                    ) {
                        val sp = AidokuLayout.placeBlock(
                            ctx, blocks[index], texts[index], page,
                            obstacles = obstacles(index) + others,
                            placedFrames = others,
                            source = plan.sources[index],
                            cap = plan.caps[index],
                            limit = candidate,
                            balloons = balloons(index),
                            spill = true,
                            splitWords = true,
                        )
                        if (sp.fontPixels > res.fontPixels + 0.01 && !AidokuLayout.loneLetter(sp)) res = sp
                    }
                    val det = blocks[index].detectedBalloon
                    val balloon = det ?: res.frame
                    val room = det ?: (if (blocks[index].panel == null && res.lines.size == placed[index].lines.size + 1) blocks[index].balloon else null)
                    val taller = res.lines.size > placed[index].lines.size && !res.vertical && !AidokuLayout.loneLetter(res) &&
                        room != null && res.frame.minY >= room.minY && res.frame.maxY <= room.maxY &&
                        res.frame.height <= AidokuLayout.SPILL_HEIGHT * room.height
                    if (res.fontPixels < candidate - 0.01 && det != null && AidokuLayout.oneWord(placed[index], blocks[index], texts[index])) {
                        val flat = AidokuLayout.oneLine(ctx, placed[index], blocks[index], texts[index], candidate, page, others)
                        val mult = if (plan.sources[index] >= 0.5 * balloon.width) 1.0 else AidokuLayout.SPILL_WIDTH
                        if (flat != null && flat.frame.width <= mult * balloon.width) {
                            trial[index] = flat
                            novel = true
                            continue
                        }
                    }
                    if (res.fontPixels < candidate - 0.01 && group.size >= 2 && det != null) {
                        val stack = AidokuLayout.wordStack(ctx, placed[index], blocks[index], texts[index], candidate, page, others)
                        if (stack != null && stack.frame.width <= AidokuLayout.SPILL_WIDTH * balloon.width &&
                            stack.frame.height <= AidokuLayout.SPILL_HEIGHT * balloon.height
                        ) {
                            trial[index] = stack
                            novel = true
                            continue
                        }
                    }
                    if (res.fontPixels < candidate - 0.01 && det != null && !placed[index].vertical && placed[index].angle == null) {
                        val stroke = ctx.strokeWidth(blocks[index], candidate)
                        val fit = AidokuLayout.horizontalFit(ctx, texts[index], candidate, max(1.0, balloon.width - 2.0 * stroke))
                        val w = fit.width + 2.0 * stroke
                        val h = fit.height + 2.0 * stroke
                        val f = AidokuRect.fromXYWH(balloon.midX - w * 0.5, balloon.midY - h * 0.5, w, h)
                        val wide = placed[index].copy(frame = f, fontPixels = candidate, lines = fit.lines)
                        if (h <= AidokuLayout.SPILL_HEIGHT * balloon.height && page.containsRect(f) &&
                            !AidokuLayout.intersectsAny(f, others) && !AidokuLayout.loneLetter(wide)
                        ) {
                            trial[index] = wide
                            novel = true
                            continue
                        }
                    }
                    if (res.fontPixels < candidate - 0.01 || res.angle != null || AidokuLayout.intersectsAny(res.bounds, others) ||
                        (res.lines.size > placed[index].lines.size && !taller)
                    ) {
                        reached = false
                        break
                    }
                    if (res.lines.size > placed[index].lines.size) novel = true
                    trial[index] = res
                }
                if (!reached || (free && !novel)) continue
                if (novel) {
                    val check = trial.toMutableList()
                    confine(ctx, check, blocks, texts, page)
                    if (group.any { check[it].fontPixels < candidate - 0.01 }) continue
                }
                if (AidokuLayoutAlign.alignedPairs(ctx, trial, blocks, plan, page) >= baseAligned) {
                    for (i in placed.indices) placed[i] = trial[i]
                    break
                }
            }
        }
    }

    fun loosen(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        before: List<AidokuPlacedText>,
        cohorts: List<List<Int>>,
        page: AidokuRect,
    ) {
        fun lone(lines: List<String>) = lines.any { l -> textClusters(l.filter { !it.isWhitespace() }).size < 2 }
        val scale = HashMap<Int, Double>()
        for (index in placed.indices) {
            if (placed[index] == before[index]) continue
            val cur = placed[index]
            val size = cur.fontPixels
            val det = blocks[index].detectedBalloon ?: continue
            if (cur.vertical || cur.angle != null || cur.lines.size < 2) continue
            if (min(cur.frame.minX - det.minX, det.maxX - cur.frame.maxX) >= AidokuLayout.WIDEN_SIDE * size) continue
            if (!lone(before[index].lines)) continue
            val stroke = ctx.strokeWidth(blocks[index], size)
            var w = cur.frame.width - 2.0 * stroke - 0.25 * size
            var narrower = false
            while (w >= 2.0 * size) {
                val fit = AidokuLayout.horizontalFit(ctx, texts[index], size, w)
                w -= 0.25 * size
                if (fit.lines.size > cur.lines.size + 1) break
                if (!lone(fit.lines)) { narrower = true; break }
            }
            if (narrower) continue
            val k = det.width / (cur.frame.width + 2.0 * AidokuLayout.WIDEN_SIDE * size)
            if (k > AidokuLayout.LOOSEN_MAX) continue
            val fam = cohorts.firstOrNull { index in it } ?: listOf(index)
            for (m in fam) scale[m] = min(scale[m] ?: 1.0, k)
        }
        if (scale.isEmpty()) return
        val trial = placed.toMutableList()
        for ((idx, k) in scale) {
            if (k >= 1.0) continue
            val cur = placed[idx]
            val s = floor(cur.fontPixels * k * 4.0) / 4.0
            val ratio = s / cur.fontPixels
            val w = cur.frame.width * ratio
            val h = cur.frame.height * ratio
            trial[idx] = cur.copy(fontPixels = s, frame = AidokuRect.fromXYWH(cur.frame.midX - w * 0.5, cur.frame.midY - h * 0.5, w, h))
        }
        if (trial.all { page.containsRect(it.frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(it.bounds, ctx.fixedObstacles) }) {
            for (i in placed.indices) placed[i] = trial[i]
        }
    }

    fun makeRoom(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
    ) {
        for (index in placed.indices) {
            val block = blocks[index]
            val cur = placed[index]
            val em = cur.fontPixels
            if (block.detectedBalloon != null || cur.vertical || cur.angle != null || cur.lines.size < 6 || cur.frame.width >= 3.0 * em) {
                continue
            }
            val snapshot = placed.toList()
            fun free(o: Int) = o != index && blocks[o].detectedBalloon == null && !snapshot[o].vertical && snapshot[o].angle == null &&
                abs(snapshot[o].frame.minY - cur.frame.minY) < 0.5
            val left = placed.indices.filter { free(it) && placed[it].frame.maxX <= cur.frame.minX + 0.5 }
                .maxByOrNull { placed[it].frame.maxX }
            val right = placed.indices.filter { free(it) && placed[it].frame.minX >= cur.frame.maxX - 0.5 }
                .minByOrNull { placed[it].frame.minX }
            val stroke = ctx.strokeWidth(block, em)
            val gap = AidokuLayout.SIDE_GAP * em
            val splitNow = AidokuLayout.horizontalFit(ctx, texts[index], em, cur.frame.width - 2.0 * stroke).split
            for ((step, splitting) in listOf(1.5 to false, 1.0 to true)) {
                if (splitting && !splitNow) continue
                val roomLeft = left?.let { placed[it].frame.maxX + gap - step * em } ?: cur.frame.minX
                val roomRight = right?.let { placed[it].frame.minX - gap + step * em } ?: cur.frame.maxX
                if (roomRight - roomLeft <= cur.frame.width + 0.5 * em) continue
                val most = AidokuLayout.horizontalFit(ctx, texts[index], em, roomRight - roomLeft - 2.0 * stroke)
                if ((most.split != splitting && most.split) || most.lines.size > cur.lines.size - 2) continue
                var fit = most
                var w = cur.frame.width
                while (w < roomRight - roomLeft) {
                    val trial = AidokuLayout.horizontalFit(ctx, texts[index], em, w - 2.0 * stroke)
                    if (trial.lines.size == most.lines.size && trial.split == most.split) { fit = trial; break }
                    w += 0.25 * em
                }
                val fw = fit.width + 2.0 * stroke
                val fh = fit.height + 2.0 * stroke
                val x = min(max(cur.frame.midX - fw * 0.5, roomLeft), roomRight - fw)
                val frame = AidokuRect.fromXYWH(x, cur.frame.minY, fw, fh)
                val trial = placed.toMutableList()
                trial[index] = cur.copy(frame = frame, lines = fit.lines)
                if (left != null && trial[left].frame.maxX > frame.minX - gap) {
                    trial[left] = trial[left].copy(frame = trial[left].frame.offsetBy(-(trial[left].frame.maxX - (frame.minX - gap)), 0.0))
                }
                if (right != null && trial[right].frame.minX < frame.maxX + gap) {
                    trial[right] = trial[right].copy(frame = trial[right].frame.offsetBy(frame.maxX + gap - trial[right].frame.minX, 0.0))
                }
                val moved = listOfNotNull(index, left, right)
                val clear = moved.all { a ->
                    val others = ctx.withFixed(trial.indices.filter { it != a }.map { trial[it].bounds })
                    page.containsRect(trial[a].frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(trial[a].bounds, others)
                }
                if (clear) {
                    for (i in placed.indices) placed[i] = trial[i]
                    break
                }
            }
        }
    }

    fun settleInRows(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        page: AidokuRect,
    ) {
        for (index in placed.indices) {
            val block = blocks[index]
            val cur = placed[index]
            val em = cur.fontPixels
            val rows = block.rows ?: continue
            if (block.detectedBalloon == null || cur.vertical || cur.angle != null) continue
            fun overhang(f: AidokuRect) = max(f.maxX - rows.centre, rows.centre - f.minX) - rows.halfWidth(f.minY, f.maxY)
            if (overhang(cur.frame) < 0.75 * em) continue
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            val step = 0.25 * em
            for (k in 1..12) {
                for (sign in doubleArrayOf(1.0, -1.0)) {
                    val frame = cur.frame.offsetBy(0.0, k * step * sign)
                    if (overhang(frame) <= 0.5 && page.containsRect(frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(frame, others)) {
                        placed[index] = cur.copy(frame = frame)
                        break
                    }
                }
                if (placed[index].frame != cur.frame) break
            }
        }
    }

    fun keepSourceLines(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
    ) {
        for (index in placed.indices) {
            val block = blocks[index]
            val cur = placed[index]
            val em = cur.fontPixels
            val words = texts[index].paragraphs.flatten()
            val lone = words.size == 1 && words[0].characters.size >= AidokuLayout.SPLIT_WORD_LENGTH
            if (block.detectedBalloon != null || (!lone && block.vertical) || block.lines.size < 2 ||
                cur.vertical || cur.angle != null || cur.lines.size != 1 || cur.frame.width < 1.5 * block.bounds.width
            ) {
                continue
            }
            val stroke = ctx.strokeWidth(block, em)
            var w = block.bounds.width
            var found: AidokuLayoutFit? = null
            while (w < cur.frame.width) {
                val fit = AidokuLayout.horizontalFit(ctx, texts[index], em, w - 2.0 * stroke)
                if ((!fit.split || lone) && fit.lines.size == block.lines.size) { found = fit; break }
                w += 0.25 * em
            }
            val fit = found ?: continue
            val frame = AidokuLayout.centredRect(fit.width + 2.0 * stroke, fit.height + 2.0 * stroke, block.bounds, page)
            val others = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            if (!AidokuLayout.intersectsAny(frame, others)) {
                placed[index] = cur.copy(frame = frame, lines = fit.lines)
            }
        }
    }

    class BalloonShape(val box: AidokuRect, val rows: AidokuRowSpans?) {
        fun contains(rect: AidokuRect): Boolean {
            if (box.insetBy(-0.5, -0.5).containsRect(rect)) return true
            val r = rows ?: return false
            val half = r.halfWidth(rect.minY, rect.maxY)
            return half > 0.0 && max(r.centre - rect.minX, rect.maxX - r.centre) <= half + 0.5
        }

        fun touches(rect: AidokuRect): Boolean {
            val overlap = rect.intersectOrEmpty(box)
            if (!overlap.isEmpty && overlap.width > 0.5 && overlap.height > 0.5) return true
            val r = rows ?: return false
            if (r.step <= 0.0) return false
            val first = max(0, floor((rect.minY - r.top) / r.step).toInt())
            val last = min(r.halfWidths.size - 1, ceil((rect.maxY - r.top) / r.step).toInt() - 1)
            if (first > last) return false
            for (i in first..last) {
                val hw = r.halfWidths[i]
                if (hw > 0.0 && min(rect.maxX, r.centre + hw) - max(rect.minX, r.centre - hw) > 0.5) return true
            }
            return false
        }
    }

    fun paintedLines(ctx: AidokuLayoutContext, item: AidokuPlacedText, block: AidokuBlock): List<AidokuRect> {
        if (item.vertical || item.lines.isEmpty()) return listOf(item.frame)
        val size = item.fontPixels
        val stroke = ctx.strokeWidth(block, size)
        val leading = item.leading ?: (block.role == AidokuRole.NARRATION)
        val bold = AidokuLayout.isBold(block)
        return item.lines.mapIndexed { idx, text ->
            val width = ctx.memo.lineWidths[text]?.get(size)?.get(bold) ?: ctx.measurer.measureWidthAtSize(text, size, bold).also {
                ctx.memo.lineWidths.getOrPut(text) { HashMap() }.getOrPut(size) { HashMap() }[bold] = it
            }
            val top = item.frame.minY + stroke + idx * size * AidokuLayout.LINE_HEIGHT_EM
            val x = if (leading) item.frame.minX + stroke else item.frame.midX - width * 0.5
            AidokuRect.fromXYWH(x - stroke, top - stroke, width + 2.0 * stroke, size * AidokuLayout.INK_HEIGHT_EM + 2.0 * stroke)
        }
    }

    fun confine(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        texts: List<AidokuMeasuredText>,
        page: AidokuRect,
    ) {
        val shapes = blocks.map { b -> b.detectedBalloon?.let { BalloonShape(it, b.rows) } }
        for (index in placed.indices) {
            if (placed[index].angle != null) continue
            val block = blocks[index]
            val own = shapes[index]
            val lineArea = block.lines.sumOf { it.bounds.area }
            fun shares(box: AidokuRect): Boolean {
                val inside = block.lines.sumOf { it.bounds.overlapArea(box) }
                return lineArea > 0.0 && inside >= 0.3 * lineArea
            }
            val othersShapes = shapes.indices.filter { it != index }.mapNotNull { shapes[it] }.filter { !shares(it.box) }
            fun holds(item: AidokuPlacedText): Boolean {
                val lines = paintedLines(ctx, item, block)
                if (own != null && !lines.all(own::contains)) return false
                return lines.none { line ->
                    othersShapes.any { other ->
                        if (own != null && own.box.insetBy(-0.5, -0.5).containsRect(line)) {
                            val ov = line.intersectOrEmpty(other.box)
                            !ov.isEmpty && ov.width > 0.5 && ov.height > 0.5
                        } else {
                            other.touches(line)
                        }
                    }
                }
            }
            val cur = placed[index]
            if (holds(cur)) continue
            val frames = ctx.withFixed(placed.indices.filter { it != index }.map { placed[it].bounds })
            fun accepted(item: AidokuPlacedText) =
                page.containsRect(item.frame.insetByOrNull(0.5, 0.5)) && !AidokuLayout.intersectsAny(item.frame, frames) &&
                    holds(item) && (!AidokuLayout.loneLetter(item) || AidokuLayout.loneLetter(cur))
            fun make(fit: AidokuLayoutFit, frame: AidokuRect) =
                AidokuPlacedText(cur.blockID, frame, fit.size, fit.vertical, fit.lines, null, cur.leading)
            fun options(size: Double): List<AidokuPlacedText> {
                val text = texts[index]
                val stroke = ctx.strokeWidth(block, size)
                val out = ArrayList<AidokuPlacedText>()
                if (own != null) {
                    val rows = own.rows
                    if (!cur.vertical && rows != null) {
                        for (whole in booleanArrayOf(true, false)) {
                            AidokuLayout.spanFit(text, size, rows, own.box.midY, stroke, whole)?.let { (fit, top) ->
                                out.add(
                                    make(
                                        fit,
                                        AidokuRect.fromXYWH(rows.centre - fit.width * 0.5 - stroke, top - stroke, fit.width + 2.0 * stroke, fit.height + 2.0 * stroke),
                                    ),
                                )
                            }
                        }
                    }
                    val inner = own.box.insetBy(stroke, stroke)
                    val fit = if (cur.vertical) AidokuLayout.verticalFit(text, size, inner.height) else AidokuLayout.horizontalFit(ctx, text, size, inner.width)
                    if (fit.width <= inner.width + 0.01 && fit.height <= inner.height + 0.01) {
                        val kept = AidokuLayout.compact(ctx, fit, text, own.box, stroke, block.bounds.height, wide = true)
                        out.add(make(kept, AidokuLayout.frameFor(kept, own.box, stroke, page, own.box.midX, own.box.midY)))
                    }
                    return out
                }
                val ratio = size / cur.fontPixels
                val prevStroke = ctx.strokeWidth(block, cur.fontPixels)
                val fit = if (cur.vertical) {
                    AidokuLayout.verticalFit(text, size, max(1.0, (cur.frame.height - 2.0 * prevStroke) * ratio))
                } else {
                    AidokuLayout.horizontalFit(ctx, text, size, max(1.0, (cur.frame.width - 2.0 * prevStroke) * ratio))
                }
                val w = fit.width + 2.0 * stroke
                val h = fit.height + 2.0 * stroke
                val base = AidokuRect.fromXYWH(cur.frame.midX - w * 0.5, cur.frame.midY - h * 0.5, w, h)
                out.add(make(fit, base))
                val step = size * 0.25
                val dirs = arrayOf(
                    1 to 0, -1 to 0, 0 to 1, 0 to -1,
                    1 to 1, -1 to 1, 1 to -1, -1 to -1,
                )
                for (dist in 1..12) {
                    val d = dist * step
                    for ((dx, dy) in dirs) out.add(make(fit, base.offsetBy(dx * d, dy * d)))
                }
                return out
            }
            var size = cur.fontPixels
            val isShort = AidokuLayout.oneWord(cur, block, texts[index]) || AidokuLayout.shortStack(cur, block)
            val lowest = if (isShort) size else max(ctx.floorPixels, cur.fontPixels * AidokuLayout.CONFINE_FLOOR)
            while (size >= lowest - 0.01) {
                val found = options(size).withIndex().filter { accepted(it.value) }
                    .minWithOrNull(compareBy({ AidokuLayout.badBreaks(it.value.lines) }, { it.index }))?.value
                if (found != null) {
                    placed[index] = found
                    break
                }
                val next = floor(size * AidokuLayout.CONFINE_STEP * 4.0) / 4.0
                if (next >= size) break
                size = next
            }
        }
    }

    /** Art cells downsampled <= 768 px a side via [AidokuRgbSource] (pure-JVM & density-independent). */
    class ArtMap private constructor(
        val width: Int,
        val height: Int,
        val sx: Double,
        val sy: Double,
        private val sums: IntArray,
    ) {
        private fun box(rect: AidokuRect): IntArray? {
            if (rect.isEmpty || !rect.isFinite) return null
            val x0 = max(0, (rect.minX * sx).roundToInt())
            val x1 = min(width, (rect.maxX * sx).roundToInt())
            val y0 = max(0, (rect.minY * sy).roundToInt())
            val y1 = min(height, (rect.maxY * sy).roundToInt())
            return if (x0 < x1 && y0 < y1) intArrayOf(x0, y0, x1, y1) else null
        }

        private fun count(x0: Int, y0: Int, x1: Int, y1: Int): Int {
            val stride = width + 1
            return sums[y1 * stride + x1] - sums[y0 * stride + x1] - sums[y1 * stride + x0] + sums[y0 * stride + x0]
        }

        fun ink(rect: AidokuRect): Double {
            val b = box(rect) ?: return 0.0
            return count(b[0], b[1], b[2], b[3]).toDouble() / (sx * sy)
        }

        fun ground(y0: Double, y1: Double, span: Pair<Double, Double>, em: Double, minimum: Double): Pair<Double, Double>? {
            val band = box(AidokuRect.fromXYWH(0.0, y0, width.toDouble() / sx, y1 - y0)) ?: return null
            val rows = band[3] - band[1]
            val free = BooleanArray(width) { x ->
                count(x, band[1], x + 1, band[3]).toDouble() <= AidokuLayout.ART_COLUMN * rows.toDouble()
            }
            val bridge = (0.3 * em * sx).roundToInt()
            val runs = ArrayList<Pair<Int, Int>>()
            var x = 0
            while (x < width) {
                if (!free[x]) { x++; continue }
                var end = x
                while (end < width) {
                    if (free[end]) { end++; continue }
                    var next = end
                    while (next < width && !free[next]) next++
                    if (next >= width || next - end > bridge) break
                    end = next
                }
                runs.add(x to end)
                x = end
            }
            return runs.map { it.first / sx to it.second / sx }
                .filter { it.second - it.first >= minimum }
                .maxByOrNull { min(it.second, span.second) - max(it.first, span.first) }
        }

        companion object {
            fun build(rgbSource: AidokuRgbSource, page: AidokuRect, textRects: List<AidokuRect>): ArtMap? {
                val scale = min(1.0, 768.0 / max(rgbSource.width, rgbSource.height).toDouble())
                val w = max(1, (rgbSource.width * scale).toInt())
                val h = max(1, (rgbSource.height * scale).toInt())
                if (w <= 2 || h <= 2 || page.width < 1.0 || page.height < 1.0) return null
                val rgb = rgbSource.readRgbCrop(0, 0, rgbSource.width, rgbSource.height, w, h) ?: return null
                val sx = w.toDouble() / page.width
                val sy = h.toDouble() / page.height
                val gray = IntArray(w * h) { k ->
                    val off = k * 3
                    ((rgb[off].toInt() and 0xFF) + (rgb[off + 1].toInt() and 0xFF) + (rgb[off + 2].toInt() and 0xFF)) / 3
                }
                val art = BooleanArray(w * h)
                val counts = IntArray(1 shl 18)
                val codes = IntArray(w)
                for (y in 0 until h) {
                    for (x in 0 until w) {
                        val off = (y * w + x) * 3
                        val code = (((rgb[off].toInt() and 0xFF) ushr 2) shl 12) or
                            (((rgb[off + 1].toInt() and 0xFF) ushr 2) shl 6) or
                            ((rgb[off + 2].toInt() and 0xFF) ushr 2)
                        codes[x] = code
                        counts[code]++
                    }
                    var best = codes[0]
                    var bestCount = 0
                    for (x in 0 until w) {
                        val c = codes[x]
                        val cnt = counts[c]
                        if (cnt > bestCount || (cnt == bestCount && c < best)) {
                            best = c
                            bestCount = cnt
                        }
                    }
                    for (x in 0 until w) counts[codes[x]] = 0
                    val pr = (best ushr 12) * 4 + 2
                    val pg = ((best ushr 6) and 63) * 4 + 2
                    val pb = (best and 63) * 4 + 2
                    for (x in 0 until w) {
                        val k = y * w + x
                        val off = k * 3
                        val dist = maxOf(
                            abs((rgb[off].toInt() and 0xFF) - pr),
                            abs((rgb[off + 1].toInt() and 0xFF) - pg),
                            abs((rgb[off + 2].toInt() and 0xFF) - pb),
                        )
                        val g = gray[k]
                        val edge = (if (x + 1 < w) abs(g - gray[k + 1]) else 0) + (if (y + 1 < h) abs(g - gray[k + w]) else 0)
                        art[k] = dist > AidokuLayout.ART_DISTANCE || edge > AidokuLayout.ART_EDGE
                    }
                }
                for (rect in textRects) {
                    val x0 = max(0, floor(rect.minX * sx).toInt() - 1)
                    val x1 = min(w, ceil(rect.maxX * sx).toInt() + 1)
                    val y0 = max(0, floor(rect.minY * sy).toInt() - 1)
                    val y1 = min(h, ceil(rect.maxY * sy).toInt() + 1)
                    for (y in y0 until y1) {
                        for (x in x0 until x1) art[y * w + x] = false
                    }
                }
                val stride = w + 1
                val sums = IntArray(stride * (h + 1))
                for (y in 0 until h) {
                    var run = 0
                    for (x in 0 until w) {
                        if (art[y * w + x]) run++
                        sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + run
                    }
                }
                return ArtMap(w, h, sx, sy, sums)
            }
        }
    }

    fun artRows(
        ctx: AidokuLayoutContext,
        placed: MutableList<AidokuPlacedText>,
        blocks: List<AidokuBlock>,
        rgbSource: AidokuRgbSource,
        page: AidokuRect,
    ) {
        val byId = blocks.associateBy { it.id }
        if (placed.any { it.blockID !in byId }) return
        val blockList = placed.map { byId[it.blockID]!! }
        val free = placed.indices.filter {
            placed[it].angle == null && blockList[it].detectedBalloon == null && !placed[it].vertical && blockList[it].vertical
        }
        if (free.size < 3) return
        var cachedMap: ArtMap? = null
        var builtMap = false
        fun getMap(): ArtMap? {
            if (!builtMap) {
                builtMap = true
                cachedMap = ArtMap.build(rgbSource, page, blocks.filter(AidokuLayout::isPaintable).map { it.bounds })
            }
            return cachedMap
        }
        val seen = HashSet<Int>()
        val groups = ArrayList<List<Int>>()
        for (index in free) {
            if (index in seen) continue
            val line = free.filter { abs(placed[it].frame.minY - placed[index].frame.minY) < 0.5 }
            seen.addAll(line)
            val em = line.maxOfOrNull { placed[it].fontPixels } ?: 0.0
            var group = ArrayList<Int>()
            for (member in line.sortedBy { blockList[it].bounds.minX }) {
                val last = group.lastOrNull()
                if (last != null && blockList[member].bounds.minX - blockList[last].bounds.maxX > 4.0 * em) {
                    groups.add(group)
                    group = ArrayList()
                }
                group.add(member)
            }
            groups.add(group)
        }
        for (row in groups) {
            if (row.size < 3) continue
            val em = row.maxOf { placed[it].fontPixels }
            val gap = 0.5 * em
            val frames = row.map { placed[it].frame }
            val left = frames.minOf { it.minX }
            val right = frames.maxOf { it.maxX }
            val top = frames.minOf { it.minY }
            val srcs = row.map { blockList[it].bounds }
            val span = (srcs.minOf { it.minX } - em) to (srcs.maxOf { it.maxX } + em)
            if (right - left <= span.second - span.first + 0.5) continue
            val art = getMap() ?: return
            val order = row.sortedBy { blockList[it].bounds.midX }
            val trial = placed.toMutableList()
            fun narrow(member: Int, width: Double) {
                val size = placed[member].fontPixels
                val stroke = ctx.strokeWidth(blockList[member], size)
                val text = ctx.measured(blockList[member])
                var limit = max(em, width - 2.0 * stroke)
                var fit = AidokuLayout.horizontalFit(ctx, text, size, limit)
                while (fit.split && limit < page.width) {
                    limit += 0.25 * em
                    fit = AidokuLayout.horizontalFit(ctx, text, size, limit)
                }
                trial[member] = trial[member].copy(
                    frame = AidokuRect.fromXYWH(0.0, placed[member].frame.minY, fit.width + 2.0 * stroke, fit.height + 2.0 * stroke),
                    lines = fit.lines,
                )
            }
            val found = art.ground(top, frames.maxOf { it.maxY }, span, em, 4.0 * em) ?: continue
            val g0 = max(page.minX + gap, found.first + 0.25 * em)
            val g1 = min(page.maxX - gap, found.second - 0.25 * em)
            fun extent() = row.sumOf { trial[it].frame.width } + gap * (row.size - 1)
            val stuck = HashSet<Int>()
            while (extent() > g1 - g0) {
                val widest = row.filter { it !in stuck }.maxByOrNull { trial[it].frame.width } ?: break
                val was = trial[widest]
                var request = was.frame.width - 0.25 * em
                do {
                    narrow(widest, request)
                    request -= 0.25 * em
                } while (trial[widest].frame.width > was.frame.width - 0.5 && request >= 2.0 * em)
                if (trial[widest].frame.width > was.frame.width - 0.5) {
                    trial[widest] = was
                    stuck.add(widest)
                }
                if (trial[widest].frame.width < 2.0 * em) stuck.add(widest)
            }
            val totalW = extent()
            var x = min(max((g0 + g1) * 0.5 - totalW * 0.5, page.minX + gap), page.maxX - gap - totalW)
            for (member in order) {
                val cur = trial[member]
                trial[member] = cur.copy(frame = AidokuRect.fromXYWH(x, top, cur.frame.width, cur.frame.height))
                x += cur.frame.width + gap
            }
            val beforeInk = row.sumOf { art.ink(placed[it].bounds) } / (em * em)
            val afterInk = row.sumOf { art.ink(trial[it].bounds) } / (em * em)
            val fits = row.all { m ->
                val others = ctx.withFixed(trial.indices.filter { it != m }.map { trial[it].bounds })
                page.containsRect(trial[m].frame.insetByOrNull(0.5, 0.5)) &&
                    (!AidokuLayout.loneLetter(trial[m]) || AidokuLayout.loneLetter(placed[m])) &&
                    !AidokuLayout.intersectsAny(trial[m].bounds, others)
            }
            if (fits && beforeInk - afterInk >= AidokuLayout.ART_GATE) {
                for (i in placed.indices) placed[i] = trial[i]
            }
        }
    }
}
