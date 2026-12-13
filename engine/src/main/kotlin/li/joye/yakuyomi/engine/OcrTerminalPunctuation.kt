package li.joye.yakuyomi.engine

import kotlin.math.max

/**
 * Conservative evidence for a detached Japanese full stop in a horizontal, dark-on-white OCR strip.
 * No words or predicted kana participate in detection. A normal は/ば body is too tall; the small
 * ring of ぱ is above the baseline and shares columns with its full-height body.
 */
internal object OcrTerminalPunctuation {
    data class Circle(
        val bodyEnd: Int,
        val left: Int,
        val top: Int,
        val right: Int,
        val bottom: Int,
        val componentPixels: IntArray,
    )

    fun findCircle(pixels: IntArray, width: Int, height: Int): Circle? {
        if (width < height * 2 || height < 16 || pixels.size != width * height) return null
        fun dark(x: Int, y: Int): Boolean {
            val p = pixels[y * width + x]
            return ((p ushr 16) and 255) < 128 && ((p ushr 8) and 255) < 128 && (p and 255) < 128
        }
        var seed = -1
        for (x in width - 1 downTo 0) {
            val y = (0 until height).firstOrNull { dark(x, it) } ?: continue
            seed = y * width + x
            break
        }
        if (seed < 0) return null
        // Follow ink in two dimensions, rather than treating every occupied column as one glyph.
        // This distinguishes a full stop from a neighbouring す even when their x ranges overlap.
        fun component(threshold: Int): IntArray? {
            val visited = BooleanArray(pixels.size)
            val queue = IntArray(height * height)
            var head = 0; var count = 1
            queue[0] = seed; visited[seed] = true
            while (head < count) {
                val cell = queue[head++]
                val x = cell % width; val y = cell / width
                for (dy in -1..1) for (dx in -1..1) {
                    val nx = x + dx; val ny = y + dy
                    if (nx !in 0 until width || ny !in 0 until height) continue
                    val next = ny * width + nx
                    if (visited[next]) continue
                    visited[next] = true
                    val p = pixels[next]
                    if (((p ushr 16) and 255) < threshold && ((p ushr 8) and 255) < threshold && (p and 255) < threshold) {
                        if (count == queue.size) return null
                        queue[count++] = next
                    }
                }
            }
            return queue.copyOf(count)
        }
        val core = component(128) ?: return null
        var left = width
        var right = -1
        var top = height
        var bottom = -1
        for (idx in core) {
            val x = idx % width
            val y = idx / width
            if (x < left) left = x
            if (x > right) right = x
            if (y < top) top = y
            if (y > bottom) bottom = y
        }
        if (right >= width - 1) return null // Clipped marks are ambiguous.
        val cw = right - left + 1
        val ch = bottom - top + 1
        if (cw < 4 || ch < 4 || cw > height * 0.42f || ch > height * 0.42f) return null
        if (cw.toFloat() / ch !in 0.7f..1.4f || top < height * 0.52f || bottom >= height - 1) return null
        val inCore = BooleanArray(cw * ch)
        for (idx in core) inCore[(idx / width - top) * cw + (idx % width - left)] = true
        fun isCore(x: Int, y: Int): Boolean =
            x in left..right && y in top..bottom && inCore[(y - top) * cw + (x - left)]
        for (y in 0 until height) {
            val row = y * width
            for (x in left..right) {
                val p = pixels[row + x]
                val r = (p ushr 16) and 255; val g = (p ushr 8) and 255; val b = p and 255
                if (maxOf(r, g, b) - minOf(r, g, b) > 24) return null // Color/art is not punctuation evidence.
                if (y in top..bottom && dark(x, y) && !inCore[(y - top) * cw + (x - left)]) return null
            }
        }
        if (core.size.toFloat() / (cw * ch) !in 0.18f..0.72f) return null

        // The preceding text must contain full-height lettering, not another row of small symbols.
        var bodyTop = height
        var bodyBottom = -1
        var bodyRight = -1
        for (y in 0 until height) {
            for (x in 0 until width) {
                if (dark(x, y) && !isCore(x, y)) {
                    bodyTop = minOf(bodyTop, y); bodyBottom = maxOf(bodyBottom, y)
                    bodyRight = maxOf(bodyRight, x)
                }
            }
        }
        if (bodyBottom - bodyTop + 1 < height * 0.55f || kotlin.math.abs(bottom - bodyBottom) > height * 0.15f) return null
        // A terminal mark must be beside the body, not a ring below/above it or distant decoration.
        if (bodyRight < height / 2 || bodyRight > left + cw / 4 || left - bodyRight > height * 0.6f) return null

        // Require a single connected outline, with a genuinely enclosed white centre. A comma,
        // filled dot, broken/clipped circle or unrelated detached strokes do not qualify.
        val queue = IntArray(cw * ch)
        var count = 0
        var head = 0
        val exterior = BooleanArray(cw * ch)
        fun enqueue(x: Int, y: Int) {
            if (x !in 0 until cw || y !in 0 until ch) return
            val cell = y * cw + x
            if (!exterior[cell] && !dark(left + x, top + y)) {
                exterior[cell] = true; queue[count++] = cell
            }
        }
        for (x in 0 until cw) { enqueue(x, 0); enqueue(x, ch - 1) }
        for (y in 0 until ch) { enqueue(0, y); enqueue(cw - 1, y) }
        while (head < count) {
            val cell = queue[head++]
            val x = cell % cw; val y = cell / cw
            enqueue(x - 1, y); enqueue(x + 1, y); enqueue(x, y - 1); enqueue(x, y + 1)
        }
        var hole = 0
        var whiteHole = 0
        for (y in 0 until ch) for (x in 0 until cw) if (!exterior[y * cw + x] && !dark(left + x, top + y)) {
            val p = pixels[(top + y) * width + left + x]
            if (((p ushr 16) and 255) >= 200 && ((p ushr 8) and 255) >= 200 && (p and 255) >= 200) whiteHole++
            hole++
        }
        if (hole < max(2, cw * ch / 12) || whiteHole < hole * 0.7f) return null
        // Include only the same component's antialiased edge. If a pale bridge joins another glyph,
        // reject it instead of erasing any body pixels. The bounding-box guard also rejects artwork.
        val antialiased = component(250) ?: return null
        if (antialiased.any {
                val x = it % width; val y = it / width
                x !in left - 2..right + 2 || y !in top - 2..bottom + 2 || (dark(x, y) && !isCore(x, y))
            }) return null
        val gap = left - bodyRight - 1
        val bodyEnd = if (gap >= max(2, height / 24)) (bodyRight + left + 1) / 2 else width
        return Circle(bodyEnd, left, top, right, bottom, antialiased)
    }

    /** Retain every non-component pixel, including body strokes in overlapping columns. */
    fun withoutCircle(pixels: IntArray, circle: Circle): IntArray = pixels.copyOf().also { body ->
        for (index in circle.componentPixels) body[index] = -1
    }

    /** A second CTC pass must preserve every body character; never use a linguistic replacement. */
    fun reconcile(original: String, body: String): String? {
        if (body.isEmpty() || !original.startsWith(body)) return null
        val tail = original.substring(body.length)
        if (tail.codePointCount(0, tail.length) > 1) return null
        // Halfwidth voicing marks may be separate clusters on older platform iterators.
        if (tail.startsWith('\uFF9E') || tail.startsWith('\uFF9F')) return null
        if (tail.isNotEmpty() && textClusters(original).last() != tail) return null
        return "$body。"
    }
}
