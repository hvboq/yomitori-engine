package li.joye.yakuyomi.engine

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.min

/**
 * 純 Kotlin 幾何 primitive（CLAUDE.md §6：cv2 → 手刻）。
 * 取代 DB 後處理用到的 cv2.minAreaRect + pyclipper unclip。
 */

data class Pt(val x: Float, val y: Float)

/** 旋轉矩形：中心 (cx,cy)、主軸單位向量 (ux,uy)、沿主軸長 w、沿副軸長 h。 */
class RotRect(
    val cx: Float, val cy: Float,
    val ux: Float, val uy: Float,
    val w: Float, val h: Float,
) {
    fun corners(): List<Pt> {
        val hw = w / 2f
        val hh = h / 2f
        // 主軸 (ux,uy)、副軸 (-uy,ux)
        return listOf(
            Pt(cx - hw * ux - hh * -uy, cy - hw * uy - hh * ux),
            Pt(cx + hw * ux - hh * -uy, cy + hw * uy - hh * ux),
            Pt(cx + hw * ux + hh * -uy, cy + hw * uy + hh * ux),
            Pt(cx - hw * ux + hh * -uy, cy - hw * uy + hh * ux),
        )
    }

    /** DB unclip：偏移 d = area*ratio/perimeter；矩形外擴（w,h 各 +2d）。對齊 db_utils.unclip(1.5)。 */
    fun unclip(ratio: Float): RotRect {
        val peri = 2f * (w + h)
        val d = if (peri > 1e-6f) (w * h) * ratio / peri else 0f
        return RotRect(cx, cy, ux, uy, w + 2f * d, h + 2f * d)
    }

    /**
     * 固定 px 外擴：四邊各外推 [pad]（w,h 各 +2*pad）。與 [unclip] 的差別＝絕對值而非比例。
     * 給 OCR 裁切用（見 :engine 的 `OcrConfig.stripPad`）：偵測框太瘦會把字切掉 → 48px CTC 空讀。
     * 對齊桌面實驗 exp_pad.py:expand_quad（cv2.minAreaRect → boxPoints(w+2pad, h+2pad)）。
     */
    fun expand(pad: Float): RotRect = RotRect(cx, cy, ux, uy, w + 2f * pad, h + 2f * pad)
}

/**
 * 幾何運算本體（minAreaRect、多邊形距離等）。不屬公開 API：偵測與分群（:inference-core）、OCR 裁切（:engine）共用，
 * 所以標 [InternalEngineApi]（原本是 internal，拆模組後跨不了模組）。
 */
@InternalEngineApi
object Geometry {
    private fun cross(o: Pt, a: Pt, b: Pt) =
        (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

    /** Andrew monotone chain 凸包。 */
    fun convexHull(points: List<Pt>): List<Pt> {
        if (points.size < 3) return points
        val pts = points.sortedWith(compareBy({ it.x }, { it.y }))
        val lower = ArrayList<Pt>()
        for (p in pts) {
            while (lower.size >= 2 && cross(lower[lower.size - 2], lower[lower.size - 1], p) <= 0f) {
                lower.removeAt(lower.size - 1)
            }
            lower.add(p)
        }
        val upper = ArrayList<Pt>()
        for (i in pts.indices.reversed()) {
            val p = pts[i]
            while (upper.size >= 2 && cross(upper[upper.size - 2], upper[upper.size - 1], p) <= 0f) {
                upper.removeAt(upper.size - 1)
            }
            upper.add(p)
        }
        lower.removeAt(lower.size - 1)
        upper.removeAt(upper.size - 1)
        return lower + upper
    }

    /** 旋轉卡尺：對凸包每條邊建座標系算外接框，取面積最小者。對齊 cv2.minAreaRect。 */
    fun minAreaRect(points: List<Pt>): RotRect? {
        val hull = convexHull(points)
        if (hull.size < 2) return null
        var bestArea = Float.MAX_VALUE
        var best: RotRect? = null
        for (i in hull.indices) {
            val a = hull[i]
            val b = hull[(i + 1) % hull.size]
            var ex = b.x - a.x
            var ey = b.y - a.y
            val len = hypot(ex.toDouble(), ey.toDouble()).toFloat()
            if (len < 1e-6f) continue
            ex /= len
            ey /= len
            var minU = Float.MAX_VALUE
            var maxU = -Float.MAX_VALUE
            var minV = Float.MAX_VALUE
            var maxV = -Float.MAX_VALUE
            for (p in hull) {
                val dx = p.x - a.x
                val dy = p.y - a.y
                val u = dx * ex + dy * ey
                val v = -dx * ey + dy * ex
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
            val w = maxU - minU
            val h = maxV - minV
            val area = w * h
            if (area < bestArea) {
                bestArea = area
                val cu = (minU + maxU) / 2f
                val cv = (minV + maxV) / 2f
                // (u,v) → xy：origin a + u*(ex,ey) + v*(-ey,ex)
                val cx = a.x + cu * ex - cv * ey
                val cy = a.y + cu * ey + cv * ex
                best = RotRect(cx, cy, ex, ey, w, h)
            }
        }
        return best
    }

    private fun crossPacked(o: Int, a: Int, b: Int): Float {
        val ox = (o ushr 16).toFloat()
        val oy = (o and 0xFFFF).toFloat()
        val ax = (a ushr 16).toFloat()
        val ay = (a and 0xFFFF).toFloat()
        val bx = (b ushr 16).toFloat()
        val by = (b and 0xFFFF).toFloat()
        return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox)
    }

    /**
     * Zero-boxing [minAreaRect] over packed `(x shl 16) or y` coordinates (`x, y in 0..32767`).
     * Sorts [packed] `[0 until count]` in-place when `count >= 3` and returns bit-identical [RotRect] to [minAreaRect].
     */
    fun minAreaRectFromPacked(packed: IntArray, count: Int): RotRect? {
        if (count < 2) return null
        val hull: IntArray
        val hullSize: Int
        if (count < 3) {
            hull = packed
            hullSize = count
        } else {
            java.util.Arrays.sort(packed, 0, count)
            val lower = IntArray(count)
            var lowerSize = 0
            for (i in 0 until count) {
                val p = packed[i]
                while (lowerSize >= 2 && crossPacked(lower[lowerSize - 2], lower[lowerSize - 1], p) <= 0f) {
                    lowerSize--
                }
                lower[lowerSize++] = p
            }
            val upper = IntArray(count)
            var upperSize = 0
            for (i in count - 1 downTo 0) {
                val p = packed[i]
                while (upperSize >= 2 && crossPacked(upper[upperSize - 2], upper[upperSize - 1], p) <= 0f) {
                    upperSize--
                }
                upper[upperSize++] = p
            }
            lowerSize--
            upperSize--
            hullSize = lowerSize + upperSize
            if (hullSize < 2) return null
            hull = IntArray(hullSize)
            System.arraycopy(lower, 0, hull, 0, lowerSize)
            System.arraycopy(upper, 0, hull, lowerSize, upperSize)
        }
        var bestArea = Float.MAX_VALUE
        var best: RotRect? = null
        for (i in 0 until hullSize) {
            val a = hull[i]
            val b = hull[(i + 1) % hullSize]
            val ax = (a ushr 16).toFloat()
            val ay = (a and 0xFFFF).toFloat()
            val bx = (b ushr 16).toFloat()
            val by = (b and 0xFFFF).toFloat()
            var ex = bx - ax
            var ey = by - ay
            val len = hypot(ex.toDouble(), ey.toDouble()).toFloat()
            if (len < 1e-6f) continue
            ex /= len
            ey /= len
            var minU = Float.MAX_VALUE
            var maxU = -Float.MAX_VALUE
            var minV = Float.MAX_VALUE
            var maxV = -Float.MAX_VALUE
            for (j in 0 until hullSize) {
                val p = hull[j]
                val px = (p ushr 16).toFloat()
                val py = (p and 0xFFFF).toFloat()
                val dx = px - ax
                val dy = py - ay
                val u = dx * ex + dy * ey
                val v = -dx * ey + dy * ex
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
            }
            val w = maxU - minU
            val h = maxV - minV
            val area = w * h
            if (area < bestArea) {
                bestArea = area
                val cu = (minU + maxU) / 2f
                val cv = (minV + maxV) / 2f
                val cx = ax + cu * ex - cv * ey
                val cy = ay + cu * ey + cv * ex
                best = RotRect(cx, cy, ex, ey, w, h)
            }
        }
        return best
    }

    /** 凸包面積（shoelace）。對齊 MultiPoint(pts).convex_hull.area。 */
    fun polyArea(poly: List<Pt>): Float {
        var s = 0f
        val n = poly.size
        for (i in 0 until n) {
            val j = (i + 1) % n
            s += poly[i].x * poly[j].y - poly[j].x * poly[i].y
        }
        return abs(s) / 2f
    }

    /** 點到線段最短距離。對齊 generic.py:distance_point_lineseg。 */
    fun segPointDistance(a: Pt, b: Pt, p: Pt): Float {
        val cx = b.x - a.x
        val cy = b.y - a.y
        val lenSq = cx * cx + cy * cy
        val t = if (lenSq != 0f) ((p.x - a.x) * cx + (p.y - a.y) * cy) / lenSq else -1f
        val xx: Float
        val yy: Float
        when {
            t < 0f -> { xx = a.x; yy = a.y }
            t > 1f -> { xx = b.x; yy = b.y }
            else -> { xx = a.x + t * cx; yy = a.y + t * cy }
        }
        return hypot((p.x - xx).toDouble(), (p.y - yy).toDouble()).toFloat()
    }

    private fun segSegIntersect(a: Pt, b: Pt, c: Pt, d: Pt): Boolean {
        fun o(p: Pt, q: Pt, r: Pt): Int {
            val v = (q.y - p.y) * (r.x - q.x) - (q.x - p.x) * (r.y - q.y)
            return if (v > 1e-6f) 1 else if (v < -1e-6f) -1 else 0
        }
        return o(a, b, c) != o(a, b, d) && o(c, d, a) != o(c, d, b)
    }

    /** 射線法：點是否在多邊形內。 */
    fun pointInPoly(poly: List<Pt>, p: Pt): Boolean {
        var inside = false
        var j = poly.size - 1
        for (i in poly.indices) {
            val pi = poly[i]
            val pj = poly[j]
            if ((pi.y > p.y) != (pj.y > p.y) &&
                p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x
            ) inside = !inside
            j = i
        }
        return inside
    }

    /** 兩凸多邊形最短距離（相交/包含＝0）。對齊 shapely Polygon(a).distance(Polygon(b))。 */
    fun polyDistance(a: List<Pt>, b: List<Pt>): Float {
        for (i in a.indices) {
            val a0 = a[i]; val a1 = a[(i + 1) % a.size]
            for (j in b.indices) {
                if (segSegIntersect(a0, a1, b[j], b[(j + 1) % b.size])) return 0f
            }
        }
        if (pointInPoly(a, b[0]) || pointInPoly(b, a[0])) return 0f
        var m = Float.MAX_VALUE
        for (i in a.indices) {
            val a0 = a[i]; val a1 = a[(i + 1) % a.size]
            for (p in b) m = min(m, segPointDistance(a0, a1, p))
        }
        for (i in b.indices) {
            val b0 = b[i]; val b1 = b[(i + 1) % b.size]
            for (p in a) m = min(m, segPointDistance(b0, b1, p))
        }
        return m
    }
}
