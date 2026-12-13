package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.roundToInt

/**
 * 跨語言 parity：Kotlin Grouping 必須與已驗證的 parity/mit_grouping.py 在相同偵測輸入下給相同區域（§7、§12 規則 4）。
 * fixture（行 quads + 期望區域 bbox）由 parity/emit_grouping_fixture.py 對 test/raw 真圖產生。
 */
class GroupingParityTest {

    @Test
    fun denseCoincidentLinesKeepStableInputOrder() {
        val quad = listOf(Pt(0f, 0f), Pt(40f, 0f), Pt(40f, 8f), Pt(0f, 8f))
        val lines = List(4096) { TextLine(quad, 1f) }
        assertEquals(lines, Grouping.group(lines).single().lines)
    }

    @Test
    fun tiedSubtreesStayInFirstMemberOrderAfterGapSplit() {
        fun line(x: Float) = TextLine(listOf(Pt(x, 0f), Pt(x + 80, 0f), Pt(x + 80, 10f), Pt(x, 10f)), 1f)
        val lines = listOf(line(25f), line(0f), line(25f), line(0f), line(25f), line(0f), line(25f))
        assertEquals(listOf(listOf(lines[0], lines[2], lines[4], lines[6]), listOf(lines[1], lines[3], lines[5])),
            Grouping.group(lines).map { it.lines })
    }

    @Test
    fun readsStaggeredLinesOfAnInclinedCaptionInTheirLocalOrder() {
        for (degrees in listOf(-44.0, 44.0)) {
            val angle = Math.toRadians(degrees)
            val cosine = cos(angle)
            val sine = sin(angle)
            fun line(left: Float, top: Float, text: String): TextLine {
                val corners = listOf(
                    Pt(left, top),
                    Pt(left + 300, top),
                    Pt(left + 300, top + 100),
                    Pt(left, top + 100),
                )
                return TextLine(
                    corners.map { p ->
                        Pt(
                            400f + (cosine * p.x - sine * p.y).toFloat(),
                            400f + (sine * p.x + cosine * p.y).toFloat(),
                        )
                    },
                    1f,
                ).apply { this.text = text }
            }

            val top = line(if (degrees > 0) 106f else 0f, 0f, "first")
            val bottom = line(if (degrees > 0) 0f else 106f, 101f, "second")
            assertTrue(top.quad.map { it.y }.average() > bottom.quad.map { it.y }.average())
            for (input in listOf(listOf(top, bottom), listOf(bottom, top))) {
                val region = Grouping.group(input).single()
                assertEquals("h", region.direction)
                assertEquals(listOf(top, bottom), region.lines)
                assertEquals("firstsecond", region.sourceText)
            }
        }
    }

    @Test
    fun readsShiftedSplitUprightVerticalColumnTopToBottom() {
        fun rect(x0: Float, y0: Float, x1: Float, y1: Float, text: String) = TextLine(
            listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)),
            1f,
        ).apply { this.text = text }

        // Both layouts stay one region via the unbroken neighbor column (gap < fontSize=80, aligned
        // top/bottom edges, MST distances 118/130 or 130/142 with std=6 < stdThreshold=29).
        // Each lower fragment overlaps 85% (68/80px) of its column's X span with a 180px vertical
        // gap, yet shifts +12px right so raw centroid.x descending would place it before the upper
        // fragment. Expected reading order is right column top-to-bottom, then left column top-to-bottom.
        val leftSplit = listOf(
            rect(630f, 220f, 710f, 1000f, "first"),
            rect(500f, 220f, 580f, 520f, "second"),
            rect(512f, 700f, 592f, 1000f, "third"),
        )
        assertTrue(leftSplit[2].quad.map { it.x }.average() > leftSplit[1].quad.map { it.x }.average())

        val rightSplit = listOf(
            rect(630f, 220f, 710f, 520f, "first"),
            rect(642f, 700f, 722f, 1000f, "second"),
            rect(500f, 220f, 580f, 1000f, "third"),
        )
        assertTrue(rightSplit[1].quad.map { it.x }.average() > rightSplit[0].quad.map { it.x }.average())

        for (expected in listOf(leftSplit, rightSplit)) {
            val inputs = permutations(expected)
            assertEquals(6, inputs.size)
            for (input in inputs) {
                val region = Grouping.group(input).single()
                assertEquals("v", region.direction)
                assertEquals(expected, region.lines)
                assertEquals("firstsecondthird", region.sourceText)
            }
        }
    }

    @Test
    fun readsRotatedVerticalColumnsRightToLeftInTheirLocalOrder() {
        // Two top-aligned local vertical columns (width=100, gap=10 -> top-corner distance=110 < 1.5*100)
        // stay merged as one vertical region at +/-40 deg, while unequal column heights invert world
        // centroid.x (~31.4px). Expected reading order is right local column first, left column second.
        for (degrees in listOf(-40.0, 40.0)) {
            val angle = Math.toRadians(degrees)
            val cosine = cos(angle)
            val sine = sin(angle)
            fun column(left: Float, height: Float, text: String): TextLine {
                val corners = listOf(
                    Pt(left, 0f),
                    Pt(left + 100f, 0f),
                    Pt(left + 100f, height),
                    Pt(left, height),
                )
                return TextLine(
                    corners.map { p ->
                        Pt(
                            400f + (cosine * p.x - sine * p.y).toFloat(),
                            400f + (sine * p.x + cosine * p.y).toFloat(),
                        )
                    },
                    1f,
                ).apply { this.text = text }
            }

            val right = column(110f, if (degrees > 0) 600f else 240f, "first")
            val left = column(0f, if (degrees > 0) 240f else 600f, "second")
            assertTrue(right.quad.map { it.x }.average() < left.quad.map { it.x }.average())
            for (input in listOf(listOf(right, left), listOf(left, right))) {
                val region = Grouping.group(input).single()
                assertEquals("v", region.direction)
                assertEquals(listOf(right, left), region.lines)
                assertEquals("firstsecond", region.sourceText)
            }
        }
    }

    @Test
    fun readsDoubleDeckerVerticalBubbleUpperTierThenLowerTier() {
        fun rect(x0: Float, y0: Float, x1: Float, y1: Float, text: String) = TextLine(
            listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)),
            1f,
        ).apply { this.text = text }

        val upperRight = rect(137.17f, 421.55f, 165.95f, 525.33f, "first")
        val upperLeft = rect(112.09f, 423.03f, 136.35f, 523.85f, "second")
        val lowerRight = rect(171.44f, 537.07f, 205.12f, 662.93f, "third")
        val lowerMid = rect(137.05f, 515.17f, 170.76f, 642.64f, "fourth")
        val lowerLeft = rect(108.74f, 533.74f, 133.45f, 674.07f, "fifth")

        val expected = listOf(upperRight, upperLeft, lowerRight, lowerMid, lowerLeft)
        val inputs = permutations(expected)
        assertEquals(120, inputs.size)
        for (input in inputs) {
            val region = Grouping.group(input).single()
            assertEquals("v", region.direction)
            assertEquals(expected, region.lines)
            assertEquals("firstsecondthirdfourthfifth", region.sourceText)
        }
    }

    @Test
    fun staggeredNonOverlappingVerticalColumnsStillReadRightToLeft() {
        fun rect(x0: Float, y0: Float, x1: Float, y1: Float, text: String) = TextLine(
            listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)),
            1f,
        ).apply { this.text = text }

        // Three vertical columns (w=120, h=260) in one region where the left column forms
        // a separate vertical tier (<25% Y overlap with the right two columns) yet has no
        // horizontal overlap with them. Reading order must remain right-to-left.
        val right = rect(490f, 296f, 610f, 556f, "first")
        val mid = rect(260f, 296f, 380f, 556f, "second")
        val left = rect(110f, 100f, 230f, 360f, "third")
        assertTrue(230f < 260f)
        val expected = listOf(right, mid, left)
        for (input in permutations(expected)) {
            val region = Grouping.group(input).single()
            assertEquals("v", region.direction)
            assertEquals(expected, region.lines)
            assertEquals("firstsecondthird", region.sourceText)
        }
    }

    @Test
    fun splitColumnAlongsideShorterNeighborColumnDoesNotInterleaveColumns() {
        fun rect(x0: Float, y0: Float, x1: Float, y1: Float, text: String) = TextLine(
            listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)),
            1f,
        ).apply { this.text = text }

        // Right column splits vertically while left column ends above rightBottom (MST distances 65/55, std=5 < 14).
        val rightTop = rect(100f, 0f, 130f, 60f, "そうだ")
        val rightBottom = rect(100f, 65f, 130f, 135f, "ね！")
        val leftShort = rect(45f, 0f, 75f, 60f, "うん")
        val expectedRightSplit = listOf(rightTop, rightBottom, leftShort)
        for (input in permutations(expectedRightSplit)) {
            val region = Grouping.group(input).single()
            assertEquals("v", region.direction)
            assertEquals(expectedRightSplit, region.lines)
            assertEquals("そうだね！うん", region.sourceText)
        }

        // Symmetric: left column starts higher and splits vertically while right column starts lower.
        val rightLower = rect(100f, 65f, 130f, 135f, "えっ")
        val leftTop = rect(45f, 0f, 75f, 60f, "ほんと")
        val leftBottom = rect(45f, 65f, 75f, 135f, "なの？")
        val expectedLeftSplit = listOf(rightLower, leftTop, leftBottom)
        for (input in permutations(expectedLeftSplit)) {
            val region = Grouping.group(input).single()
            assertEquals("v", region.direction)
            assertEquals(expectedLeftSplit, region.lines)
            assertEquals("えっほんとなの？", region.sourceText)
        }
    }

    private fun <T> permutations(items: List<T>): List<List<T>> {
        if (items.size <= 1) return listOf(items)
        return items.indices.flatMap { index ->
            val rest = items.filterIndexed { i, _ -> i != index }
            permutations(rest).map { listOf(items[index]) + it }
        }
    }

    @Test
    fun matchesMitGrouping() {
        for (page in GroupingFixture.pages) {
            val lines = page.lines.map { TextLine(it, 1f) }
            val regions = Grouping.group(lines)

            assertEquals("${page.name}：區域數", page.regions.size, regions.size)

            val cmp = compareBy<IntArray>({ it[0] }, { it[1] }, { it[2] }, { it[3] })
            val got = regions.map {
                intArrayOf(it.x0.toInt(), it.y0.toInt(), it.x1.toInt(), it.y1.toInt(), it.angle.roundToInt())
            }.sortedWith(cmp)
            val exp = page.regions.sortedWith(cmp)

            for (i in exp.indices) {
                for (k in 0..3) {
                    assertTrue(
                        "${page.name} 區域[$i] 座標$k：期望 ${exp[i][k]} 得 ${got[i][k]}",
                        abs(exp[i][k] - got[i][k]) <= 2,
                    )
                }
                assertTrue(
                    "${page.name} 區域[$i] 角度：期望 ${exp[i][4]} 得 ${got[i][4]}",
                    abs(exp[i][4] - got[i][4]) <= 1,
                )
            }
        }
    }
}
