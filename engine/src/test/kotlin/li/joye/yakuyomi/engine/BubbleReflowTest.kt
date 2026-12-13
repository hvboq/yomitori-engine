package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class BubbleReflowTest {
    private val left = PixelBounds(20, 20, 190, 260)
    private val right = PixelBounds(250, 20, 420, 260)
    private val columns = listOf(
        ReflowColumn(0, PixelBounds(120, 60, 150, 200), "잠시만 기다려"),
        ReflowColumn(1, PixelBounds(70, 60, 100, 180), "주세요"),
        ReflowColumn(2, PixelBounds(350, 60, 380, 230), "내일도 잘"),
        ReflowColumn(3, PixelBounds(300, 60, 330, 210), "부탁드립니다"),
    )
    private fun contains(a: PixelBounds, b: PixelBounds) =
        b.left >= a.left && b.right <= a.right && b.top >= a.top && b.bottom <= a.bottom
    private fun intersects(a: PixelBounds, b: PixelBounds) =
        a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
    private fun plan(
        input: List<ReflowColumn> = columns,
        bubbles: List<PixelBounds> = listOf(left, right),
        other: Map<Int, PixelBounds> = emptyMap(),
        art: List<PixelBounds> = emptyList(),
    ) = planBubbleReflow(input, input.associate { it.index to it.bounds } + other, 460, 300) { box ->
        bubbles.any { contains(it, box) } && art.none { intersects(it, box) }
    }

    @Test fun combinesOnlyColumnsInTheSameClearEnclosedBandInRightToLeftOrder() {
        val plans = plan()
        assertEquals(2, plans.size)
        val first = plans.single { 0 in it.members }
        val second = plans.single { 2 in it.members }
        assertEquals(setOf(0, 1), first.members)
        assertEquals("잠시만 기다려 주세요", first.text)
        assertEquals(setOf(2, 3), second.members)
        assertEquals("내일도 잘 부탁드립니다", second.text)
        assertTrue(contains(left, first.bounds))
        assertTrue(contains(right, second.bounds))
        assertTrue(first.bounds.width > 4 * columns[0].bounds.width)
        assertTrue(!intersects(first.bounds, second.bounds))
    }

    @Test fun closeColumnsSeparatedByABalloonWallAreNeverMerged() {
        val input = listOf(
            ReflowColumn(0, PixelBounds(80, 60, 110, 200), "첫 대사"),
            ReflowColumn(1, PixelBounds(145, 60, 175, 200), "다른 대사"),
        )
        val plans = plan(input, listOf(PixelBounds(20, 20, 125, 260), PixelBounds(130, 20, 230, 260)))
        assertEquals(2, plans.size)
        assertTrue(plans.all { it.members.size == 1 })
        assertTrue(!intersects(plans[0].bounds, plans[1].bounds))
    }

    @Test fun protectedOrOtherTranslationBetweenColumnsPreventsExpansionAcrossIt() {
        val obstacle = PixelBounds(106, 50, 116, 220)
        assertTrue(plan(columns.take(2), other = mapOf(99 to obstacle)).isEmpty())
    }

    @Test fun anOverlappingOriginalRegionPreventsReflowEvenOnWhitePixels() {
        val obstacle = PixelBounds(125, 70, 140, 110)
        assertTrue(plan(listOf(columns[0]), other = mapOf(99 to obstacle)).isEmpty())
    }

    @Test fun openWhitePageAndDarkOrUncertainBackgroundsUseOriginalLayout() {
        assertTrue(plan(columns.take(2), bubbles = listOf(PixelBounds(0, 0, 460, 300))).isEmpty())
        assertTrue(plan(columns.take(2), bubbles = emptyList()).isEmpty())
        assertTrue(plan(columns.take(2), art = columns.take(2).map { it.bounds }).isEmpty())
    }

    @Test fun artworkWithinTheSearchBandIsNeverInsideTheChosenArea() {
        val art = PixelBounds(40, 80, 60, 100)
        val plans = plan(columns.take(2), art = listOf(art))
        assertTrue(plans.isNotEmpty())
        assertTrue(plans.none { intersects(it.bounds, art) })
    }

    @Test fun reflowPreservesAllTranslatedContentIncludingExplicitParagraphsAndEmoji() {
        val first = columns[0].copy(text = "안녕\n\n👩‍💻")
        val second = columns[1].copy(text = "좋아요 ❤️")
        val plans = plan(listOf(first, second))
        assertEquals("안녕\n\n👩‍💻 좋아요 ❤️", plans.single().text)
        assertEquals("안녕\n\n👩‍💻", first.text)
        assertEquals("좋아요 ❤️", second.text)
    }

    @Test fun ovalBalloonUsesWiderMiddleButEveryChosenPixelRemainsClear() {
        val source = ReflowColumn(0, PixelBounds(134, 78, 166, 222), "……너는,")
        fun clear(box: PixelBounds): Boolean = (box.top until box.bottom).all { y ->
            (box.left until box.right).all { x ->
                val dx = (x - 150.0) / 95.0
                val dy = (y - 150.0) / 100.0
                dx * dx + dy * dy < 1.0
            }
        }
        val area = planBubbleReflow(listOf(source), mapOf(0 to source.bounds), 300, 300, ::clear).single()
        assertTrue(area.bounds.width > 140)
        assertTrue(area.bounds.top > source.bounds.top)
        assertTrue(area.bounds.bottom < source.bounds.bottom)
        assertTrue(clear(area.bounds))
        assertEquals(source.text, area.text)
    }

    @Test fun shorterBandsCannotBypassArtworkOrProtectedPixelsInsideTheOriginalSourceBox() {
        val source = ReflowColumn(0, PixelBounds(100, 60, 173, 158), "네, 아버님")
        val bubble = PixelBounds(50, 20, 230, 230)
        assertTrue(plan(listOf(source), listOf(bubble)).isNotEmpty())
        // A narrow centre band could omit this top corner; source evidence still must be clear.
        val corner = PixelBounds(105, 62, 115, 72)
        assertTrue(plan(listOf(source), listOf(bubble), art = listOf(corner)).isEmpty())
        assertTrue(plan(listOf(source), listOf(bubble), other = mapOf(99 to corner)).isEmpty())
    }

    @Test fun isReflowClearWhiteMatchesWarmWhiteAndDigitalScanBounds() {
        fun argb(a: Int, r: Int, g: Int, b: Int): Int =
            ((a and 255) shl 24) or ((r and 255) shl 16) or ((g and 255) shl 8) or (b and 255)

        assertEquals(245, REFLOW_WHITE_MIN_CHANNEL)
        assertEquals(8, REFLOW_WHITE_MAX_CHROMA)

        assertTrue(isReflowClearWhite(0xFFFFFFFF.toInt()))
        assertTrue(isReflowClearWhite(argb(255, 245, 245, 245)))
        assertTrue(isReflowClearWhite(argb(255, 252, 250, 245)))
        assertTrue(isReflowClearWhite(argb(255, 245, 253, 248)))
        assertTrue(isReflowClearWhite(argb(255, 251, 249, 245)))
        assertTrue(isReflowClearWhite(argb(255, 246, 247, 248)))

        assertFalse(isReflowClearWhite(argb(255, 244, 244, 244)))
        assertFalse(isReflowClearWhite(argb(255, 255, 246, 245)))
        assertFalse(isReflowClearWhite(argb(255, 254, 245, 245)))
        assertFalse(isReflowClearWhite(argb(255, 250, 232, 160)))
        assertFalse(isReflowClearWhite(0xFFFFF0D0.toInt()))
        assertFalse(isReflowClearWhite(argb(255, 220, 220, 220)))
        assertFalse(isReflowClearWhite(0xFEFFFFFF.toInt()))
        assertFalse(isReflowClearWhite(0x00FFFFFF))
    }

    @Test fun chunkedReflowClearScannerMatchesOneColumnAdapterAcrossBalloonsObstaclesAndOvals() {
        fun tiledScanner(
            grid: IntArray,
            pageWidth: Int,
            tilePixels: Int,
        ): ReflowClearScanner {
            val buf = IntArray(tilePixels)
            return object : ReflowClearScanner {
                override fun isRectClear(box: PixelBounds): Boolean {
                    val w = box.width
                    val h = box.bottom - box.top
                    if (w <= 0 || h <= 0) return true
                    val scanBuf = if (w > buf.size) IntArray(w) else buf
                    val rowsPerChunk = maxOf(1, scanBuf.size / w)
                    var y = box.top
                    while (y < box.bottom) {
                        val rows = minOf(rowsPerChunk, box.bottom - y)
                        for (dy in 0 until rows) {
                            System.arraycopy(grid, (y + dy) * pageWidth + box.left, scanBuf, dy * w, w)
                        }
                        for (i in 0 until w * rows) {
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
                    while (effectiveMinX > minX && !isBlockedX(effectiveMinX - 1)) effectiveMinX--
                    val bandH = bottom - top
                    if (bandH <= 0 || effectiveMinX >= startX) return WallScan(effectiveMinX, hitWall = false)
                    if (bandH > buf.size) {
                        var x = startX - 1
                        while (x >= effectiveMinX) {
                            var y = top
                            while (y < bottom) {
                                val rows = minOf(buf.size, bottom - y)
                                for (dy in 0 until rows) buf[dy] = grid[(y + dy) * pageWidth + x]
                                for (i in 0 until rows) if (!isReflowClearWhite(buf[i])) return WallScan(x + 1, true)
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
                        for (dy in 0 until bandH) {
                            System.arraycopy(grid, (top + dy) * pageWidth + chunkLeft, buf, dy * w, w)
                        }
                        for (dx in w - 1 downTo 0) {
                            var idx = dx
                            for (dy in 0 until bandH) {
                                if (!isReflowClearWhite(buf[idx])) return WallScan(chunkLeft + dx + 1, hitWall = true)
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
                    while (effectiveMaxX < maxX && !isBlockedX(effectiveMaxX)) effectiveMaxX++
                    val bandH = bottom - top
                    if (bandH <= 0 || effectiveMaxX <= startX) return WallScan(effectiveMaxX, hitWall = false)
                    if (bandH > buf.size) {
                        var x = startX
                        while (x < effectiveMaxX) {
                            var y = top
                            while (y < bottom) {
                                val rows = minOf(buf.size, bottom - y)
                                for (dy in 0 until rows) buf[dy] = grid[(y + dy) * pageWidth + x]
                                for (i in 0 until rows) if (!isReflowClearWhite(buf[i])) return WallScan(x, true)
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
                        for (dy in 0 until bandH) {
                            System.arraycopy(grid, (top + dy) * pageWidth + leftEdge, buf, dy * w, w)
                        }
                        for (dx in 0 until w) {
                            var idx = dx
                            for (dy in 0 until bandH) {
                                if (!isReflowClearWhite(buf[idx])) return WallScan(leftEdge + dx, hitWall = true)
                                idx += w
                            }
                        }
                        leftEdge += w
                    }
                    return WallScan(effectiveMaxX, hitWall = false)
                }
            }
        }

        // 1. Multi-column balloons + artwork spot + obstacle with both normal and ultra-small tile budgets.
        val pageW = 460
        val pageH = 300
        val grid = IntArray(pageW * pageH) { 0xFF000000.toInt() }
        val artSpot = PixelBounds(40, 80, 60, 100)
        for (bubble in listOf(left, right)) {
            for (y in bubble.top until bubble.bottom) {
                for (x in bubble.left until bubble.right) {
                    grid[y * pageW + x] = 0xFFFFFFFF.toInt()
                }
            }
        }
        for (y in artSpot.top until artSpot.bottom) {
            for (x in artSpot.left until artSpot.right) {
                grid[y * pageW + x] = 0xFF404040.toInt()
            }
        }
        fun pixelClear(box: PixelBounds): Boolean = (box.top until box.bottom).all { y ->
            (box.left until box.right).all { x -> isReflowClearWhite(grid[y * pageW + x]) }
        }
        val baseObstacles = columns.associate { it.index to it.bounds } + (99 to PixelBounds(336, 90, 344, 150))
        val expected = planBubbleReflow(columns, baseObstacles, pageW, pageH, ::pixelClear)
        for (tileBudget in listOf(32, 256, 65_536)) {
            val scanner = tiledScanner(grid, pageW, tileBudget)
            val actual = planBubbleReflow(columns, baseObstacles, pageW, pageH, scanner)
            assertEquals("Tile budget $tileBudget diverged from 1-column reference", expected, actual)
            // Degenerate zero-height band must never crash.
            assertEquals(WallScan(10, false), scanner.scanLeft(20, 10, 50, 50) { false })
            assertEquals(WallScan(30, false), scanner.scanRight(20, 30, 50, 50) { false })
        }

        // 2. Oval balloon exact parity.
        val ovalW = 300
        val ovalH = 300
        val ovalGrid = IntArray(ovalW * ovalH) { 0xFF101010.toInt() }
        for (y in 0 until ovalH) {
            for (x in 0 until ovalW) {
                val dx = (x - 150.0) / 95.0
                val dy = (y - 150.0) / 100.0
                if (dx * dx + dy * dy < 1.0) ovalGrid[y * ovalW + x] = 0xFFFAF9F7.toInt()
            }
        }
        val ovalSource = ReflowColumn(0, PixelBounds(134, 78, 166, 222), "……너는,")
        val ovalExpected = planBubbleReflow(listOf(ovalSource), mapOf(0 to ovalSource.bounds), ovalW, ovalH) { box ->
            (box.top until box.bottom).all { y ->
                (box.left until box.right).all { x -> isReflowClearWhite(ovalGrid[y * ovalW + x]) }
            }
        }
        for (tileBudget in listOf(48, 1024, 65_536)) {
            val ovalActual = planBubbleReflow(
                listOf(ovalSource),
                mapOf(0 to ovalSource.bounds),
                ovalW,
                ovalH,
                tiledScanner(ovalGrid, ovalW, tileBudget),
            )
            assertEquals("Oval parity failed for tile budget $tileBudget", ovalExpected, ovalActual)
        }
    }

    @Test fun tallOvalPrefersLargerUsableAreaOverNarrowPancakeBand() {
        val source = ReflowColumn(0, PixelBounds(120, 40, 150, 280), "긴 대사도 보기 좋은 높이를 유지합니다")
        // height = 240: trim=0 -> H=240, trim=30 -> H=180, trim=60 -> H=120.
        // Mock scanner gives width=160 at trim=30 (area 28,800) vs width=170 at trim=60 (area 20,400).
        val scanner = object : ReflowClearScanner {
            override fun isRectClear(box: PixelBounds): Boolean = true
            private fun halfSpan(top: Int, bottom: Int): Int {
                val h = bottom - top
                return when {
                    h >= 220 -> 20
                    h >= 160 -> 80
                    else -> 85
                }
            }
            override fun scanLeft(startX: Int, minX: Int, top: Int, bottom: Int, isBlockedX: (Int) -> Boolean): WallScan {
                return WallScan(startX - halfSpan(top, bottom), hitWall = true)
            }
            override fun scanRight(startX: Int, maxX: Int, top: Int, bottom: Int, isBlockedX: (Int) -> Boolean): WallScan {
                return WallScan(startX + halfSpan(top, bottom), hitWall = true)
            }
        }
        val area = planBubbleReflow(listOf(source), mapOf(0 to source.bounds), 300, 320, scanner).single()
        // inset = (30 / 8).coerceIn(8, 16) = 8 -> area width = (150+80 - 8) - (120-80 + 8) = 174, height = 180 - 16 = 164.
        assertEquals(164, area.bounds.bottom - area.bounds.top)
        assertTrue(area.bounds.width * (area.bounds.bottom - area.bounds.top) > 25_000)
    }
}
