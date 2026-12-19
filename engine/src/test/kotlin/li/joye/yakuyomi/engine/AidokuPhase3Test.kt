package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class AidokuPhase3Test {

    /** Pure-JVM deterministic measurer (Hangul/CJK = 100u, ASCII/space = 50u/30u at reference 100). */
    private class DeterministicMeasurer : AidokuTextMeasurer {
        override fun metrics(): AidokuFontMetrics = AidokuFontMetrics(ascent = 0.85, descent = 0.15)
        override fun spaceWidth(bold: Boolean): Double = if (bold) 32.0 else 30.0
        private fun charWidth(cp: Int, bold: Boolean): Double {
            val scale = if (bold) 1.05 else 1.0
            val base = when {
                cp == ' '.code -> 30.0
                cp < 0x80 -> 55.0
                else -> 100.0
            }
            return base * scale
        }

        override fun measureWidth(text: String, bold: Boolean): Double {
            var sum = 0.0
            var i = 0
            while (i < text.length) {
                val cp = text.codePointAt(i)
                sum += charWidth(cp, bold)
                i += Character.charCount(cp)
            }
            return sum
        }

        override fun measureWidthAtSize(text: String, size: Double, bold: Boolean): Double =
            measureWidth(text, bold) * (size / AidokuTextMeasurer.REFERENCE_SIZE)

        override fun leadingCarets(text: String, clusters: List<String>, bold: Boolean): DoubleArray {
            val offsets = DoubleArray(clusters.size + 1)
            var acc = 0.0
            for (i in clusters.indices) {
                acc += measureWidth(clusters[i], bold)
                offsets[i + 1] = acc
            }
            return offsets
        }
    }

    private fun line(
        id: Int,
        x0: Double,
        y0: Double,
        x1: Double,
        y1: Double,
        text: String = "こんにちは",
        vertical: Boolean = true,
        polygon: List<Pt>? = null,
    ): AidokuLine {
        val r = AidokuRect(x0, y0, x1, y1)
        return AidokuLine(id, polygon ?: r.corners(), r, vertical, 0.99f, text, 0.99f)
    }

    private fun block(
        id: Int,
        x0: Double,
        y0: Double,
        x1: Double,
        y1: Double,
        source: String = "こんにちは",
        translation: String? = "안녕하세요",
        vertical: Boolean = true,
        role: AidokuRole = AidokuRole.DIALOGUE,
        balloon: AidokuRect? = null,
        detectedBalloon: AidokuRect? = null,
        style: AidokuBlockStyle? = null,
        rows: AidokuRowSpans? = null,
        panel: AidokuRect? = null,
        readingOrder: Int = id,
        lines: List<AidokuLine>? = null,
    ): AidokuBlock {
        val r = AidokuRect(x0, y0, x1, y1)
        return AidokuBlock(
            id = id,
            lines = lines ?: listOf(line(id, x0, y0, x1, y1, source, vertical)),
            bounds = r,
            polygon = r.corners(),
            vertical = vertical,
            readingOrder = readingOrder,
            sourceText = source,
            role = role,
            translation = translation,
            balloon = balloon,
            detectedBalloon = detectedBalloon,
            panel = panel,
            style = style,
            rows = rows,
        )
    }

    @Test
    fun fontFitSearchReturnsExactQuarterPixelBoundary() {
        val best = AidokuFontFitSearch.largestFitting(10.0, 50.0) { it <= 23.80 }
        assertEquals(23.75, best!!, 1e-9)
        assertNull(AidokuFontFitSearch.largestFitting(10.0, 50.0) { it <= 9.0 })
        assertNull(AidokuFontFitSearch.largestFitting(0.0, 50.0) { true })
        assertNull(AidokuFontFitSearch.largestFitting(20.0, 10.0) { true })
    }

    @Test
    fun cohortSnapsGroupsAndProtectsVerticalMembers() {
        val b0 = block(0, 10.0, 10.0, 60.0, 110.0, vertical = true)
        val b1 = block(1, 80.0, 10.0, 130.0, 110.0, vertical = true)
        val b2 = block(2, 160.0, 10.0, 260.0, 50.0, vertical = false)
        val b3 = block(3, 300.0, 10.0, 350.0, 60.0, vertical = false)
        // 20.0 and 21.0 snap within 1.08x -> median 20.5; 24.0 chains within 1.22x; 60.0 stays alone.
        val plan = AidokuCohort.plan(
            blocks = listOf(b0, b1, b2, b3),
            raw = listOf(20.0, 21.0, 24.0, 60.0),
            capRatio = { 1.35 },
            floorPixels = 10.0,
        )
        assertEquals(20.5, plan.sources[0], 1e-9)
        assertEquals(20.5, plan.sources[1], 1e-9)
        assertEquals(1, plan.cohorts.size)
        assertEquals(setOf(0, 1, 2), plan.cohorts[0].toSet())
        assertEquals(60.0 * 1.35, plan.caps[3], 1e-9)

        // Vertical guard prevents a tiny horizontal fit from crushing vertical members past 0.95x.
        val low = AidokuCohort.lowestFit(
            fits = listOf(40.0, 42.0, 20.0),
            vertical = listOf(true, true, false),
        )!!
        assertEquals(40.0 * AidokuCohort.VERTICAL_GUARD, low, 1e-9)

        assertEquals(30.0, AidokuCohort.familySize(40.0, listOf(30.0, 35.0, 38.0))!!, 1e-9)
        assertEquals(34.0, AidokuCohort.familySize(40.0, listOf(30.0, 34.0, 38.0), share = 0.66)!!, 1e-9)
    }

    @Test
    fun displayTextAndMeasuredTextApplyKoreanTypographyAndKinsoku() {
        assertEquals("안녕! 뭐야? 좋아~ 그치, 그래.", AidokuDisplayText.displayText("안녕！ 뭐야？ 좋아～ 그치、 그래。"))
        assertEquals("안 녕", AidokuDisplayText.displayText("안<br/>녕"))
        assertEquals("못 참겠어…", AidokuDisplayText.displayText("못 참겠어…っ"))
        assertEquals("좋아~", AidokuDisplayText.displayText("좋아ーー"))
        assertEquals("중에 숨기고", AidokuDisplayText.displayText("중에/숨기고"))
        assertEquals("1/2", AidokuDisplayText.displayText("1/2"))

        val measurer = DeterministicMeasurer()
        val text = AidokuMeasuredText.build("못 할 것 같다!", measurer, bold = false)
        assertTrue(text.paragraphs[0].any { it.couplesPrevious })
        val wrapped = text.wrap { 350.0 }
        assertTrue(wrapped.lines.size >= 2)
        // Closing punctuation stays glued with previous word.
        assertFalse(wrapped.lines.any { it.trim().startsWith("!") })

        // Long word breakFlags: lone trailing syllable prevented under strict, allowed under relaxed.
        val chars = textClusters("가나다라")
        val flags = AidokuMeasuredText.breakFlags(chars)
        assertTrue((flags[3].toInt() and 1) != 0)
        assertTrue((flags[3].toInt() and 2) == 0)
    }

    @Test
    fun layoutPlacesBalloonsCohortsVerticalRotationShoutAndOverrides() {
        val measurer = DeterministicMeasurer()
        val balloonA = AidokuRect(40.0, 40.0, 260.0, 260.0)
        val balloonB = AidokuRect(300.0, 40.0, 520.0, 260.0)
        val b0 = block(
            0, 100.0, 80.0, 190.0, 220.0,
            translation = "오늘 날씨 좋다!",
            balloon = balloonA,
            detectedBalloon = balloonA,
            style = AidokuBlockStyle(24.0, false, AidokuRGB.BLACK, null, 0.0),
        )
        val b1 = block(
            1, 360.0, 80.0, 450.0, 220.0,
            translation = "응, 정말!",
            balloon = balloonB,
            detectedBalloon = balloonB,
            style = AidokuBlockStyle(24.0, false, AidokuRGB.BLACK, null, 0.0),
        )
        val placed = AidokuLayout.place(listOf(b0, b1), 600.0, 800.0, measurer)
        assertEquals(2, placed.size)
        // Cohort keeps both blocks near the same size, centered in their detected balloons.
        assertEquals(placed[0].fontPixels, placed[1].fontPixels, 0.01)
        assertTrue(balloonA.containsRect(placed[0].frame.insetByOrNull(0.5, 0.5)))
        assertTrue(balloonB.containsRect(placed[1].frame.insetByOrNull(0.5, 0.5)))

        // Shout >= 5.5% of page width outside detected balloon keeps 1.0x cap (not 1.35x).
        val shoutBlock = block(
            2, 100.0, 400.0, 280.0, 500.0,
            source = "ぶち",
            translation = "쾅!",
            balloon = AidokuRect(50.0, 350.0, 450.0, 600.0),
            detectedBalloon = null,
            style = AidokuBlockStyle(40.0, true, AidokuRGB.BLACK, null, 0.0),
        )
        assertTrue(AidokuLayout.isShout(shoutBlock, 600.0))
        assertEquals(1.0, AidokuLayout.capRatio(shoutBlock, 600.0), 1e-9)

        // Rotated block keeps source angle when tilt >= 2.5 deg.
        val rad = 12.0 * PI / 180.0
        val c = cos(rad)
        val s = sin(rad)
        val quad = listOf(-80.0 to -20.0, 80.0 to -20.0, 80.0 to 20.0, -80.0 to 20.0)
            .map { (dx, dy) -> Pt((300.0 + dx * c - dy * s).toFloat(), (650.0 + dx * s + dy * c).toFloat()) }
        val rotBlock = block(
            3, 220.0, 620.0, 380.0, 680.0,
            source = "すごい",
            translation = "대단해!",
            vertical = false,
            balloon = AidokuRect(180.0, 580.0, 420.0, 720.0),
            style = AidokuBlockStyle(22.0, false, AidokuRGB.BLACK, null, 0.0),
            lines = listOf(line(3, 220.0, 620.0, 380.0, 680.0, "すごい", false, quad)),
        )
        val rotPlaced = AidokuLayout.place(listOf(rotBlock), 600.0, 800.0, measurer).single()
        assertNotNull(rotPlaced.angle)
        assertEquals(rad, rotPlaced.angle!!, 1e-4)

        // RenderConfig fontSizeMax / fontSizeMin override + HORIZONTAL disables keepsColumn.
        val cappedCfg = RenderConfig(fontSizeMin = 12, fontSizeMax = 18, orientation = TextOrientation.HORIZONTAL)
        val capped = AidokuLayout.place(listOf(b0), 600.0, 800.0, measurer, renderConfig = cappedCfg).single()
        assertTrue(capped.fontPixels in 12.0..18.0)
        assertFalse(capped.vertical)

        // Fixed obstacle avoids overlap with protected region.
        val obstacle = AidokuRect(100.0, 100.0, 200.0, 200.0)
        val avoided = AidokuLayout.place(
            listOf(b0), 600.0, 800.0, measurer, fixedObstacles = listOf(obstacle),
        ).single()
        assertFalse(avoided.bounds.intersects(obstacle.insetBy(1.0, 1.0)))
    }

    @Test
    fun painterLegibilityBusyGroundHouseOutlineAndVerticalFormsMatchAidoku() {
        assertTrue(AidokuPainter.contrast(AidokuRGB.BLACK, AidokuRGB.WHITE) > 20.0)
        assertEquals("︙﹁﹂︑︒", AidokuPainter.verticalForms("...「」、。"))

        // House outline picks majority bucket; ties pick lower key.
        val outlined1 = block(0, 0.0, 0.0, 50.0, 50.0, style = AidokuBlockStyle(20.0, false, AidokuRGB.BLACK, AidokuRGB.WHITE, 2.0))
        val outlined2 = block(1, 0.0, 0.0, 50.0, 50.0, style = AidokuBlockStyle(20.0, false, AidokuRGB.BLACK, AidokuRGB.WHITE, 2.0))
        val outlined3 = block(2, 0.0, 0.0, 50.0, 50.0, style = AidokuBlockStyle(20.0, false, AidokuRGB.WHITE, AidokuRGB.BLACK, 2.0))
        assertEquals(AidokuRGB.WHITE, AidokuPainter.houseOutline(listOf(outlined1, outlined2, outlined3)))

        // Black-on-black gets white halo.
        val lowContrast = AidokuPainter.legibleStyle(
            block = block(0, 0.0, 0.0, 100.0, 100.0, style = AidokuBlockStyle(24.0, false, AidokuRGB.BLACK, null, 0.0)),
            fontPixels = 24.0,
            background = AidokuRGB(10, 10, 10),
        )
        assertEquals(AidokuRGB.WHITE, lowContrast.stroke)
        assertTrue(lowContrast.strokeWidth >= 2.0)

        // Blended outline (< 2.4 contrast with fill) is replaced with contrasting edge.
        val blended = AidokuPainter.legibleStyle(
            block = block(0, 0.0, 0.0, 100.0, 100.0, style = AidokuBlockStyle(24.0, false, AidokuRGB(220, 40, 40), AidokuRGB(240, 140, 140), 3.0)),
            fontPixels = 24.0,
            background = AidokuRGB.WHITE,
        )
        assertNotNull(blended.stroke)
        assertTrue(AidokuPainter.contrast(blended.fill, blended.stroke!!) >= AidokuPainter.BLENDED_OUTLINE)

        // Busy checkerboard ground around free text forces a halo even on light background.
        val w = 120
        val h = 120
        val checker = IntArray(w * h) { idx ->
            val x = idx % w
            val y = idx / w
            if (((x / 2) + (y / 2)) % 2 == 0) 0xFFFFFFFF.toInt() else 0xFF000000.toInt()
        }
        val src = ArrayAidokuPixelSource(w, h, checker)
        val frame = AidokuRect(30.0, 40.0, 90.0, 80.0)
        assertTrue(AidokuPainter.busy(src, frame, 24.0, listOf(frame)))
        val freeBlock = block(0, 30.0, 40.0, 90.0, 80.0, style = AidokuBlockStyle(24.0, false, AidokuRGB.BLACK, null, 0.0))
        val rec = AidokuPainter.records(src, listOf(freeBlock), listOf(AidokuPlacedText(0, frame, 24.0, false, listOf("안녕")))).single()
        assertNotNull(rec.stroke)
        assertTrue(rec.strokeWidth >= 2.0)

        // fontBorder=false clears layout stroke width and painter stroke on high-contrast ground.
        assertEquals(0.0, AidokuLayout.strokeWidth(freeBlock, 24.0, RenderConfig(fontBorder = false)), 1e-9)
        val noBorderRec = AidokuPainter.legibleStyle(
            block = freeBlock, fontPixels = 24.0, background = AidokuRGB.WHITE, renderConfig = RenderConfig(fontBorder = false),
        )
        assertEquals(0.0, noBorderRec.strokeWidth, 1e-9)
    }

    @Test
    fun replyGuardDecodesEscapesRejectsUntranslatedJapaneseAndCapsClusters() {
        assertEquals("깨\n줘", AidokuReplyGuard.decodingLeakedEscapes("\\uae68\\n줘"))
        assertEquals("\\uae68", AidokuReplyGuard.decodingLeakedEscapes("\\uae68", source = "\\uae68"))
        assertEquals("a\\\\nb", AidokuReplyGuard.decodingLeakedEscapes("a\\\\nb"))
        assertEquals("\\name", AidokuReplyGuard.decodingLeakedEscapes("\\name"))
        assertTrue(AidokuTranslationLengthCap.copiesSource("こん にちは", "こんにちは"))
        assertFalse(AidokuTranslationLengthCap.copiesSource("……!?", "……!?"))
        assertTrue(
            AidokuReplyText.isUntranslatedJapaneseReply(
                "これはとても長い日本語のセリフですが翻訳されていませんね。",
                "これはとても長い日本語のセリフですが翻訳されていませんね!",
                "ko",
            ),
        )
        assertFalse(AidokuReplyText.isUntranslatedJapaneseReply("こんにちは", "안녕하세요", "ko"))
        assertEquals(256, AidokuTranslationLengthCap.limit("안녕"))
        val longReply = "가".repeat(500)
        assertEquals(256, AidokuTranslationLengthCap.capped(longReply, "안녕").length)
        assertEquals(4096, AidokuTranslationLengthCap.limit("가".repeat(1000)))
    }
}
