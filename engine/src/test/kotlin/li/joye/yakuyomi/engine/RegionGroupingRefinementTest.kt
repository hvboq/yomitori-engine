package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.util.concurrent.CancellationException

class RegionGroupingRefinementTest {
    @Test fun suppressesAttachedHorizontalFuriganaWithinSafeInpaintPad() {
        val ruby = line(x0 = 104f, y0 = 47.1f, x1 = 152f, y1 = 55.5f, dir = "h", text = "あさ")
        val parent = line(x0 = 100f, y0 = 56.0f, x1 = 190f, y1 = 80.0f, dir = "h", text = "朝日です")
        val rubyRegion = regionOf(ruby, "h")
        val parentRegion = regionOf(parent, "h")

        // parent.y0 - ruby.y0 = 8.9 <= 14 (= 16 - 2)
        val refined = suppressAttachedFuriganaRegions(listOf(rubyRegion, parentRegion), inpaintBboxPad = 16)
        assertEquals(1, refined.size)
        assertSame(parentRegion, refined.single())

        // Also supports katakana with prolonged mark and kanji iteration mark in parent.
        val kataRuby = regionOf(line(104f, 48f, 156f, 55f, "h", "カード"), "h")
        val iterParent = regionOf(line(100f, 56f, 190f, 80f, "h", "様々"), "h")
        val kataRefined = suppressAttachedFuriganaRegions(listOf(kataRuby, iterParent), inpaintBboxPad = 16)
        assertEquals(1, kataRefined.size)
        assertSame(iterParent, kataRefined.single())
    }

    @Test fun suppressesAttachedVerticalFuriganaOnRightSideWithinSafeInpaintPad() {
        val parent = regionOf(line(x0 = 100f, y0 = 100f, x1 = 128f, y1 = 220f, dir = "v", text = "今日の予定"), "v")
        val ruby = regionOf(line(x0 = 129f, y0 = 104f, x1 = 140f, y1 = 152f, dir = "v", text = "きょう"), "v")

        // ruby.x1 - parent.x1 = 12 <= 14 (= 16 - 2), rubyCross = 11 <= 28 * 0.52 = 14.56
        val refined = suppressAttachedFuriganaRegions(listOf(parent, ruby), inpaintBboxPad = 16)
        assertEquals(1, refined.size)
        assertSame(parent, refined.single())
    }

    @Test fun multiColumnParentMeasuresLineThicknessInsteadOfWholeBubbleWidth() {
        // 3-column vertical bubble (each column 28px wide, total region width 108px).
        val col1 = line(x0 = 180f, y0 = 100f, x1 = 208f, y1 = 240f, dir = "v", text = "今日の予定")
        val col2 = line(x0 = 140f, y0 = 100f, x1 = 168f, y1 = 240f, dir = "v", text = "明日も来る")
        val col3 = line(x0 = 100f, y0 = 100f, x1 = 128f, y1 = 240f, dir = "v", text = "かなだけ")
        val multiColParent = TextRegion(listOf(col1, col2, col3), "v")

        // A full-size 26px pure-kana line sitting beside/overlapping the rightmost column must NOT
        // be misclassified as furigana just because 26 <= 108 * 0.52.
        val fullSizeKana = regionOf(line(x0 = 196f, y0 = 110f, x1 = 222f, y1 = 210f, dir = "v", text = "いやあ"), "v")
        val keepFullSize = listOf(multiColParent, fullSizeKana)
        assertSame(keepFullSize, suppressAttachedFuriganaRegions(keepFullSize, inpaintBboxPad = 16))

        // Real 10px furigana attached to the right of interior kanji column 2 IS suppressed.
        val interiorRuby = regionOf(line(x0 = 169f, y0 = 104f, x1 = 179f, y1 = 152f, dir = "v", text = "あした"), "v")
        val suppressedInterior = suppressAttachedFuriganaRegions(listOf(multiColParent, interiorRuby), inpaintBboxPad = 16)
        assertEquals(1, suppressedInterior.size)
        assertSame(multiColParent, suppressedInterior.single())

        // Small kana next to the pure-kana column 3 (no kanji on col3) must NOT be suppressed.
        val nonKanjiColRuby = regionOf(line(x0 = 129f, y0 = 104f, x1 = 139f, y1 = 152f, dir = "v", text = "かな"), "v")
        val keepNonKanjiCol = listOf(multiColParent, nonKanjiColRuby)
        assertSame(keepNonKanjiCol, suppressAttachedFuriganaRegions(keepNonKanjiCol, inpaintBboxPad = 16))

        // 3-line horizontal block (each line 24px tall, total height 92px): full-size 22px kana
        // line just above line 1 must NOT be suppressed.
        val h1 = line(x0 = 100f, y0 = 100f, x1 = 240f, y1 = 124f, dir = "h", text = "朝日です")
        val h2 = line(x0 = 100f, y0 = 134f, x1 = 240f, y1 = 158f, dir = "h", text = "今日も晴れ")
        val h3 = line(x0 = 100f, y0 = 168f, x1 = 240f, y1 = 192f, dir = "h", text = "出かけよう")
        val multiLineH = TextRegion(listOf(h1, h2, h3), "h")
        val fullSizeH = regionOf(line(x0 = 110f, y0 = 86f, x1 = 190f, y1 = 108f, dir = "h", text = "あああ"), "h")
        val keepFullH = listOf(fullSizeH, multiLineH)
        assertSame(keepFullH, suppressAttachedFuriganaRegions(keepFullH, inpaintBboxPad = 16))
    }

    @Test fun furiganaNegativeControlsKeepNonRubyAndOutOfReachRegions() {
        val baseParent = regionOf(line(100f, 56f, 190f, 80f, "h", "朝日"), "h")
        val baseRuby = regionOf(line(104f, 47f, 152f, 55f, "h", "あさ"), "h")

        // Kanji inside the small line is never furigana.
        val kanjiSmall = regionOf(line(104f, 47f, 152f, 55f, "h", "朝"), "h")
        val kanjiInput = listOf(kanjiSmall, baseParent)
        assertSameList(kanjiInput, suppressAttachedFuriganaRegions(kanjiInput, inpaintBboxPad = 16))

        // Punctuation, ASCII, or digits disqualify pure-kana ruby.
        for (nonKana in listOf("あさ!", "あさ。", "abc", "123", "あ さ", "あいうえおかきくけ")) {
            val candidate = regionOf(line(104f, 47f, 152f, 55f, "h", nonKana), "h")
            val input = listOf(candidate, baseParent)
            assertSame(input, suppressAttachedFuriganaRegions(input, inpaintBboxPad = 16))
        }

        // Outside safe inpaintBboxPad erasure reach (parent.y0 - ruby.y0 = 15 > 14).
        val tooFarAbove = regionOf(line(104f, 41f, 152f, 51f, "h", "あさ"), "h")
        val tooFarInput = listOf(tooFarAbove, baseParent)
        assertSame(tooFarInput, suppressAttachedFuriganaRegions(tooFarInput, inpaintBboxPad = 16))

        // Smaller inpaintBboxPad tightens maxOutside accordingly.
        val tightPadInput = listOf(baseRuby, baseParent)
        assertSame(tightPadInput, suppressAttachedFuriganaRegions(tightPadInput, inpaintBboxPad = 8))

        // Wrong ruby side: below horizontal parent or left of vertical parent.
        val belowHorizontal = regionOf(line(104f, 81f, 152f, 89f, "h", "あさ"), "h")
        val belowInput = listOf(belowHorizontal, baseParent)
        assertSame(belowInput, suppressAttachedFuriganaRegions(belowInput, inpaintBboxPad = 16))

        val vParent = regionOf(line(100f, 100f, 128f, 220f, "v", "朝日"), "v")
        val leftOfVertical = regionOf(line(88f, 104f, 99f, 152f, "v", "あさ"), "v")
        val leftInput = listOf(vParent, leftOfVertical)
        assertSame(leftInput, suppressAttachedFuriganaRegions(leftInput, inpaintBboxPad = 16))

        // Cross-axis ratio > 0.52x (13 / 24 = 0.542 > 0.52).
        val tooTallRuby = regionOf(line(104f, 43f, 152f, 56f, "h", "あさ"), "h")
        val tallInput = listOf(tooTallRuby, baseParent)
        assertSame(tallInput, suppressAttachedFuriganaRegions(tallInput, inpaintBboxPad = 16))

        // Reading-axis containment < 80%.
        val shiftedRuby = regionOf(line(170f, 47f, 230f, 55f, "h", "あさ"), "h")
        val shiftedInput = listOf(shiftedRuby, baseParent)
        assertSame(shiftedInput, suppressAttachedFuriganaRegions(shiftedInput, inpaintBboxPad = 16))

        // Angle mismatch > 10 degrees.
        val tiltedRuby = regionOf(line(104f, 47f, 152f, 55f, "h", "あさ"), "h", angle = 15f)
        val tiltedInput = listOf(tiltedRuby, baseParent)
        assertSame(tiltedInput, suppressAttachedFuriganaRegions(tiltedInput, inpaintBboxPad = 16))

        // Parent without CJK kanji (pure kana or ASCII).
        val kanaParent = regionOf(line(100f, 56f, 190f, 80f, "h", "あさひ"), "h")
        val kanaParentInput = listOf(baseRuby, kanaParent)
        assertSame(kanaParentInput, suppressAttachedFuriganaRegions(kanaParentInput, inpaintBboxPad = 16))

        // Preserved parent or preserved ruby must never be suppressed.
        val preservedParent = regionOf(line(100f, 56f, 190f, 80f, "h", "朝日"), "h").apply { preserveOriginal = true }
        val preservedParentInput = listOf(baseRuby, preservedParent)
        assertSame(preservedParentInput, suppressAttachedFuriganaRegions(preservedParentInput, inpaintBboxPad = 16))

        val preservedRuby = regionOf(line(104f, 47f, 152f, 55f, "h", "あさ"), "h").apply { preserveOriginal = true }
        val preservedRubyInput = listOf(preservedRuby, baseParent)
        assertSame(preservedRubyInput, suppressAttachedFuriganaRegions(preservedRubyInput, inpaintBboxPad = 16))

        // Parent with any blank line is ineligible.
        val partialBlankParent = TextRegion(
            listOf(
                line(100f, 56f, 190f, 68f, "h", "朝日"),
                line(100f, 68f, 190f, 80f, "h", ""),
            ),
            "h",
        )
        val blankParentInput = listOf(baseRuby, partialBlankParent)
        assertSame(blankParentInput, suppressAttachedFuriganaRegions(blankParentInput, inpaintBboxPad = 16))

        // Valid furigana overlapping a third protected region must NOT be suppressed, because clearProtectedMask
        // prevents Inpainter from erasing pixels inside protected regions.
        val overlappingProtected = regionOf(line(100f, 45f, 130f, 56f, "h", ""), "h").apply {
            preserveOriginal = true
        }
        val protectedOverlapInput = listOf(baseRuby, baseParent, overlappingProtected)
        assertSame(protectedOverlapInput, suppressAttachedFuriganaRegions(protectedOverlapInput, inpaintBboxPad = 16))
    }

    @Test fun tiltedParentProjectsCrossThicknessAndRespectsObliqueErasureReach() {
        val angleDeg = 8f
        val rad = Math.toRadians(angleDeg.toDouble())
        val cosA = kotlin.math.cos(rad).toFloat()
        val sinA = kotlin.math.sin(rad).toFloat()
        fun tiltedRect(cx: Float, cy: Float, localDx0: Float, localDy0: Float, localDx1: Float, localDy1: Float, text: String): TextLine {
            val local = listOf(
                Pt(localDx0, localDy0),
                Pt(localDx1, localDy0),
                Pt(localDx1, localDy1),
                Pt(localDx0, localDy1),
            )
            val world = local.map { p ->
                Pt(cx + cosA * p.x - sinA * p.y, cy + sinA * p.x + cosA * p.y)
            }
            return TextLine(world, 1f).apply {
                direction = "v"
                this.text = text
            }
        }

        // 30px-wide, 300px-tall vertical kanji parent tilted +8 degrees around (200, 200).
        // Screen AABB width is ~71.46px (2.38x true 30px width), while oblique box width is 30px.
        val parentLine = tiltedRect(200f, 200f, -15f, -150f, 15f, 150f, "今日の予定を話す")
        val parent = TextRegion(listOf(parentLine), "v", angle = angleDeg, cx = 200f, cy = 200f, boxW = 30f, boxH = 300f)

        // 1) Small 12px kana sitting in the empty lower-right corner of parent's screen AABB (outside oblique expand(14))
        // must NOT be suppressed.
        val cornerRuby = regionOf(line(222f, 260f, 234f, 320f, "v", "かな"), "v", angle = angleDeg)
        val cornerInput = listOf(parent, cornerRuby)
        assertSame(cornerInput, suppressAttachedFuriganaRegions(cornerInput, inpaintBboxPad = 16))

        // 2) Full-size 30px tilted kana dialogue line next to parent must NOT be suppressed due to AABB width inflation.
        val fullDialogueLine = tiltedRect(200f, 200f, 18f, -120f, 48f, 120f, "そうだね")
        val fullDialogue = TextRegion(
            listOf(fullDialogueLine),
            "v",
            angle = angleDeg,
            cx = fullDialogueLine.quad.map { it.x }.average().toFloat(),
            cy = fullDialogueLine.quad.map { it.y }.average().toFloat(),
            boxW = 30f,
            boxH = 240f,
        )
        val dialogueInput = listOf(parent, fullDialogue)
        assertSame(dialogueInput, suppressAttachedFuriganaRegions(dialogueInput, inpaintBboxPad = 16))

        // 3) Genuine 10px furigana tightly attached along parent's tilted right edge (local x in 16..26 <= 15 + 14 = 29)
        // MUST be suppressed.
        val genuineRubyLine = tiltedRect(200f, 200f, 16f, -120f, 26f, -40f, "きょう")
        val genuineRuby = TextRegion(
            listOf(genuineRubyLine),
            "v",
            angle = angleDeg,
            cx = genuineRubyLine.quad.map { it.x }.average().toFloat(),
            cy = genuineRubyLine.quad.map { it.y }.average().toFloat(),
            boxW = 10f,
            boxH = 80f,
        )
        val refined = suppressAttachedFuriganaRegions(listOf(parent, genuineRuby), inpaintBboxPad = 16)
        assertEquals(1, refined.size)
        assertSame(parent, refined.single())
    }

    @Test fun supportsKanaIterationMarksAndCompatibilityKanjiInFuriganaMatching() {
        val compatParent = regionOf(line(100f, 56f, 190f, 80f, "h", "\uFA1Bと〆切"), "h")
        for (rubyText in listOf("すゞ", "さゝ", "バヽ", "ブヾ")) {
            val ruby = regionOf(line(104f, 47f, 152f, 55f, "h", rubyText), "h")
            val refined = suppressAttachedFuriganaRegions(listOf(ruby, compatParent), inpaintBboxPad = 16)
            assertEquals("Expected suppression for $rubyText", 1, refined.size)
            assertSame(compatParent, refined.single())
        }
    }

    @Test fun splitsOppositePolarityMultiLineRegionAndPreservesAppearanceOrder() {
        val width = 200
        val height = 160
        // Dark capsule in y in 20..50 (rgb 20,20,20), bright background in y in 60..130 (rgb 250,250,250).
        val pixels = IntArray(width * height) { idx ->
            val y = idx / width
            if (y < 55) rgb(20, 20, 20) else rgb(250, 250, 250)
        }
        val darkLine = line(20f, 22f, 160f, 48f, "h", text = "")
        val brightLine1 = line(20f, 62f, 160f, 86f, "h", text = "SECTION")
        val brightLine2 = line(20f, 92f, 160f, 116f, "h", text = "INDEX")
        val mergedDarkFirst = TextRegion(
            lines = listOf(darkLine, brightLine1, brightLine2),
            direction = "h",
            angle = 4f,
            cx = 90f,
            cy = 70f,
            boxW = 140f,
            boxH = 94f,
        )

        val split = splitOppositePolarityRegions(
            regions = listOf(mergedDarkFirst),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(2, split.size)
        assertEquals(listOf(darkLine), split[0].lines)
        assertEquals(listOf(brightLine1, brightLine2), split[1].lines)
        assertEquals("h", split[0].direction)
        assertEquals(4f, split[0].angle, 0.001f)
        assertEquals("h", split[1].direction)
        assertEquals(4f, split[1].angle, 0.001f)
        assertTrue(split[0].cy < 50f)
        assertTrue(split[1].cy > 80f)
        assertTrue(split[0].boxW > 0f && split[0].boxH > 0f)
        assertTrue(split[1].boxW > 0f && split[1].boxH > 0f)

        // Bright-only sub-region becomes ready while unread dark capsule stays OCR_PENDING.
        val selection = selectOcrRegions(split, emptySet())
        assertEquals(listOf(split[1]), selection.ready)
        assertEquals(setOf(split[0]), selection.pending)

        // Bright-first input emits bright group before dark group.
        val mergedBrightFirst = TextRegion(listOf(brightLine1, darkLine), "h", angle = 0f)
        val splitReversed = splitOppositePolarityRegions(
            regions = listOf(mergedBrightFirst),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(2, splitReversed.size)
        assertEquals(listOf(brightLine1), splitReversed[0].lines)
        assertEquals(listOf(darkLine), splitReversed[1].lines)
    }

    @Test fun splitsAlternatingDarkBrightDarkIntoThreeNonOverlappingContiguousRuns() {
        val width = 200
        val height = 160
        // y in 0..44 dark, y in 45..94 bright banner, y in 95..159 dark.
        val pixels = IntArray(width * height) { idx ->
            val y = idx / width
            if (y in 45 until 95) rgb(250, 250, 250) else rgb(20, 20, 20)
        }
        val dark1 = line(20f, 12f, 160f, 36f, "h", text = "")
        val brightBanner = line(20f, 54f, 160f, 84f, "h", text = "BANNER")
        val dark2 = line(20f, 106f, 160f, 134f, "h", text = "FOOTER")
        val merged = TextRegion(listOf(dark1, brightBanner, dark2), "h", angle = 2f)

        val split = splitOppositePolarityRegions(
            regions = listOf(merged),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(3, split.size)
        assertEquals(listOf(dark1), split[0].lines)
        assertEquals(listOf(brightBanner), split[1].lines)
        assertEquals(listOf(dark2), split[2].lines)
        assertTrue("First dark run must not overlap bright banner", split[0].y1 < split[1].y0)
        assertTrue("Bright banner must not overlap second dark run", split[1].y1 < split[2].y0)
        assertEquals(2f, split[0].angle, 0.001f)
        assertEquals(2f, split[1].angle, 0.001f)
        assertEquals(2f, split[2].angle, 0.001f)

        val selection = selectOcrRegions(split, emptySet())
        assertEquals(listOf(split[1], split[2]), selection.ready)
        assertEquals(setOf(split[0]), selection.pending)
    }

    @Test fun splitSubRegionsComputeMajorityDirectionFromOwnLinesAndPreserveTemplateAngle() {
        val width = 200
        val height = 160
        val pixels = IntArray(width * height) { idx ->
            val y = idx / width
            if (y < 80) rgb(250, 250, 250) else rgb(20, 20, 20)
        }
        val verticalBright = line(30f, 10f, 58f, 70f, "v", text = "縦書き")
        val horizontalDark = line(20f, 95f, 160f, 125f, "h", text = "DARK")
        val mixed = TextRegion(listOf(verticalBright, horizontalDark), direction = "h", angle = 3f)

        val split = splitOppositePolarityRegions(
            regions = listOf(mixed),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(2, split.size)
        assertEquals(listOf(verticalBright), split[0].lines)
        assertEquals("v", split[0].direction)
        assertEquals(3f, split[0].angle, 0.001f)
        assertEquals(listOf(horizontalDark), split[1].lines)
        assertEquals("h", split[1].direction)
        assertEquals(3f, split[1].angle, 0.001f)

        // Equal h/v line counts inside a split run fall back to template.direction.
        val horizontalBright = line(70f, 20f, 170f, 50f, "h", text = "横書き")
        val tied = TextRegion(listOf(verticalBright, horizontalBright, horizontalDark), direction = "v", angle = 0f)
        val splitTied = splitOppositePolarityRegions(
            regions = listOf(tied),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(2, splitTied.size)
        assertEquals("v", splitTied[0].direction)
        assertEquals("h", splitTied[1].direction)
    }

    @Test fun samePolarityAndPreservedRegionsRetainOriginalIdentity() {
        val width = 200
        val height = 160
        val brightPixels = IntArray(width * height) { rgb(250, 250, 250) }
        val l1 = line(20f, 22f, 160f, 48f, "h", text = "一行目")
        val l2 = line(20f, 62f, 160f, 86f, "h", text = "二行目")
        val samePolarity = listOf(TextRegion(listOf(l1, l2), "h"))
        val unchanged = splitOppositePolarityRegions(
            regions = samePolarity,
            width = width,
            height = height,
            readArgbRow = rowReader(brightPixels, width),
        )
        assertSame(samePolarity, unchanged)
        assertSame(samePolarity[0], unchanged[0])

        var reads = 0
        val preserved = listOf(TextRegion(listOf(l1, l2), "h").apply { preserveOriginal = true })
        val preservedResult = splitOppositePolarityRegions(
            regions = preserved,
            width = width,
            height = height,
            readArgbRow = { _, _, _ -> reads++ },
        )
        assertSame(preserved, preservedResult)
        assertEquals(0, reads)
    }

    @Test fun oppositePolaritySplitPropagatesCancellationAndRowReadFailures() {
        val width = 200
        val height = 160
        val l1 = line(20f, 22f, 160f, 48f, "h", text = "一行目")
        val l2 = line(20f, 62f, 160f, 86f, "h", text = "二行目")
        val regions = listOf(TextRegion(listOf(l1, l2), "h"))

        val cancellation = CancellationException("cancelled")
        var checks = 0
        val thrownCancel = assertThrows(CancellationException::class.java) {
            splitOppositePolarityRegions(
                regions = regions,
                width = width,
                height = height,
                readArgbRow = { _, _, row -> row.fill(rgb(255, 255, 255)) },
                checkActive = {
                    checks++
                    if (checks >= 2) throw cancellation
                },
            )
        }
        assertSame(cancellation, thrownCancel)

        val ioError = IOException("synthetic row read failure")
        val thrownIo = assertThrows(IOException::class.java) {
            splitOppositePolarityRegions(
                regions = regions,
                width = width,
                height = height,
                readArgbRow = { _, _, _ -> throw ioError },
            )
        }
        assertSame(ioError, thrownIo)
    }

    @Test fun splitsRoundedDarkPillWithWhiteCornersWhileKeepingHeavyInkBrightLinesIntact() {
        val width = 200
        val height = 160
        // Pill AABB (20..120, 20..50 = 100x30): 68% dark pill fill (lum 15), 22% white corners (250), 10% white text.
        val pixels = IntArray(width * height) { rgb(250, 250, 250) }
        for (y in 20 until 50) {
            for (x in 20 until 120) {
                val localIdx = (y - 20) * 100 + (x - 20)
                pixels[y * width + x] = when {
                    localIdx < 2040 -> rgb(15, 15, 15) // 68% dark capsule body -> p65 = 15 (p80 = 245)
                    localIdx < 2340 -> rgb(245, 245, 245) // 10% white stroke
                    else -> rgb(250, 250, 250) // 22% white AABB corners
                }
            }
        }
        val pillLine = line(20f, 20f, 120f, 50f, "h", text = "")
        val brightHeading = line(20f, 65f, 160f, 95f, "h", text = "HEADING")
        val split = splitOppositePolarityRegions(
            regions = listOf(TextRegion(listOf(pillLine, brightHeading), "h")),
            width = width,
            height = height,
            readArgbRow = rowReader(pixels, width),
        )
        assertEquals(2, split.size)
        assertEquals(listOf(pillLine), split[0].lines)
        assertEquals(listOf(brightHeading), split[1].lines)

        // Heavy black-on-white lines (~30% dark ink, ~70% white paper -> p65 = 250) must stay merged.
        val boldPixels = IntArray(width * height) { idx ->
            val x = idx % width
            if (x < 60) rgb(20, 20, 20) else rgb(250, 250, 250)
        }
        val boldInput = listOf(
            TextRegion(
                listOf(line(0f, 20f, 200f, 45f, "h", "太字A"), line(0f, 55f, 200f, 80f, "h", "太字B")),
                "h",
            ),
        )
        assertSame(
            boldInput,
            splitOppositePolarityRegions(boldInput, width, height, rowReader(boldPixels, width)),
        )
    }

    private fun line(x0: Float, y0: Float, x1: Float, y1: Float, dir: String, text: String): TextLine =
        TextLine(listOf(Pt(x0, y0), Pt(x1, y0), Pt(x1, y1), Pt(x0, y1)), 1f).apply {
            direction = dir
            this.text = text
        }

    private fun regionOf(line: TextLine, dir: String, angle: Float = 0f): TextRegion =
        TextRegion(
            lines = listOf(line),
            direction = dir,
            angle = angle,
            cx = (line.quad[0].x + line.quad[2].x) * 0.5f,
            cy = (line.quad[0].y + line.quad[2].y) * 0.5f,
            boxW = line.quad[2].x - line.quad[0].x,
            boxH = line.quad[2].y - line.quad[0].y,
        )

    private fun rowReader(pixels: IntArray, width: Int): (Int, Int, IntArray) -> Unit = { x, y, dst ->
        System.arraycopy(pixels, y * width + x, dst, 0, dst.size)
    }

    private fun rgb(r: Int, g: Int, b: Int): Int = (255 shl 24) or (r shl 16) or (g shl 8) or b

    private fun assertSameList(expected: List<TextRegion>, actual: List<TextRegion>) {
        assertEquals(expected.size, actual.size)
        for (i in expected.indices) assertSame(expected[i], actual[i])
    }
}
