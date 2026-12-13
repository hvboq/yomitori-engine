package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

class OcrVerticalPunctuationTest {
    private val width = 160
    private val height = 48
    private val white = -1
    private val black = 0xFF000000.toInt()

    private fun stripWithBody(w: Int = width): IntArray = IntArray(w * height) { white }.also { px ->
        for (x in listOf(12, 28, 48, 72, 96)) {
            rect(px, w, x, 6, x + 3, 41)
        }
    }

    private fun rect(px: IntArray, w: Int, x0: Int, y0: Int, x1: Int, y1: Int, color: Int = black) {
        for (y in y0..y1) for (x in x0..x1) px[y * w + x] = color
    }

    private fun drawSWave(
        px: IntArray,
        w: Int = width,
        left: Int = 112,
        span: Int = 28,
        centerY: Double = 24.0,
        amplitude: Double = 4.5,
        slope: Double = 0.0,
        phaseStart: Double = 0.0,
        phaseSpan: Double = 2.0 * Math.PI,
        color: Int = black,
    ) {
        for (i in 0 until span) {
            val t = i.toDouble() / (span - 1)
            val cy = (centerY + slope * (t - 0.5) + amplitude * sin(phaseStart + phaseSpan * t)).roundToInt()
            for (dy in -1..1) {
                px[(cy + dy) * w + left + i] = color
            }
        }
    }

    private fun drawTwoCycleWave(
        px: IntArray,
        w: Int = width,
        left: Int = 112,
        span: Int = 36,
        centerY: Double = 24.0,
        amplitude: Double = 5.0,
        inverted: Boolean = false,
        color: Int = black,
    ) {
        val sign = if (inverted) 1.0 else -1.0
        for (i in 0 until span) {
            val t = i.toDouble() / (span - 1)
            val cy = (centerY + sign * amplitude * cos(4.0 * Math.PI * t)).roundToInt()
            for (dy in -1..1) {
                px[(cy + dy) * w + left + i] = color
            }
        }
    }

    private fun drawVShape(
        px: IntArray,
        w: Int = width,
        left: Int = 112,
        span: Int = 28,
        baseY: Double = 19.0,
        depth: Double = 10.0,
        color: Int = black,
    ) {
        for (i in 0 until span) {
            val t = i.toDouble() / (span - 1)
            val offset = 1.0 - abs(2.0 * t - 1.0)
            val cy = (baseY + depth * offset).roundToInt()
            for (dy in -1..1) {
                px[(cy + dy) * w + left + i] = color
            }
        }
    }

    @Test
    fun isCandidateTextAcceptsJapaneseBodyWithSingleTrailingUnderscoreAndRejectsAsciiOrDouble() {
        for (valid in listOf("え_", "え\uFF3F", "やだ_", "好き\uFF3F", "カタカナ_", "々_")) {
            assertTrue("Expected candidate: $valid", OcrVerticalPunctuation.isCandidateText(valid))
        }
        for (invalid in listOf("", "_", "\uFF3F", "え", "え__", "え\uFF3F_", "HP_", "LV1_", "foo_", "A_", "123_", "え-_")) {
            assertFalse("Expected non-candidate: $invalid", OcrVerticalPunctuation.isCandidateText(invalid))
        }
        assertFalse(OcrVerticalPunctuation.isCandidateText("えA_"))
        assertFalse(OcrVerticalPunctuation.isCandidateText("え1_"))
        assertFalse(OcrVerticalPunctuation.isCandidateText("え/_"))
        assertFalse(OcrVerticalPunctuation.isCandidateText("え._"))
    }

    @Test
    fun midBandSWavePassesAllGeometricCriteria() {
        val full = stripWithBody().also { drawSWave(it) }
        val wave = OcrVerticalPunctuation.findTrailingWaveDash(full, width, height)
        assertNotNull(wave)
        assertEquals(106, wave!!.bodyEnd)
        assertEquals(112, wave.left)
        assertEquals(139, wave.right)
        assertTrue(wave.componentPixels.isNotEmpty())

        // Slightly tilted & end-trimmed S-wave still satisfies two-sided chord deviation.
        val tilted = stripWithBody().also {
            drawSWave(it, slope = 4.0, phaseStart = 0.2, phaseSpan = 1.8 * Math.PI)
        }
        assertNotNull(OcrVerticalPunctuation.findTrailingWaveDash(tilted, width, height))
    }

    @Test
    fun literalUnderscoreAtBottomOrTopEdgeIsRejected() {
        val bottom = stripWithBody().also { rect(it, width, 112, 40, 139, 43) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(bottom, width, height))

        val top = stripWithBody().also { rect(it, width, 112, 3, 139, 6) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(top, width, height))
    }

    @Test
    fun straightHorizontalBarUprightOrSlantedIsRejected() {
        val upright = stripWithBody().also { rect(it, width, 112, 22, 139, 25) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(upright, width, height))

        for (slope in listOf(-6.0, 6.0)) {
            val slanted = stripWithBody().also { px ->
                drawSWave(px, amplitude = 0.0, slope = slope)
            }
            assertNull(OcrVerticalPunctuation.findTrailingWaveDash(slanted, width, height))
        }
    }

    @Test
    fun singleCArcAndHollowLoopAndMultiStrokeAreRejected() {
        // Single C-arc deviates on only one side of its chord.
        val cArc = stripWithBody().also { px ->
            drawSWave(px, centerY = 21.0, amplitude = 6.5, phaseStart = 0.0, phaseSpan = Math.PI)
        }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(cArc, width, height))

        // Hollow loop (e.g. の-like closed outline).
        val loop = stripWithBody().also { px ->
            rect(px, width, 112, 16, 135, 17)
            rect(px, width, 112, 30, 135, 31)
            rect(px, width, 112, 16, 113, 31)
            rect(px, width, 134, 16, 135, 31)
        }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(loop, width, height))

        // Solid block.
        val block = stripWithBody().also { rect(it, width, 112, 18, 139, 30) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(block, width, height))

        // Multi-stroke '='.
        val doubleBar = stripWithBody().also { px ->
            rect(px, width, 112, 19, 139, 21)
            rect(px, width, 112, 26, 139, 28)
        }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(doubleBar, width, height))
    }

    @Test
    fun clippedColoredPaleBridgeAndDistantShapesAreRejected() {
        // Clipped on the right edge (right == width - 1).
        val clipped = stripWithBody().also { drawSWave(it, left = width - 28) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(clipped, width, height))

        // Colored stroke (delta RGB > 24).
        val colored = stripWithBody().also { drawSWave(it, color = 0xFF701010.toInt()) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(colored, width, height))

        // Pale antialiased bridge connecting wave-dash to body.
        val bridged = stripWithBody().also { px ->
            drawSWave(px, left = 104)
            rect(px, width, 100, 24, 103, 24, color = 0xFFDDDDDD.toInt())
        }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(bridged, width, height))

        // Distant mark beyond 0.85 * height.
        val wide = 200
        val distant = stripWithBody(wide).also { drawSWave(it, w = wide, left = 145) }
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(distant, wide, height))
    }

    @Test
    fun withoutComponentErasesOnlyWaveDashPixelsPreservingOverlappingBody() {
        val pixels = stripWithBody().also { px ->
            // Upper body stroke overlaps the wave-dash's x range without touching its y range.
            rect(px, width, 96, 6, 115, 10)
            drawSWave(px, left = 112)
        }
        val wave = checkNotNull(OcrVerticalPunctuation.findTrailingWaveDash(pixels, width, height))
        assertEquals(width, wave.bodyEnd)
        // Add an adjacent antialiased pixel directly above a top core pixel and re-find.
        val topCore = wave.componentPixels.first { it / width == wave.top }
        val aaX = topCore % width
        val aaY = wave.top - 1
        pixels[aaY * width + aaX] = 0xFFDDDDDD.toInt()
        val withAa = checkNotNull(OcrVerticalPunctuation.findTrailingWaveDash(pixels, width, height))

        val snapshot = pixels.copyOf()
        val erased = OcrVerticalPunctuation.withoutComponent(pixels, withAa)

        // Source array must stay unmutated.
        assertTrue(snapshot.contentEquals(pixels))
        val members = withAa.componentPixels.toSet()
        assertTrue((aaY * width + aaX) in members)
        for (i in pixels.indices) {
            val expected = if (i in members) -1 else pixels[i]
            assertEquals("Pixel mismatch at $i", expected, erased[i])
        }
        // Overlapping body pixels remain intact.
        for (y in 6..10) for (x in 96..115) {
            assertEquals(black, erased[y * width + x])
        }
    }

    @Test
    fun reconcileRequiresExactBodyPrefixAndProducesU301C() {
        assertEquals("え\u301C", OcrVerticalPunctuation.reconcile("え_", "え"))
        assertEquals("やだ\u301C", OcrVerticalPunctuation.reconcile("やだ\uFF3F", "やだ"))
        assertEquals("え\u301C！", OcrVerticalPunctuation.reconcile("え_！", "え"))
        assertEquals("やだ\u301C？", OcrVerticalPunctuation.reconcile("やだ\uFF3F？", "やだ"))
        assertEquals("まって\u301C!", OcrVerticalPunctuation.reconcile("まって_!", "まって"))
        assertEquals("うそ\u301C⁉", OcrVerticalPunctuation.reconcile("うそ_⁉", "うそ"))
        assertEquals("「え\u301C」", OcrVerticalPunctuation.reconcile("「え_」", "「え"))
        assertNull(OcrVerticalPunctuation.reconcile("え_", "あ"))
        assertNull(OcrVerticalPunctuation.reconcile("え_", "えあ"))
        assertNull(OcrVerticalPunctuation.reconcile("え_", ""))
        assertNull(OcrVerticalPunctuation.reconcile("え_！", "え！"))
        assertNull(OcrVerticalPunctuation.reconcile("え_！", "あ"))
        assertNull(OcrVerticalPunctuation.reconcile("HP_", "HP"))
        assertNull(OcrVerticalPunctuation.reconcile("HP_!", "HP"))
        assertNull(OcrVerticalPunctuation.reconcile("え__", "え_"))
        assertNull(OcrVerticalPunctuation.reconcile("え__！", "え_"))
    }

    @Test
    fun offWhiteJpegPaperPassesWhilePaleBridgeAndGrayBackgroundRemainRejected() {
        for (bgLevel in listOf(246, 247, 249)) {
            val bg = (0xFF shl 24) or (bgLevel shl 16) or (bgLevel shl 8) or bgLevel
            val px = IntArray(width * height) { bg }
            for (x in listOf(12, 28, 48, 72, 96)) {
                rect(px, width, x, 6, x + 3, 41)
            }
            drawSWave(px, left = 112)
            assertNotNull(
                "Off-white JPEG paper RGB($bgLevel) must accept vertical S-wave",
                OcrVerticalPunctuation.findTrailingWaveDash(px, width, height),
            )
        }

        // Gray background (204) must still be rejected.
        val gray = 0xFFCCCCCC.toInt()
        val grayStrip = IntArray(width * height) { gray }
        for (x in listOf(12, 28, 48, 72, 96)) {
            rect(grayStrip, width, x, 6, x + 3, 41)
        }
        drawSWave(grayStrip, left = 112)
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(grayStrip, width, height))

        // Pale bridge (221) on off-white paper (247) must still be rejected.
        val offWhite = 0xFFF7F7F7.toInt()
        val bridged = IntArray(width * height) { offWhite }
        for (x in listOf(12, 28, 48, 72, 96)) {
            rect(bridged, width, x, 6, x + 3, 41)
        }
        drawSWave(bridged, left = 104)
        rect(bridged, width, 100, 24, 103, 24, color = 0xFFDDDDDD.toInt())
        assertNull(OcrVerticalPunctuation.findTrailingWaveDash(bridged, width, height))
    }

    @Test
    fun trailingSuffixCandidatesParseAndRejectInvalidSuffixForms() {
        for (valid in listOf("え_！", "やだ_？", "まって_!", "うそ_⁉", "「え_」", "「え_』", "え\uFF3F‼", "え_⁈", "え_⁇", "え_?")) {
            assertTrue("Expected suffix candidate: $valid", OcrVerticalPunctuation.isCandidateText(valid))
            val parsed = checkNotNull(OcrVerticalPunctuation.parseCandidate(valid))
            assertEquals(1, parsed.suffix.length)
            assertEquals(valid.last().toString(), parsed.suffix)
        }
        for (invalid in listOf("HP_!", "A_！", "え__！", "123_？", "_！", "え_。", "え_！！", "え-_", "え-_！")) {
            assertFalse("Expected non-candidate: $invalid", OcrVerticalPunctuation.isCandidateText(invalid))
            assertNull(OcrVerticalPunctuation.parseCandidate(invalid))
        }
    }

    @Test
    fun trailingSuffixWaveDashHandlesTwoComponentOneComponentMergedBoldAndCompoundSuffixes() {
        val wide = 220

        // 1. Two-component '！' (stem + dot) after S-wave on off-white paper.
        val twoComp = IntArray(wide * height) { 0xFFF7F7F7.toInt() }.also { px ->
            for (x in listOf(12, 28, 48, 72, 96)) rect(px, wide, x, 6, x + 3, 41)
            drawSWave(px, w = wide, left = 112, span = 28)
            // Rotated '！': stem left, dot right.
            rect(px, wide, 150, 22, 166, 26)
            rect(px, wide, 172, 22, 177, 26)
        }
        val foundExcl = checkNotNull(OcrVerticalPunctuation.findWaveDash(twoComp, wide, height, "！"))
        assertEquals(112, foundExcl.left)
        assertEquals(139, foundExcl.right)
        assertTrue(foundExcl.bodyEnd < wide)

        // 2. One-component merged bold '！' must NOT swallow the wave-dash into suffixComponents.
        val mergedBold = stripWithBody(wide).also { px ->
            drawSWave(px, w = wide, left = 112, span = 28)
            rect(px, wide, 150, 21, 176, 27)
        }
        val foundMerged = checkNotNull(OcrVerticalPunctuation.findWaveDash(mergedBold, wide, height, "！"))
        assertEquals(112, foundMerged.left)
        assertEquals(139, foundMerged.right)

        // 3. One-component closing bracket '」' / '』' must NOT swallow the wave-dash.
        for (bracket in listOf("」", "』")) {
            val withBracket = stripWithBody(wide).also { px ->
                drawSWave(px, w = wide, left = 112, span = 28)
                // L-shaped single-component bracket.
                rect(px, wide, 150, 12, 168, 15)
                rect(px, wide, 165, 12, 168, 34)
            }
            val foundBracket = checkNotNull(OcrVerticalPunctuation.findWaveDash(withBracket, wide, height, bracket))
            assertEquals(112, foundBracket.left)
            assertEquals(139, foundBracket.right)
        }

        // 4. Four-component compound '⁉' (two stems + two dots) in wide strip (proves per-component roiLeft).
        val wideCompound = 260
        val withCompound = stripWithBody(wideCompound).also { px ->
            drawSWave(px, w = wideCompound, left = 112, span = 44)
            // Upper '!' stem + dot and lower '?' stem + dot (rotated -90deg CCW).
            rect(px, wideCompound, 164, 12, 184, 16)
            rect(px, wideCompound, 190, 12, 195, 16)
            rect(px, wideCompound, 164, 30, 184, 34)
            rect(px, wideCompound, 190, 30, 195, 34)
        }
        val foundCompound = checkNotNull(OcrVerticalPunctuation.findWaveDash(withCompound, wideCompound, height, "⁉"))
        assertEquals(112, foundCompound.left)
        assertEquals(155, foundCompound.right)

        // 5. Controls: straight bar 'ー' or bottom-edge literal '_' before '！' must still be rejected.
        val straightBeforeExcl = stripWithBody(wide).also { px ->
            rect(px, wide, 112, 22, 139, 25)
            rect(px, wide, 150, 22, 166, 26)
            rect(px, wide, 172, 22, 177, 26)
        }
        assertNull(OcrVerticalPunctuation.findWaveDash(straightBeforeExcl, wide, height, "！"))

        val underscoreBeforeExcl = stripWithBody(wide).also { px ->
            rect(px, wide, 112, 40, 139, 43)
            rect(px, wide, 150, 22, 166, 26)
            rect(px, wide, 172, 22, 177, 26)
        }
        assertNull(OcrVerticalPunctuation.findWaveDash(underscoreBeforeExcl, wide, height, "！"))
    }

    @Test
    fun overlappingTrailingSuffixErasesWaveDashAndSuffixAndRejectsSuffixPaleBridge() {
        val wide = 220
        val pixels = stripWithBody(wide).also { px ->
            // Upper body stroke overlaps wave-dash x-range so bodyEnd == width.
            rect(px, wide, 96, 6, 116, 10)
            drawSWave(px, w = wide, left = 112, span = 28)
            rect(px, wide, 150, 22, 166, 26)
            rect(px, wide, 172, 22, 177, 26)
        }
        val wave = checkNotNull(OcrVerticalPunctuation.findWaveDash(pixels, wide, height, "！"))
        assertEquals(wide, wave.bodyEnd)
        val erased = OcrVerticalPunctuation.withoutComponent(pixels, wave)
        // Both wave-dash and suffix pixels are erased to white.
        for (y in 22..26) {
            for (x in 150..166) assertEquals(white, erased[y * wide + x])
            for (x in 172..177) assertEquals(white, erased[y * wide + x])
        }
        // Overlapping body stroke remains completely intact.
        for (y in 6..10) for (x in 96..116) {
            assertEquals(black, erased[y * wide + x])
        }

        // Pale bridge from suffix into body stroke must be rejected by suffix AA guard.
        val bridgedSuffix = pixels.copyOf().also { px ->
            rect(px, wide, 117, 8, 152, 8, color = 0xFFDDDDDD.toInt())
            rect(px, wide, 152, 8, 152, 21, color = 0xFFDDDDDD.toInt())
        }
        assertNull(OcrVerticalPunctuation.findWaveDash(bridgedSuffix, wide, height, "！"))
    }

    @Test
    fun parseCandidateAndReconcileHandleTrailingKanaKuWithExactPrefixAgreement() {
        val plain = checkNotNull(OcrVerticalPunctuation.parseCandidate("えく"))
        assertEquals("え", plain.prefix)
        assertEquals("", plain.suffix)
        assertTrue(plain.isKanaMisread)

        val withExcl = checkNotNull(OcrVerticalPunctuation.parseCandidate("あいうく！"))
        assertEquals("あいう", withExcl.prefix)
        assertEquals("！", withExcl.suffix)
        assertTrue(withExcl.isKanaMisread)

        val withQuest = checkNotNull(OcrVerticalPunctuation.parseCandidate("テストく？"))
        assertEquals("テスト", withQuest.prefix)
        assertEquals("？", withQuest.suffix)
        assertTrue(withQuest.isKanaMisread)

        val underscoreParsed = checkNotNull(OcrVerticalPunctuation.parseCandidate("え_！"))
        assertFalse(underscoreParsed.isKanaMisread)

        for (invalid in listOf("く", "く！", "HPく", "123く", "えAく", "え_く", "え\u304F\u3099")) {
            assertNull("Expected non-candidate: $invalid", OcrVerticalPunctuation.parseCandidate(invalid))
            assertFalse("Expected isCandidateText false: $invalid", OcrVerticalPunctuation.isCandidateText(invalid))
        }

        assertEquals("え\u301C", OcrVerticalPunctuation.reconcile("えく", "え"))
        assertEquals("あいう\u301C！", OcrVerticalPunctuation.reconcile("あいうく！", "あいう"))
        assertEquals("テスト\u301C？", OcrVerticalPunctuation.reconcile("テストく？", "テスト"))
        assertNull(OcrVerticalPunctuation.reconcile("えく", "あ"))
        assertNull(OcrVerticalPunctuation.reconcile("えく", "えく"))
        assertNull(OcrVerticalPunctuation.reconcile("あいうく！", "あいう！"))
        assertNull(OcrVerticalPunctuation.reconcile("テストく？", "テス"))
    }

    @Test
    fun fourSegmentWAndMWavesPassForUnderscoreAndKanaMisreadOnWhiteAndOffWhitePaper() {
        val wide = 220
        val backgrounds = listOf(white, 0xFFF7F7F7.toInt())

        for (bg in backgrounds) {
            for (inverted in listOf(false, true)) {
                val plainStrip = IntArray(width * height) { bg }.also { px ->
                    for (x in listOf(12, 28, 48, 72, 96)) rect(px, width, x, 6, x + 3, 41)
                    drawTwoCycleWave(px, w = width, left = 112, span = 36, inverted = inverted)
                }
                for (requireSym in listOf(false, true)) {
                    val found = OcrVerticalPunctuation.findWaveDash(
                        pixels = plainStrip,
                        width = width,
                        height = height,
                        suffix = "",
                        requireSymmetricWave = requireSym,
                    )
                    assertNotNull(
                        "Expected W/M-wave (inverted=$inverted, sym=$requireSym, bg=$bg) to pass",
                        found,
                    )
                    assertEquals(112, found!!.left)
                    assertEquals(147, found.right)
                }

                // With trailing '？' (underscore path) and '！' (kana misread path).
                val suffixedStrip = IntArray(wide * height) { bg }.also { px ->
                    for (x in listOf(12, 28, 48, 72, 96)) rect(px, wide, x, 6, x + 3, 41)
                    drawTwoCycleWave(px, w = wide, left = 112, span = 36, inverted = inverted)
                    rect(px, wide, 158, 22, 174, 26)
                    rect(px, wide, 180, 22, 185, 26)
                }
                val foundQuest = OcrVerticalPunctuation.findWaveDash(
                    pixels = suffixedStrip,
                    width = wide,
                    height = height,
                    suffix = "？",
                    requireSymmetricWave = false,
                )
                assertNotNull("Expected W/M-wave + ？ (inverted=$inverted, bg=$bg)", foundQuest)
                assertEquals(112, foundQuest!!.left)
                assertEquals(147, foundQuest.right)

                val foundExcl = OcrVerticalPunctuation.findWaveDash(
                    pixels = suffixedStrip,
                    width = wide,
                    height = height,
                    suffix = "！",
                    requireSymmetricWave = true,
                )
                assertNotNull("Expected W/M-wave + ！ (inverted=$inverted, bg=$bg)", foundExcl)
                assertEquals(112, foundExcl!!.left)
                assertEquals(147, foundExcl.right)
            }
        }
    }

    @Test
    fun singleArcGenuineVShapedKuStraightBarsAndHollowLoopRejectedForBothModes() {
        val cArc = stripWithBody().also { px ->
            drawSWave(px, centerY = 21.0, amplitude = 6.5, phaseStart = 0.0, phaseSpan = Math.PI)
        }
        val vDown = stripWithBody().also { px ->
            drawVShape(px, baseY = 19.0, depth = 10.0)
        }
        val vUp = stripWithBody().also { px ->
            drawVShape(px, baseY = 29.0, depth = -10.0)
        }
        val straightBar = stripWithBody().also { rect(it, width, 112, 22, 139, 25) }
        val slantedBar = stripWithBody().also { drawSWave(it, amplitude = 0.0, slope = 6.0) }
        val hollowLoop = stripWithBody().also { px ->
            rect(px, width, 112, 16, 135, 17)
            rect(px, width, 112, 30, 135, 31)
            rect(px, width, 112, 16, 113, 31)
            rect(px, width, 134, 16, 135, 31)
        }

        val negatives = listOf(
            "C-arc" to cArc,
            "V-down ku" to vDown,
            "V-up ku" to vUp,
            "straight bar" to straightBar,
            "slanted bar" to slantedBar,
            "hollow loop" to hollowLoop,
        )
        for ((label, strip) in negatives) {
            for (requireSym in listOf(false, true)) {
                assertNull(
                    "$label must be rejected (requireSymmetricWave=$requireSym)",
                    OcrVerticalPunctuation.findWaveDash(strip, width, height, "", requireSym),
                )
            }
        }

        // Balanced symmetric S-wave passes strict kana-misread mode, while lopsided S-wave is rejected.
        val symmetricS = stripWithBody().also { drawSWave(it, amplitude = 5.0) }
        assertNotNull(OcrVerticalPunctuation.findWaveDash(symmetricS, width, height, "", requireSymmetricWave = true))

        val lopsidedS = stripWithBody().also { px ->
            // Lopsided S-wave (~7.0px primary bulge vs ~3.0px opposite bend):
            // accepted for '_' mode, rejected by the 0.45 symmetry ratio in strict 'く' mode.
            for (i in 0 until 28) {
                val t = i.toDouble() / 27.0
                val cy = if (t < 0.70) {
                    (22.0 + 7.5 * sin(Math.PI * (t / 0.70))).roundToInt()
                } else {
                    (22.0 - 3.0 * sin(Math.PI * ((t - 0.70) / 0.30))).roundToInt()
                }
                for (dy in -1..1) px[(cy + dy) * width + 112 + i] = black
            }
        }
        assertNotNull(OcrVerticalPunctuation.findWaveDash(lopsidedS, width, height, "", requireSymmetricWave = false))
        assertNull(OcrVerticalPunctuation.findWaveDash(lopsidedS, width, height, "", requireSymmetricWave = true))
    }

    @Test
    fun bicubicGapRingingDoesNotBridgeWhilePaleBridgeRemainsRejectedAndCornerNoiseIsSkipped() {
        val wide = 220
        val ringing = 0xFFE4E4E4.toInt() // RGB 228: above AA_BRIDGE_THRESHOLD (225)
        val paleBridge = 0xFFDDDDDD.toInt() // RGB 221: below AA_BRIDGE_THRESHOLD (225)

        // 1px gap with RGB 228 bicubic ringing between body and S-wave, and between W-wave and '？'.
        val bodyGapRinging = stripWithBody(wide).also { px ->
            drawSWave(px, w = wide, left = 101, span = 28)
            rect(px, wide, 100, 18, 100, 30, color = ringing)
        }
        val bodyWave = checkNotNull(OcrVerticalPunctuation.findWaveDash(bodyGapRinging, wide, height, ""))
        assertEquals(101, bodyWave.left)

        val suffixGapRinging = stripWithBody(wide).also { px ->
            drawTwoCycleWave(px, w = wide, left = 112, span = 34)
            rect(px, wide, 147, 22, 163, 26)
            rect(px, wide, 169, 22, 174, 26)
            px[24 * wide + 146] = ringing
        }
        val suffixWave = checkNotNull(
            OcrVerticalPunctuation.findWaveDash(suffixGapRinging, wide, height, "？", requireSymmetricWave = true),
        )
        assertEquals(112, suffixWave.left)
        assertEquals(145, suffixWave.right)

        val bodyPaleBridged = bodyGapRinging.copyOf().also { px ->
            rect(px, wide, 100, 24, 100, 24, color = paleBridge)
        }
        assertNull(OcrVerticalPunctuation.findWaveDash(bodyPaleBridged, wide, height, ""))

        // Off-axis corner/border specks touching bottom border behind mid-band W-wave are skipped and erased.
        val cornerWidth = 174
        val withCornerNoise = stripWithBody(cornerWidth).also { px ->
            drawTwoCycleWave(px, w = cornerWidth, left = 116, span = 34)
            rect(px, cornerWidth, 146, 38, cornerWidth - 1, height - 1)
        }
        val wavePastCorner = checkNotNull(
            OcrVerticalPunctuation.findWaveDash(withCornerNoise, cornerWidth, height, "", requireSymmetricWave = true),
        )
        assertEquals(116, wavePastCorner.left)
        assertEquals(149, wavePastCorner.right)
        assertTrue(wavePastCorner.bodyEnd < 116)
        val erased = OcrVerticalPunctuation.withoutComponent(withCornerNoise, wavePastCorner)
        for (y in 38 until height) {
            for (x in 146 until cornerWidth) {
                assertEquals(white, erased[y * cornerWidth + x])
            }
        }
        // Real body stroke stays intact.
        for (y in 6..41) {
            assertEquals(black, erased[y * cornerWidth + 97])
        }

        // Mid-band clipped S-wave touching right edge remains rejected (not treated as border noise).
        val midBandClipped = stripWithBody().also { drawSWave(it, left = width - 28) }
        assertNull(OcrVerticalPunctuation.findWaveDash(midBandClipped, width, height, ""))
    }
}
