package li.joye.yakuyomi.engine

import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AidokuPipelineStagesTest {

    private fun makeLine(
        id: Int,
        x0: Double,
        y0: Double,
        x1: Double,
        y1: Double,
        text: String = "",
        confidence: Float = 0.95f,
        detectionScore: Float = 0.92f,
        vertical: Boolean = (y1 - y0) >= (x1 - x0),
    ): AidokuLine {
        val rect = AidokuRect(x0, y0, x1, y1)
        return AidokuLine(
            id = id,
            polygon = rect.corners(),
            bounds = rect,
            vertical = vertical,
            detectionScore = detectionScore,
            text = text,
            confidence = confidence,
        )
    }

    @Test
    fun allBundledAidokuV2ResourcesLoadAndMatchExpectedFeatureCounts() {
        val dict = AidokuResources.ppocrv6Dictionary
        assertEquals(19_054, dict.size)
        assertEquals("!", dict.first())
        assertEquals(" ", dict.last())

        val join = AidokuLineAssembly.sharedModel
        assertNotNull(join)
        assertEquals(22, join!!.features.size)

        val keep = AidokuLineKeep.sharedModel
        assertNotNull(keep)
        assertEquals(34, keep!!.features.size)

        val boxes = AidokuLineBoxes.sharedModel
        assertNotNull(boxes)
        assertEquals(2, boxes!!.constants.thresholds.size)

        val grp = AidokuParagraphGrouping.sharedModel
        assertNotNull(grp)
        assertEquals(7, grp!!.features.size)

        val lineEndsForest = AidokuRemovalMask.sharedLineEndsForest
        assertNotNull(lineEndsForest)
        val lineEndClassifier = AidokuRemovalMask.sharedLineEndClassifier
        assertNotNull(lineEndClassifier)
        assertEquals(45, lineEndClassifier!!.features)
    }

    @Test
    fun lineAssemblyMergesBrokenColumnFragmentsInsideBalloon() {
        val balloon = AidokuLayoutRegion(
            kind = AidokuLayoutKind.BALLOON,
            bounds = AidokuRect(80.0, 80.0, 220.0, 420.0),
            score = 0.92f,
        )
        val textReg = AidokuLayoutRegion(
            kind = AidokuLayoutKind.TEXT,
            bounds = AidokuRect(125.0, 100.0, 165.0, 390.0),
            score = 0.90f,
        )
        // Two fragments of a single vertical column broken by a tiny 6px gap.
        val topFrag = makeLine(0, 130.0, 105.0, 160.0, 235.0, vertical = true)
        val botFrag = makeLine(1, 131.0, 241.0, 160.0, 380.0, vertical = true)
        // A separate column far to the left in another balloon.
        val otherCol = makeLine(2, 320.0, 110.0, 350.0, 360.0, vertical = true)

        val assembled = AidokuLineAssembly.assemble(
            lines = listOf(topFrag, botFrag, otherCol),
            layout = listOf(balloon, textReg),
        )
        assertEquals(2, assembled.size)
        assertEquals(105.0, assembled[0].bounds.minY, 1e-3)
        assertEquals(380.0, assembled[0].bounds.maxY, 1e-3)
        assertEquals(320.0, assembled[1].bounds.minX, 1e-3)
    }

    @Test
    fun ppocrRecognizerPlanAndDecodeTop4FollowOneBasedDictionaryAndFirstEmissionConfidence() {
        // Vertical 30x240 text line -> rotatedCCW = true, padded 5% of short side (1.5px).
        val plan = AidokuPpocrRecognizer.plan(
            listOf(Pt(100f, 50f), Pt(130f, 50f), Pt(130f, 290f), Pt(100f, 290f)),
        )
        assertNotNull(plan)
        assertTrue(plan!!.rotatedCounterClockwise)
        assertTrue(plan.bucketWidth >= 32)
        assertEquals((plan.bucketWidth + 3) / 8, plan.timeSteps)

        // 1-based dictionary: 0 = blank, 1 = "あ", 2 = "い".
        val dict = listOf("あ", "い")
        val timeSteps = 5
        val topIds = intArrayOf(
            0, 0, 0, 0, // step 0: blank
            1, 2, 0, 0, // step 1: "あ" (first emission 0.80)
            1, 2, 0, 0, // step 2: repeated "あ" (0.40 -> ignored by first-emission confidence!)
            0, 0, 0, 0, // step 3: blank
            2, 1, 0, 0, // step 4: "い" (0.90)
        )
        val topProbs = floatArrayOf(
            0.99f, 0.01f, 0f, 0f,
            0.80f, 0.15f, 0f, 0f,
            0.40f, 0.50f, 0f, 0f,
            0.98f, 0.02f, 0f, 0f,
            0.90f, 0.05f, 0f, 0f,
        )
        val decoded = AidokuPpocrRecognizer.decodeTop4(topIds, topProbs, timeSteps, dict)
        assertEquals("あい", decoded.text)
        assertEquals(0.85, decoded.confidence, 1e-5)
    }

    @Test
    fun paragraphGroupingAttachesIntercolumnRubyAndOrdersPanelsRightToLeft() {
        // Right panel [260..480, 20..380] and Left panel [20..230, 20..380] separated by a white gutter [231..259].
        val gw = 500
        val gh = 400
        val pixels = ByteArray(gw * gh) { 0xFF.toByte() }
        fun drawFrameBorder(x0: Int, y0: Int, x1: Int, y1: Int) {
            for (y in y0 until y1) {
                for (x in x0 until x1) {
                    if (x - x0 < 4 || x1 - 1 - x < 4 || y - y0 < 4 || y1 - 1 - y < 4) {
                        pixels[y * gw + x] = 20
                    }
                }
            }
        }
        drawFrameBorder(20, 20, 230, 380)
        drawFrameBorder(260, 20, 480, 380)
        val gray = AidokuGrayRaster(pixels, gw, gh)

        // Right panel: one kanji host column + an intercolumn kana ruby rail just to its right.
        val rightHost = makeLine(0, 340.0, 80.0, 370.0, 260.0, text = "約束の場所", confidence = 0.97f)
        val rightRuby = makeLine(1, 372.0, 85.0, 386.0, 145.0, text = "やくそく", confidence = 0.90f)
        // Left panel: slightly higher top Y (y0 = 60 < 80), which naive top-to-bottom without gutter splitting would put first!
        val leftCol = makeLine(2, 100.0, 60.0, 130.0, 240.0, text = "待っていたよ", confidence = 0.98f)

        val blocks = AidokuGrouping.group(
            lines = listOf(leftCol, rightHost, rightRuby),
            layout = emptyList(),
            pageWidth = 500.0,
            pageHeight = 400.0,
            raster = gray,
            direction = AidokuReadingDirection.RIGHT_TO_LEFT,
        )
        assertEquals(2, blocks.size)
        // Right panel comes first despite starting 20px lower, and ruby furigana is excluded from sourceText but kept in readingLines!
        assertEquals("約束の場所", blocks[0].sourceText)
        assertEquals(1, blocks[0].readingLines.size)
        assertEquals("やくそく", blocks[0].readingLines[0].text)
        assertEquals("待っていたよ", blocks[1].sourceText)
    }

    @Test
    fun roleFilterClassifiesSfxFragmentsAndRescuesBalloonSpeech() {
        val sfxLayout = AidokuLayoutRegion(
            kind = AidokuLayoutKind.SFX,
            bounds = AidokuRect(50.0, 50.0, 200.0, 200.0),
            score = 0.92f,
        )
        val sfxLine = makeLine(0, 70.0, 70.0, 120.0, 180.0, text = "ドゴォォォ", confidence = 0.88f)
        val sfxBlock = AidokuBlock(
            id = 0,
            lines = listOf(sfxLine),
            bounds = sfxLine.bounds,
            polygon = sfxLine.polygon,
            vertical = true,
            readingOrder = 0,
            sourceText = "ドゴォォォ",
        )
        val classifiedSfx = AidokuRoleFilter.classify(listOf(sfxBlock), listOf(sfxLayout)).single()
        assertEquals(AidokuRole.SFX, classifiedSfx.role)
        assertTrue(AidokuRoleFilter.keepsSource(classifiedSfx))

        // Inside a strong balloon with no SFX layout overlap -> rescued back to DIALOGUE!
        val balloonLayout = AidokuLayoutRegion(
            kind = AidokuLayoutKind.BALLOON,
            bounds = AidokuRect(300.0, 50.0, 460.0, 260.0),
            score = 0.95f,
        )
        val speechLine = makeLine(1, 350.0, 80.0, 380.0, 220.0, text = "えっ", confidence = 0.95f)
        val misflaggedSpeech = AidokuBlock(
            id = 1,
            lines = listOf(speechLine),
            bounds = speechLine.bounds,
            polygon = speechLine.polygon,
            vertical = true,
            readingOrder = 1,
            sourceText = "えっ",
            role = AidokuRole.SFX,
            translation = "어?",
            balloon = balloonLayout.bounds,
            detectedBalloon = balloonLayout.bounds,
        )
        val rescued = AidokuRoleFilter.rescuingSpeech(listOf(misflaggedSpeech), listOf(balloonLayout)).single()
        assertEquals(AidokuRole.DIALOGUE, rescued.role)
        assertFalse(AidokuRoleFilter.keepsSource(rescued))

        // Short low-confidence noise outside any balloon -> fragment (BACKGROUND).
        val noiseLine = makeLine(2, 10.0, 10.0, 26.0, 34.0, text = "ァ", confidence = 0.42f)
        val noiseBlock = AidokuBlock(
            id = 2,
            lines = listOf(noiseLine),
            bounds = noiseLine.bounds,
            polygon = noiseLine.polygon,
            vertical = true,
            readingOrder = 2,
            sourceText = "ァ",
        )
        assertTrue(AidokuRoleFilter.isFragment(noiseBlock, emptyList()))
    }

    @Test
    fun removalMaskSparesKeptLineInsideOversizedErasedNarrationLine() {
        val w = 200
        val h = 100
        val mask = ByteArray(w * h) { 0xFF.toByte() }
        val bigLine = makeLine(0, 10.0, 10.0, 190.0, 90.0, text = "大きなナレーション", vertical = false)
        val erasedBlock = AidokuBlock(
            id = 0,
            lines = listOf(bigLine),
            bounds = bigLine.bounds,
            polygon = bigLine.polygon,
            vertical = false,
            readingOrder = 0,
            sourceText = bigLine.text,
        )
        val smallKeptLine = makeLine(1, 40.0, 30.0, 70.0, 45.0, text = "NO.1", vertical = false)
        val keptBlock = AidokuBlock(
            id = 1,
            lines = listOf(smallKeptLine),
            bounds = smallKeptLine.bounds,
            polygon = smallKeptLine.polygon,
            vertical = false,
            readingOrder = 1,
            sourceText = smallKeptLine.text,
            role = AidokuRole.BACKGROUND,
        )
        AidokuRemovalMask.spare(mask, w, h, kept = listOf(keptBlock), erased = listOf(erasedBlock))
        assertEquals(0, mask[35 * w + 50].toInt() and 0xFF)
        assertEquals(255, mask[20 * w + 150].toInt() and 0xFF)
    }

    @Test
    fun dilateByteMaskFastVerticalPassMatchesNaiveReferenceAcrossRadii() {
        fun naiveDilate(src: ByteArray, w: Int, h: Int, r: Int): ByteArray {
            val out = ByteArray(w * h)
            for (y in 0 until h) {
                for (x in 0 until w) {
                    var hit: Byte = 0
                    val y0 = maxOf(0, y - r)
                    val y1 = minOf(h - 1, y + r)
                    val x0 = maxOf(0, x - r)
                    val x1 = minOf(w - 1, x + r)
                    loop@ for (yy in y0..y1) {
                        for (xx in x0..x1) {
                            if (src[yy * w + xx].toInt() != 0) {
                                hit = 1
                                break@loop
                            }
                        }
                    }
                    out[y * w + x] = hit
                }
            }
            return out
        }

        val rng = Random(20261213)
        for ((w, h) in listOf(1 to 1, 7 to 5, 37 to 29, 64 to 48)) {
            for (r in listOf(0, 1, 2, 3, 6, 12)) {
                val input = ByteArray(w * h) { if (rng.nextInt(17) == 0) 1 else 0 }
                // Pin corners & edges on sparse mask to catch boundary conditions.
                input[0] = 1
                input[w * h - 1] = 1
                val expected = naiveDilate(input, w, h, r)
                val actual = input.copyOf()
                AidokuRemovalMask.dilateByteMask(actual, w, h, r)
                assertArrayEquals("Mismatch for ${w}x$h radius=$r", expected, actual)
            }
        }
    }

    @Test
    fun pruneDisconnectedOutsideSeedRemovesBorderSpecksWhileKeepingConnectedStrokesAndRuby() {
        val w = 32
        val h = 32
        val seed = ByteArray(w * h)
        // Host glyph column seed x=8..14, y=6..24 and ruby seed x=18..22, y=8..18.
        for (y in 6..24) for (x in 8..14) seed[y * w + x] = 1
        for (y in 8..18) for (x in 18..22) seed[y * w + x] = 1

        val mask = ByteArray(w * h)
        // Host stroke extending slightly right of seed (x=10..17, y=10..12) + ruby stroke in seed.
        for (y in 10..12) for (x in 10..17) mask[y * w + x] = 1
        for (y in 9..16) for (x in 19..21) mask[y * w + x] = 1
        // Disconnected trailing punctuation inside extended lineEnds seed stays intact while lateral specks are pruned.
        for (y in 20..22) for (x in 15..16) seed[y * w + x] = 1
        for (y in 20..22) for (x in 15..16) mask[y * w + x] = 1
        // Disconnected border specks outside seed at top-right & bottom-left.
        for (y in 2..4) for (x in 25..29) mask[y * w + x] = 1
        mask[28 * w + 2] = 1

        AidokuRemovalMask.pruneDisconnectedOutsideSeed(mask, seed, w, h)
        assertEquals(1, mask[11 * w + 17].toInt() and 0xFF) // Connected overhang stays
        assertEquals(1, mask[12 * w + 20].toInt() and 0xFF) // Ruby stroke stays
        assertEquals(1, mask[21 * w + 15].toInt() and 0xFF) // Trailing punctuation in lineEnds stays
        assertEquals(0, mask[3 * w + 27].toInt() and 0xFF) // Disconnected speck pruned
        assertEquals(0, mask[28 * w + 2].toInt() and 0xFF) // Single-pixel speck pruned
    }

    @Test
    fun roleFilterSuppressesPurePunctuationPureDigitsAndNonBalloonRepeatingLatin() {
        fun mkBlock(id: Int, text: String, balloon: AidokuRect? = null): AidokuBlock {
            val line = makeLine(id, 100.0, 100.0, 140.0, 260.0, text = text, confidence = 0.99f)
            return AidokuBlock(
                id = id,
                lines = listOf(line),
                bounds = line.bounds,
                polygon = line.polygon,
                vertical = true,
                readingOrder = id,
                sourceText = text,
                balloon = balloon,
                detectedBalloon = balloon,
            )
        }
        val b = AidokuRect(80.0, 80.0, 200.0, 300.0)
        assertTrue(AidokuRoleFilter.isFragment(mkBlock(0, "9000000000000", balloon = null), emptyList()))
        assertTrue(AidokuRoleFilter.isFragment(mkBlock(1, "OOOOOOO", balloon = null), emptyList()))
        assertFalse(AidokuRoleFilter.isFragment(mkBlock(2, "AAAAAAA", balloon = b), emptyList()))

        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(3, "……", balloon = b)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(4, "!!", balloon = null)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(5, "9000000000000", balloon = b)))
        assertTrue(AidokuRoleFilter.keepsSource(mkBlock(6, "OOOOOOO", balloon = null)))
        assertFalse(AidokuRoleFilter.keepsSource(mkBlock(7, "どうしたの？", balloon = b)))
    }

    @Test
    fun tinySubEightPixelRegionAndTiltedHorizontalRegionValidateWithPageProgress() {
        // Sub-8px tiny line must be marked preserveOriginal/INTENTIONALLY_KEPT before Renderer/LLM.
        val tinyLine = makeLine(0, 10.0, 10.0, 15.0, 24.0, text = "あ", vertical = true)
        val tinyBlock = AidokuBlock(
            id = 0,
            lines = listOf(tinyLine),
            bounds = tinyLine.bounds,
            polygon = tinyLine.polygon,
            vertical = true,
            readingOrder = 0,
            sourceText = "あ",
        )
        val tinyReg = aidokuBlockToTextRegion(tinyBlock, pageWidth = 400, pageHeight = 400)
        assertTrue((tinyReg.x1 - tinyReg.x0) < 8f)

        // Tilted (~15 deg clockwise) horizontal lettering block computes matching angle & PageProgress geometry.
        val rad = Math.toRadians(15.0)
        val cos = kotlin.math.cos(rad).toFloat()
        val sin = kotlin.math.sin(rad).toFloat()
        val raw = listOf(-80f to -20f, 80f to -20f, 80f to 20f, -80f to 20f)
        val tiltedQuad = raw.map { (dx, dy) ->
            Pt(200f + dx * cos - dy * sin, 200f + dx * sin + dy * cos)
        }
        val tiltedLine = AidokuLine(
            id = 1,
            polygon = tiltedQuad,
            bounds = AidokuRect.fromPoints(tiltedQuad),
            vertical = false,
            detectionScore = 0.95f,
            text = "しっぽ…",
            confidence = 0.96f,
        )
        val tiltedBlock = AidokuBlock(
            id = 1,
            lines = listOf(tiltedLine),
            bounds = tiltedLine.bounds,
            polygon = tiltedQuad,
            vertical = false,
            readingOrder = 1,
            sourceText = "しっぽ…",
        )
        val tiltedReg = aidokuBlockToTextRegion(tiltedBlock, pageWidth = 400, pageHeight = 400)
        assertTrue("Expected abs(angle) >= 14, got ${tiltedReg.angle}", kotlin.math.abs(tiltedReg.angle - 15f) < 0.2f)
        tiltedReg.translatedText = "꼬리…"
        val progress = PageProgress.capture(400, 400, listOf(tiltedReg), listOf(RegionState.TRANSLATED), emptySet())
        progress.validateFor(400, 400)

        // Verify buildAidokuExtraAllow emits expanded PixelBounds for separated readingLines (furigana).
        val rubyLine = makeLine(2, 170.0, 20.0, 188.0, 90.0, text = "るび", vertical = true)
        val hostLine = makeLine(3, 120.0, 20.0, 150.0, 120.0, text = "漢字", vertical = true)
        val hostBlock = AidokuBlock(
            id = 3,
            lines = listOf(hostLine),
            bounds = hostLine.bounds,
            polygon = hostLine.polygon,
            vertical = true,
            readingOrder = 3,
            sourceText = "漢字",
            readingLines = listOf(rubyLine),
        )
        val hostReg = aidokuBlockToTextRegion(hostBlock, pageWidth = 400, pageHeight = 400)
        val extraAllow = buildAidokuExtraAllow(
            regions = listOf(hostReg),
            erasedFlags = booleanArrayOf(true),
            blocksSnapshot = listOf(hostBlock),
            refinedErased = listOf(hostBlock),
            pageW = 400,
            pageH = 400,
        )
        val hostExtras = extraAllow[hostReg]
        assertNotNull(hostExtras)
        assertTrue(hostExtras!!.any { it.left <= 166 && it.right >= 192 })
    }
}
