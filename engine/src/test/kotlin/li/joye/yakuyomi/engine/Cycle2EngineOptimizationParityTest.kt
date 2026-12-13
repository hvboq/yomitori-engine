package li.joye.yakuyomi.engine

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

@OptIn(InternalEngineApi::class)
class Cycle2EngineOptimizationParityTest {

    @Test
    fun speculativePredictionSkipsLikelyEchoedDigitsAndAsciiPunctuationWhilePreservingExactVerification() {
        fun region(text: String) = TextRegion(
            lines = listOf(
                TextLine(listOf(Pt(10f, 10f), Pt(60f, 10f), Pt(60f, 40f), Pt(10f, 40f)), 0.99f).apply {
                    direction = "h"
                    this.text = text
                },
            ),
            direction = "h",
        )

        val dialogue = region("明日もよろしくね")
        val pageNum = region("14")
        val punct = region("!?")
        val regions = listOf(dialogue, pageNum, punct)
        val selection = selectOcrRegions(regions, emptySet())
        assertEquals(3, selection.ready.size)

        val predicted = predictedSpeculativeErasedMask(regions, previousStates = null, selection = selection)
        assertArrayEquals(booleanArrayOf(true, false, false), predicted)

        // When LLM echoes "14" and "!?", TextFilter drops both and keeps only dialogue -> speculative HIT!
        dialogue.translatedText = "내일도 잘 부탁해"
        pageNum.translatedText = "14"
        punct.translatedText = "!?"
        val keptWhenEchoed = TextFilter.apply(selection.ready, null)
        assertEquals(listOf(dialogue), keptWhenEchoed)
        val statesWhenEchoed = resolvedRegionStates(regions, null, selection, keptWhenEchoed.toSet())
        assertTrue(speculativeErasedMatches(predicted, statesWhenEchoed))

        // If LLM unexpectedly translates "14" -> "열넷", speculativeErasedMatches safely returns false -> fallback!
        pageNum.translatedText = "열넷"
        val keptWhenTranslated = TextFilter.apply(selection.ready, null)
        assertEquals(listOf(dialogue, pageNum), keptWhenTranslated)
        val statesWhenTranslated = resolvedRegionStates(regions, null, selection, keptWhenTranslated.toSet())
        assertFalse(speculativeErasedMatches(predicted, statesWhenTranslated))
    }

    @Test
    fun llmTranslatorCanStartRequestDetectsClosedLifetimeInvalidUrlAndUnsupportedPostProcess() {
        val valid = LlmTranslator(
            apiKey = "",
            cfg = TranslatorConfig(provider = "custom", apiBase = "http://127.0.0.1:18432/v1", model = "test-model"),
        )
        assertTrue(valid.canStartRequest())
        valid.close()
        assertFalse("Closed translator must fail canStartRequest()", valid.canStartRequest())

        val invalidCleartextRemote = LlmTranslator(
            apiKey = "secret",
            cfg = TranslatorConfig(provider = "custom", apiBase = "http://example.com/v1", model = "test-model"),
        )
        try {
            assertFalse(invalidCleartextRemote.canStartRequest())
        } finally {
            invalidCleartextRemote.close()
        }

        val withPostProcess = LlmTranslator(
            apiKey = "",
            cfg = TranslatorConfig(provider = "custom", apiBase = "http://127.0.0.1:18432/v1", model = "test-model"),
            postProcess = { it },
        )
        try {
            assertTrue(withPostProcess.canStartRequest(TranslationPromptOptions.EMPTY))
            val nonEmptyOpts = TranslationPromptOptions(listOf(GlossaryEntry("先生", "선생님")))
            assertFalse(withPostProcess.canStartRequest(nonEmptyOpts))
        } finally {
            withPostProcess.close()
        }
    }

    @Test
    fun chainedSquareDilationAndPrecheckedContourMoatMatchDirectComputationBitForBit() {
        val w = 53
        val h = 47
        val rng = Random(20261213)
        repeat(20) {
            val base = IntArray(w * h) {
                if (rng.nextInt(100) < 12) 0xFFFFFFFF.toInt() else 0xFF000000.toInt()
            }
            val direct3 = base.copyOf().also { dilateBinaryMask(it, w, h, 3) }
            val direct4 = base.copyOf().also { dilateBinaryMask(it, w, h, 4) }
            val direct12 = base.copyOf().also { dilateBinaryMask(it, w, h, 12) }

            val chainedInner = base.copyOf().also { dilateBinaryMask(it, w, h, 3) }
            val chainedOuter = chainedInner.copyOf().also { dilateBinaryMask(it, w, h, 4 - 3) }
            val chainedClear = chainedOuter.copyOf().also { dilateBinaryMask(it, w, h, 12 - 4) }

            assertArrayEquals(direct3, chainedInner)
            assertArrayEquals(direct4, chainedOuter)
            assertArrayEquals(direct12, chainedClear)
        }

        // ContourMoatGeometry reuse parity
        val roiW = 40
        val roiH = 40
        val stroke = IntArray(roiW * roiH) { 0xFF000000.toInt() }
        for (y in 14..25) for (x in 15..24) {
            if (x == 18 || y == 20) stroke[y * roiW + x] = 0xFFFFFFFF.toInt()
        }
        val pageArgb = IntArray(roiW * roiH) { 0xFFFFFFFF.toInt() }
        val geom = contourMoatGeometrySupport(
            allTextMask = stroke,
            regionStrokeMask = stroke,
            roiWidth = roiW,
            roiHeight = roiH,
            roiPageLeft = 10,
            roiPageTop = 10,
            pageWidth = 100,
            pageHeight = 100,
            coreLeft = 14,
            coreTop = 13,
            coreRight = 26,
            coreBottom = 27,
        )
        assertTrue(geom != null)
        val uncached = classifyContourMoatFlatBackground(
            pageArgb = pageArgb,
            allTextMask = stroke,
            regionStrokeMask = stroke,
            roiWidth = roiW,
            roiHeight = roiH,
            roiPageLeft = 10,
            roiPageTop = 10,
            pageWidth = 100,
            pageHeight = 100,
            coreLeft = 14,
            coreTop = 13,
            coreRight = 26,
            coreBottom = 27,
            precheckedGeometry = null,
        )
        val cached = classifyContourMoatFlatBackground(
            pageArgb = pageArgb,
            allTextMask = stroke,
            regionStrokeMask = stroke,
            roiWidth = roiW,
            roiHeight = roiH,
            roiPageLeft = 10,
            roiPageTop = 10,
            pageWidth = 100,
            pageHeight = 100,
            coreLeft = 14,
            coreTop = 13,
            coreRight = 26,
            coreBottom = 27,
            precheckedGeometry = geom,
        )
        assertEquals(uncached, cached)
    }

    @Test
    fun batchedGroupingRectCallbackMatchesSingleRowCallbackAndCachesWireJson() {
        val w = 160
        val h = 220
        val image = IntArray(w * h) { 0xFFFFFFFF.toInt() }
        // Dark capsule top line (y=20..50, x=20..120), bright bottom line (y=60..90, x=20..120)
        for (y in 20 until 50) for (x in 20 until 120) image[y * w + x] = 0xFF101010.toInt()
        val lineDark = TextLine(listOf(Pt(24f, 24f), Pt(116f, 24f), Pt(116f, 46f), Pt(24f, 46f)), 0.9f).apply {
            direction = "h"
            text = ""
        }
        val lineBright = TextLine(listOf(Pt(24f, 64f), Pt(116f, 64f), Pt(116f, 86f), Pt(24f, 86f)), 0.9f).apply {
            direction = "h"
            text = "見出し"
        }
        val merged = listOf(TextRegion(listOf(lineDark, lineBright), "h"))
        val rowReader: (Int, Int, IntArray) -> Unit = { x, y, dst ->
            System.arraycopy(image, y * w + x, dst, 0, dst.size)
        }
        var rectCalls = 0
        val rectReader: (Int, Int, Int, Int, IntArray) -> Unit = { x, y, rw, rh, dst ->
            rectCalls++
            for (dy in 0 until rh) {
                System.arraycopy(image, (y + dy) * w + x, dst, dy * rw, rw)
            }
        }
        val byRow = splitOppositePolarityRegions(merged, w, h, readArgbRow = rowReader)
        val byRect = splitOppositePolarityRegions(merged, w, h, readArgbRow = rowReader, readArgbRect = rectReader)
        assertTrue(rectCalls in 1..4)
        assertEquals(byRow.size, byRect.size)
        assertEquals(2, byRect.size)

        val options = TranslationPromptOptions(
            glossary = listOf(GlossaryEntry("先輩", "선배", "호칭")),
            styleNote = "자연스러운 구어체",
        )
        val firstWire = options.wireJson()
        val secondWire = options.wireJson()
        assertSame(firstWire, secondWire)

        val scratchClass = Class.forName("li.joye.yakuyomi.engine.Ocr\$OcrLineScratch")
        val ctor = scratchClass.getDeclaredConstructor().apply { isAccessible = true }
        val scratch = ctor.newInstance()
        val chwMethod = scratchClass.getDeclaredMethod("chw", Int::class.javaPrimitiveType, Boolean::class.javaPrimitiveType)
            .apply { isAccessible = true }
        val reusedLarge = chwMethod.invoke(scratch, 128, false) as FloatArray
        val reusedSmaller = chwMethod.invoke(scratch, 96, false) as FloatArray
        val exactSized = chwMethod.invoke(scratch, 96, true) as FloatArray
        assertSame("Growing scratch must reuse larger CHW array when exact size is not required", reusedLarge, reusedSmaller)
        assertEquals(96, exactSized.size)
        assertFalse(reusedLarge === exactSized)

        val ocrClass = Class.forName("li.joye.yakuyomi.engine.Ocr")
        assertEquals(8, ocrClass.declaredMethods.single { it.name == "transformedStripFromSource" }.parameterCount)
        assertEquals(2, ocrClass.declaredMethods.single { it.name == "stripBufferToChwWithMargin" }.parameterCount)
    }
}
