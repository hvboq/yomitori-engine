package li.joye.yakuyomi.engine

import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Protocol
import okhttp3.Request
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

class Cycle1EngineHardeningTest {
    @Test fun slantedReverseReadGuardsSubstantiveVerticalTextWhileRecoveringEmptyOrNoiseReads() {
        // 1. Valid substantive vertical text must NOT be overwritten by a 1-char upside-down noise token.
        assertFalse(
            shouldPreferReversedSlantedRead(
                originalText = "なんだこれ！",
                originalProb = 0.87f,
                reversedText = "ー",
                reversedProb = 0.96f,
                minProbability = 0.5f,
            ),
        )
        // 2. Valid substantive vertical text with high confidence (> 0.97) skips extra inference and rejects tiny gains.
        assertTrue(canSkipReversedSlantedRead("西の空", 0.985f, 0.5f))
        assertFalse(
            shouldPreferReversedSlantedRead(
                originalText = "西の空",
                originalProb = 0.975f,
                reversedText = "広い道",
                reversedProb = 0.99f,
                minProbability = 0.5f,
            ),
        )
        // 3. Non-substantive 1-stroke upside-down hallucination ("ー" at 0.98) MUST NOT skip and MUST yield to substantive text.
        assertFalse(canSkipReversedSlantedRead("ー", 0.985f, 0.5f))
        assertTrue(
            shouldPreferReversedSlantedRead(
                originalText = "ー",
                originalProb = 0.985f,
                reversedText = "広い道",
                reversedProb = 0.92f,
                minProbability = 0.5f,
            ),
        )
        // 4. Empty or low-confidence upside-down reads still recover cleanly.
        assertTrue(
            shouldPreferReversedSlantedRead(
                originalText = "",
                originalProb = 0f,
                reversedText = "秋の空",
                reversedProb = 0.82f,
                minProbability = 0.5f,
            ),
        )
        assertTrue(
            shouldPreferReversedSlantedRead(
                originalText = "誤読",
                originalProb = 0.62f,
                reversedText = "広い道",
                reversedProb = 0.96f,
                minProbability = 0.5f,
            ),
        )
    }

    @Test fun http422ThinkingParameterRejectionTriggersSelfHealingHintOnlyForThinkingErrors() {
        val pydanticThinkingBody =
            """{"detail":[{"type":"extra_forbidden","loc":["body","thinking"],"msg":"Extra inputs are not permitted"}]}"""
        val req = Request.Builder().url("https://api.example.invalid/v1/chat/completions").build()
        val thinkingResp = Response.Builder()
            .request(req)
            .protocol(Protocol.HTTP_1_1)
            .code(422)
            .message("Unprocessable Entity")
            .body(pydanticThinkingBody.toResponseBody("application/json".toMediaType()))
            .build()
        val failure = assertThrows(HttpStatusFailure::class.java) {
            readBoundedResponse(thinkingResp)
        }
        assertEquals(422, failure.status)
        assertTrue(failure.thinkingRejected)

        val unrelated422 = Response.Builder()
            .request(req)
            .protocol(Protocol.HTTP_1_1)
            .code(422)
            .message("Unprocessable Entity")
            .body("""{"detail":"messages must not be empty"}""".toResponseBody("application/json".toMediaType()))
            .build()
        val normalFailure = assertThrows(HttpStatusFailure::class.java) {
            readBoundedResponse(unrelated422)
        }
        assertEquals(422, normalFailure.status)
        assertFalse(normalFailure.thinkingRejected)
    }

    @Test fun turkishDefaultLocaleDoesNotBreakProviderRulesThinkingDetectionOrModelDiscovery() {
        val previous = Locale.getDefault()
        try {
            Locale.setDefault(Locale.forLanguageTag("tr-TR"))
            assertTrue(
                LlmTranslator.isThinkingParamRejection(
                    "HTTP 400 INVALID_ARGUMENT: THINKING LEVEL MINIMAL IS NOT SUPPORTED",
                ),
            )
            assertTrue(
                LlmTranslator.isThinkingParamRejection(
                    "HTTP 422 UNPROCESSABLE: REASONING_EFFORT IS UNSUPPORTED",
                ),
            )
            // Under Turkish locale, 'I'.lowercase() is 'ı', which previously missed o1-mini and gemini-2.5-pro rules.
            val o1Params = LlmProviders.requestParams("openai", "O1-MINI", thinking = false, temperature = 0.3)
            assertFalse("o1-mini must omit temperature even under tr_TR locale", "temperature" in o1Params)

            val resolved = ModelSet.resolve(
                listOf(
                    "MANGA_REC_V03_MIXED.ncnn.param" to "/models/ocr_mixed.param",
                    "MANGA_REC_V03.ncnn.param" to "/models/ocr_base.param",
                    "KOHARU_RFDETR_648.ncnn.param" to "/models/layout.param",
                    "MANGA_DET_V03.ncnn.param" to "/models/det.param",
                    "MASK_UNET_S6.ncnn.param" to "/models/mask.param",
                    "AOT_1024.ncnn.param" to "/models/aot.param",
                    "MANGA_NGRAM_V03.BIN" to "/models/manga_ngram_v03.bin",
                ),
            )
            assertNotNull(resolved)
            assertEquals("/models/ocr_base.param", resolved!!.ocr)
            assertEquals("/models/manga_ngram_v03.bin", resolved.ngramBin)
        } finally {
            Locale.setDefault(previous)
        }
    }

    @Test fun glossaryEntryEncodedBytesUsesExplicitUtf8Length() {
        val entry = GlossaryEntry("한글원문", "한국어번역", "주석메모")
        assertEquals(entry.json.toByteArray(Charsets.UTF_8).size, entry.encodedBytes)
    }
}
