package li.joye.yakuyomi.engine

import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicInteger

class AidokuPhase4Test {

    @Test
    fun glossaryVotesRubyDoubleWeightSubNameTieBreakPinHideAndJsonRoundTrip() {
        val g = AidokuGlossary()
        assertTrue(AidokuGlossary.isName("J.K. Rowling"))
        assertFalse(AidokuGlossary.isName("これは文です。"))
        assertEquals("カオラスー", AidokuGlossary.normalized("カオラ・スー"))
        assertEquals("アーサー", AidokuGlossary.normalized("ア〜サｰ"))

        // Single vote does not settle; 2 votes settle.
        g.record(listOf(AidokuTerm("純太", "준타")))
        assertTrue(g.page(listOf("純太だよ")).isEmpty())
        g.record(listOf(AidokuTerm("純太", "준타")))
        assertEquals(listOf(AidokuTerm("純太", "준타")), g.page(listOf("純太だよ")))

        // Ruby-marked term contributes 2 votes immediately.
        val read = AidokuGlossary.markReadTerms(
            listOf(AidokuTerm("園咲甘莉", "소노자키 아마리")),
            listOf(
                AidokuBlock(
                    id = 0,
                    lines = emptyList(),
                    bounds = AidokuRect(0.0, 0.0, 10.0, 10.0),
                    polygon = emptyList(),
                    vertical = true,
                    readingOrder = 0,
                    sourceText = "園咲甘莉",
                    readings = listOf("園咲=そのさき"),
                ),
            ),
        )
        assertTrue(read[0].read)
        g.record(read)
        assertEquals("소노자키 아마리", g.page(listOf("園咲甘莉")).single().target)

        // Sub-name tie-breaker: 茜純太 tied 2-2 between "아카네 준타" and "아카네 쥰타" picks "아카네 준타".
        repeat(2) {
            g.record(
                listOf(
                    AidokuTerm("茜純太", "아카네 준타"),
                    AidokuTerm("茜純太", "아카네 쥰타"),
                ),
            )
        }
        assertEquals("아카네 준타", g.page(listOf("茜純太")).single().target)

        // Pin & hide override votes; JSON round-trip preserves state.
        g.pin("純太", "준태")
        assertEquals("준태", g.page(listOf("純太")).single().target)
        g.hide("純太", true)
        assertTrue(g.page(listOf("純太")).isEmpty())

        val reloaded = AidokuGlossary.fromJson(g.toJson())
        assertEquals(g.pages, reloaded.pages)
        assertTrue(reloaded.page(listOf("純太")).isEmpty())
        assertEquals("소노자키 아마리", reloaded.page(listOf("園咲甘莉")).single().target)
    }

    @Test
    fun chunkPlannerBalancesOverCapAndRespectsByteLimit() {
        val queries33 = List(33) { "line-$it" }
        val chunks = LlmTranslator.planTranslationChunks(queries33)
        assertEquals(2, chunks.size)
        assertEquals(16, chunks[0].count())
        assertEquals(17, chunks[1].count())

        val big = List(4) { "あ".repeat(20_000) } // 60KB each -> 240KB total
        val byteChunks = LlmTranslator.planTranslationChunks(big, maxSegments = 32, maxSourceBytes = 128 * 1024)
        assertEquals(2, byteChunks.size)
        assertEquals(2, byteChunks[0].count())
        assertEquals(2, byteChunks[1].count())
    }

    @Test
    fun protocolBuildsChatAndResponsesSchemasAndParsesControlCharsAndTerms() {
        val seg = AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.2, 0.3, 0.4), listOf("園咲=そのさき"))
        assertEquals(listOf(200, 100, 600, 400), AidokuTranslationProtocol.gemmaBox2D(seg.bounds!!).toList())

        val chatReq = JSONObject(
            AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "custom",
                apiProtocol = "chat_completions",
                sourceLanguage = "Japanese",
                targetLanguage = "Korean",
                segments = listOf(seg),
                temperature = 1.0,
                thinking = false,
                samplingSeed = 0,
                imageBase64Jpeg = "AAAA",
                collectsTerms = true,
                glossaryText = "園咲=소노자키",
            ),
        )
        assertTrue(chatReq.has("response_format"))
        assertEquals(1.0, chatReq.getDouble("temperature"), 1e-9)

        val respReq = JSONObject(
            AidokuTranslationProtocol.buildRequestJson(
                model = "gpt-test",
                provider = "openai",
                apiProtocol = "responses",
                sourceLanguage = "auto",
                targetLanguage = "Korean",
                segments = listOf(seg),
                temperature = null,
                thinking = false,
                samplingSeed = 1,
                imageBase64Jpeg = "AAAA",
                collectsTerms = false,
            ),
        )
        assertTrue(respReq.has("text"))
        assertTrue(respReq.getString("instructions").contains("Japanese, Chinese"))

        // Control char fallback inside envelope JSON + lenient malformed terms drop.
        val envelope = "{\"translations\":[{\"id\":\"v2-block-0\",\"text\":\"안녕\n하세요\",\"type\":\"dialogue\"}],\"terms\":[{\"source\":\"園咲\",\"target\":\"소노자키\"},{\"source\":\"bad\"}]}"
        val chatBody = JSONObject()
            .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to envelope))))
            .put("usage", mapOf("prompt_tokens" to 10, "completion_tokens" to 5))
            .toString()
        val parsed = AidokuTranslationProtocol.parseResponse(chatBody, "chat_completions", listOf("v2-block-0"), true, true)
        assertEquals("안녕 하세요", parsed.translations.single().text)
        assertEquals(AidokuTextRole.DIALOGUE, parsed.translations.single().textRole)
        assertEquals(listOf(AidokuTerm("園咲", "소노자키")), parsed.terms)
        assertEquals(Usage(10, 5), parsed.usage)

        // Length truncation maps to FailureKind.OUTPUT_LIMIT.
        val truncBody = JSONObject()
            .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "length", "message" to mapOf("content" to ""))))
            .toString()
        val truncErr = runCatching {
            AidokuTranslationProtocol.parseResponse(truncBody, "chat_completions", listOf("v2-block-0"), true, false)
        }.exceptionOrNull() as? ClassifiedTranslationFailure
        assertNotNull(truncErr)
        assertEquals(FailureKind.OUTPUT_LIMIT, truncErr!!.failure.kind)
    }

    @Test
    fun translatorRetriesWithIncrementedSeedAndFallsBackToSecondaryModel() = runBlocking {
        val primaryCalls = AtomicInteger(0)
        val fallbackCalls = AtomicInteger(0)
        val seenSeeds = mutableListOf<Int>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/primary") { ex ->
            val body = ex.requestBody.bufferedReader().readText()
            val req = JSONObject(body)
            synchronized(seenSeeds) { seenSeeds.add(req.optInt("seed", -1)) }
            val n = primaryCalls.incrementAndGet()
            val reply = if (n == 1) {
                // Truncated response triggers retry with seed 1.
                """{"choices":[{"index":0,"finish_reason":"length","message":{"content":""}}]}"""
            } else {
                // Second invalid JSON triggers fallback.
                """{"choices":[{"index":0,"finish_reason":"stop","message":{"content":"not-json"}}]}"""
            }
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.createContext("/fallback") { ex ->
            fallbackCalls.incrementAndGet()
            val env = """{"translations":[{"id":"v2-block-0","text":"안녕하세요","type":"dialogue"}],"terms":[]}"""
            val reply = JSONObject()
                .put("choices", listOf(mapOf("index" to 0, "finish_reason" to "stop", "message" to mapOf("content" to env))))
                .toString()
            val bytes = reply.toByteArray(Charsets.UTF_8)
            ex.responseHeaders.add("Content-Type", "application/json")
            ex.sendResponseHeaders(200, bytes.size.toLong())
            ex.responseBody.use { it.write(bytes) }
        }
        server.start()
        try {
            val port = server.address.port
            val cfg = TranslatorConfig(
                provider = "custom",
                model = "primary-m",
                apiBase = "http://127.0.0.1:$port/primary",
                toLangName = "Korean",
                fromLangName = "Japanese",
                retryCount = 1,
                aidokuProtocol = true,
                fallback = FallbackTranslatorConfig(
                    provider = "custom",
                    model = "fallback-m",
                    apiBase = "http://127.0.0.1:$port/fallback",
                    retryCount = 0,
                ),
            )
            LlmTranslator("", cfg).use { tr ->
                tr.setFallbackApiKey("")
                val res = tr.translateAidokuPage(
                    segments = listOf(AidokuSegmentInput("v2-block-0", "こんにちは", doubleArrayOf(0.1, 0.1, 0.2, 0.2))),
                    sourceLanguage = "Japanese",
                    targetLanguage = "Korean",
                    collectsTerms = true,
                )
                assertNull(res.error)
                assertEquals("안녕하세요", res.translations.single().text)
                assertEquals(2, primaryCalls.get())
                assertEquals(1, fallbackCalls.get())
                assertEquals(listOf(0, 1), seenSeeds)
            }
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun translationContextPreservesHistoricalHashesAndSeparatesAidokuProtocol() {
        val legacyCfg = TranslatorConfig()
        val aidokuCfg = legacyCfg.copy(aidokuProtocol = true)
        val cLegacy = TranslationContext.fromTranslator(legacyCfg)
        val cAidoku = TranslationContext.fromTranslator(aidokuCfg)
        assertNotEquals(cLegacy.semanticFingerprint, cAidoku.semanticFingerprint)

        // Endpoint/model/retry/fallback must not alter Aidoku context fingerprint.
        val cAidokuOther = TranslationContext.fromTranslator(
            aidokuCfg.copy(
                model = "other-model",
                apiBase = "https://example.invalid/v1",
                retryCount = 3,
                fallback = FallbackTranslatorConfig("custom", "fb-model"),
            ),
        )
        assertEquals(cAidoku.semanticFingerprint, cAidokuOther.semanticFingerprint)

        val ocrCtx = TranslationContext.forOcrPolicy(0)
        val pDefault = TranslationContext.forPipeline(cLegacy, ocrCtx, null)!!
        val pRtl = TranslationContext.forPipeline(cLegacy, ocrCtx, null, 16, AidokuReadingDirection.RIGHT_TO_LEFT)!!
        val pLtr = TranslationContext.forPipeline(cLegacy, ocrCtx, null, 16, AidokuReadingDirection.LEFT_TO_RIGHT)!!
        assertEquals(pDefault, pRtl)
        assertNotEquals(pRtl, pLtr)
    }
}
