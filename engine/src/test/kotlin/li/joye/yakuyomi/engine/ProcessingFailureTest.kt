package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.io.InterruptedIOException
import java.lang.reflect.Modifier
import java.net.ConnectException
import java.net.NoRouteToHostException
import java.net.SocketException
import java.net.SocketTimeoutException
import java.net.UnknownHostException
import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLHandshakeException

class ProcessingFailureTest {
    @Test fun requestHttpStatusClassificationUsesOnlyTheStructuredStatus() {
        val statuses = mapOf(
            301 to FailureKind.HTTP_REQUEST,
            400 to FailureKind.HTTP_REQUEST,
            401 to FailureKind.AUTH,
            403 to FailureKind.AUTH,
            404 to FailureKind.HTTP_REQUEST,
            408 to FailureKind.HTTP_REQUEST,
            429 to FailureKind.RATE_LIMIT,
            500 to FailureKind.HTTP_SERVER,
            502 to FailureKind.HTTP_SERVER,
            503 to FailureKind.HTTP_SERVER,
            504 to FailureKind.HTTP_SERVER,
            599 to FailureKind.HTTP_SERVER,
        )
        for ((status, kind) in statuses) {
            val original = HttpStatusFailure(status, false)
            val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
                withTranslationRequestFailure { throw original }
            }
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, kind), translationFailure(classified))
            assertSame(original, translationFailureCause(classified))
            assertEquals("HTTP $status", classified.message)
        }
    }

    @Test fun requestTransportClassificationDoesNotCopySensitiveMessages() {
        val failures = listOf(
            UnknownHostException(SECRET) to FailureKind.DNS,
            ConnectException(SECRET) to FailureKind.CONNECTION,
            NoRouteToHostException(SECRET) to FailureKind.CONNECTION,
            SocketException(SECRET) to FailureKind.CONNECTION,
            IOException(SECRET) to FailureKind.CONNECTION,
            SocketTimeoutException(SECRET) to FailureKind.TIMEOUT,
            InterruptedIOException(SECRET) to FailureKind.TIMEOUT,
            SSLHandshakeException(SECRET) to FailureKind.TLS,
            ResponseTooLarge() to FailureKind.INVALID_RESPONSE,
        )
        for ((original, kind) in failures) {
            val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
                withTranslationRequestFailure { throw original }
            }
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, kind), classified.failure)
            assertSame(original, classified.cause)
            assertFalse(classified.message.orEmpty().contains(SECRET))
            assertFalse(classified.failure.toString().contains(SECRET))
        }
    }

    @Test fun unrelatedExceptionsAndMessagesDoNotPretendToBeTransportFailures() {
        for (error in listOf(
            IllegalArgumentException("HTTP 401 UnknownHostException $SECRET"),
            IllegalStateException(UnknownHostException(SECRET)),
        )) {
            val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
                withTranslationRequestFailure { throw error }
            }
            assertEquals(FailureKind.UNKNOWN, classified.failure.kind)
        }
        assertEquals(FailureKind.UNKNOWN, translationFailure(UnknownHostException(SECRET)).kind)
    }

    @Test fun requestAndProtocolBoundariesPreserveCancellationAndFatalIdentity() {
        for (original in listOf(CancellationException(SECRET), LinkageError(SECRET), AssertionError(SECRET))) {
            val requestError = assertThrows(Throwable::class.java) {
                withTranslationRequestFailure { throw original }
            }
            val protocolError = assertThrows(Throwable::class.java) {
                withInvalidTranslationResponse { throw original }
            }
            assertSame(original, requestError)
            assertSame(original, protocolError)
        }
    }

    @Test fun protocolAttributionSurvivesTheOuterRequestBoundary() {
        val original = IllegalArgumentException(SECRET)
        val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
            withTranslationRequestFailure {
                withInvalidTranslationResponse { throw original }
            }
        }
        assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE), classified.failure)
        assertSame(original, translationFailureCause(classified))
        assertFalse(classified.message.orEmpty().contains(SECRET))
    }

    @Test fun exactStructuredLengthReasonHasItsOwnSafeFailureKind() {
        val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
            requireCompleteTranslationResponse("length")
        }
        assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.OUTPUT_LIMIT), classified.failure)
        assertTrue(translationFailureCause(classified) is IllegalArgumentException)
        assertEquals("Translation output limit reached", translationFailureCause(classified).message)
        assertEquals(
            "ProcessingFailure(stage=TRANSLATE, kind=OUTPUT_LIMIT)",
            classified.failure.toString(),
        )
    }

    @Test fun emptyAndStopFinishReasonsRemainCompatibleWithCompleteBatches() {
        for (finish in listOf("", "stop")) {
            withTranslationRequestFailure {
                withInvalidTranslationResponse { requireCompleteTranslationResponse(finish) }
            }
            assertEquals(
                listOf("first", "second"),
                parseClassifiedTranslations("<|2|>second\n<|1|>first", 2, null),
            )
        }
    }

    @Test fun otherExplicitFinishReasonsRemainInvalidAndDoNotCopyTheirValue() {
        for (finish in listOf("content_filter", "tool_calls", "Length", " length", "length ", "length\n", SECRET)) {
            val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
                requireCompleteTranslationResponse(finish)
            }
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.INVALID_RESPONSE), classified.failure)
            assertEquals("Incomplete completion", translationFailureCause(classified).message)
            assertFalse(classified.message.orEmpty().contains(SECRET))
            assertFalse(classified.failure.toString().contains(SECRET))
        }
    }

    @Test fun outputLimitAttributionAndIdentitySurviveBothOuterBoundaries() {
        val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
            requireCompleteTranslationResponse("length")
        }
        val actual = assertThrows(ClassifiedTranslationFailure::class.java) {
            withTranslationRequestFailure {
                withInvalidTranslationResponse { throw classified }
            }
        }
        assertSame(classified, actual)
        assertEquals(FailureKind.OUTPUT_LIMIT, translationFailure(actual).kind)
        assertEquals(classified.failure, pipelineFailure("translate", actual))
        assertEquals(ProcessingFailure(ProcessingStage.OCR, FailureKind.UNKNOWN), pipelineFailure("ocr", actual))
    }

    @Test fun missingDuplicateBlankAndTruncatedIdsRejectTheEntireResponse() {
        for (raw in listOf(
            "",
            "<|1|>first",
            "<|1|>first\n<|1|>second",
            "<|1|>first\n<|2|>\u200B\uFEFF",
            "<|1|>first\n<|2>second",
            "<think>unfinished <|1|>first\n<|2|>second",
        )) {
            val classified = assertThrows(ClassifiedTranslationFailure::class.java) {
                parseClassifiedTranslations(raw, 2, null)
            }
            assertEquals(FailureKind.INVALID_RESPONSE, classified.failure.kind)
            assertEquals(ProcessingStage.TRANSLATE, classified.failure.stage)
            assertTrue(translationFailureCause(classified) is IllegalArgumentException)
        }
    }

    @Test fun postProcessNetworkExceptionsCannotAcquireRequestAttribution() {
        for (original in listOf(
            UnknownHostException(SECRET),
            SocketTimeoutException(SECRET),
            SSLHandshakeException(SECRET),
            IOException(SECRET),
        )) {
            var callbacks = 0
            val actual = assertThrows(Exception::class.java) {
                parseClassifiedTranslations("<|1|>one\n<|2|>two", 2) {
                    callbacks++
                    throw original
                }
            }
            assertSame(original, actual)
            assertEquals(1, callbacks)
            assertEquals(ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.UNKNOWN), translationFailure(actual))
        }
    }

    @Test fun postprocessedFormattingOnlyTextIsAResponseValidationFailure() {
        for (target in listOf("", " \t", "\u200B\uFEFF\u200D")) {
            val error = assertThrows(ClassifiedTranslationFailure::class.java) {
                parseClassifiedTranslations("<|1|>one\n<|2|>two", 2) { target }
            }
            assertEquals(FailureKind.INVALID_RESPONSE, error.failure.kind)
        }
    }

    @Test fun successfulPostprocessingPreservesIdOrderingAndVisibleJoiners() {
        val callbacks = mutableListOf<String>()
        val actual = parseClassifiedTranslations("<|2|>한\u200B글\n<|1|>first", 2) {
            callbacks += it
            "$it!"
        }
        assertEquals(listOf("first", "한\u200B글"), callbacks)
        assertEquals(listOf("first!", "한\u200B글!"), actual)
    }

    @Test fun concurrentCallMetadataDoesNotReplaceAnotherCallOrSuccess() {
        val pool = Executors.newFixedThreadPool(4)
        try {
            val results = (0 until 30).map { index ->
                pool.submit(Callable {
                    val source = listOf("neutral source $index")
                    try {
                        withTranslationRequestFailure {
                            when (index % 3) {
                                0 -> throw UnknownHostException(SECRET)
                                1 -> throw HttpStatusFailure(429, false)
                                else -> "translated"
                            }
                        }
                        LlmTranslator.TranslateResult(source)
                    } catch (error: ClassifiedTranslationFailure) {
                        LlmTranslator.TranslateResult(
                            source,
                            error = safeHttpError(translationFailureCause(error)),
                            failure = translationFailure(error),
                        )
                    }
                })
            }.map { it.get(5, TimeUnit.SECONDS) }
            results.forEachIndexed { index, result ->
                assertEquals(listOf("neutral source $index"), result.translations)
                assertEquals(
                    when (index % 3) {
                        0 -> FailureKind.DNS
                        1 -> FailureKind.RATE_LIMIT
                        else -> null
                    },
                    result.failure?.kind,
                )
                assertEquals(index % 3 == 2, result.error == null)
                assertNull(result.raw)
            }
        } finally {
            pool.shutdownNow()
            assertTrue(pool.awaitTermination(5, TimeUnit.SECONDS))
        }
    }

    @Test fun oldJvmConstructorsAndKotlinDefaultsRemainAvailable() {
        val failed = PageResult.Failed::class.java.getConstructor(String::class.java)
            .newInstance("legacy reason")
        assertEquals("legacy reason", failed.reason)
        assertNull(failed.failure)
        val result = LlmTranslator.TranslateResult::class.java.getConstructor(
            List::class.java, Usage::class.java, String::class.java, String::class.java,
        ).newInstance(listOf("legacy source"), null, "legacy error", null)
        assertEquals("legacy error", result.error)
        assertNull(result.failure)
        assertNull(LlmTranslator.TranslateResult(emptyList()).failure)
        assertNull(PageResult.Failed("reason").failure)
    }

    @Test fun safeMetadataContainsOnlyTheTwoEnums() {
        val fields = ProcessingFailure::class.java.declaredFields.filterNot { Modifier.isStatic(it.modifiers) }
        assertEquals(setOf("stage", "kind"), fields.map { it.name }.toSet())
        assertTrue(fields.all { it.type.isEnum })
        assertEquals(
            "ProcessingFailure(stage=TRANSLATE, kind=DNS)",
            ProcessingFailure(ProcessingStage.TRANSLATE, FailureKind.DNS).toString(),
        )
    }

    @Test fun outputLimitIsAppendedWithoutChangingExistingFailureKindOrdinals() {
        val existingNames = listOf(
            "DNS", "CONNECTION", "TIMEOUT", "TLS", "AUTH", "RATE_LIMIT", "HTTP_SERVER", "HTTP_REQUEST",
            "INVALID_RESPONSE", "UNKNOWN",
        )
        assertEquals(existingNames + "OUTPUT_LIMIT", FailureKind.entries.map { it.name })
        existingNames.forEachIndexed { ordinal, name ->
            assertEquals(ordinal, FailureKind.valueOf(name).ordinal)
        }
        assertEquals(existingNames.size, FailureKind.OUTPUT_LIMIT.ordinal)
    }

    @Test fun pipelineStagesDoNotInferNetworkCausesFromExceptionMessages() {
        val stages = mapOf(
            "detect" to ProcessingStage.DETECT,
            "ocr" to ProcessingStage.OCR,
            "translate" to ProcessingStage.TRANSLATE,
            "inpaint" to ProcessingStage.INPAINT,
            "render" to ProcessingStage.RENDER,
            "resume" to ProcessingStage.UNKNOWN,
        )
        for ((stage, expected) in stages) {
            assertEquals(
                ProcessingFailure(expected, FailureKind.UNKNOWN),
                pipelineFailure(stage, UnknownHostException("HTTP 401 $SECRET")),
            )
        }
        val invalid = assertThrows(ClassifiedTranslationFailure::class.java) {
            parseClassifiedTranslations("<|1|>incomplete", 2, null)
        }
        assertEquals(FailureKind.INVALID_RESPONSE, pipelineFailure("translate", invalid).kind)
        assertEquals(ProcessingStage.OCR, pipelineFailure("ocr", invalid).stage)
        assertEquals(FailureKind.UNKNOWN, pipelineFailure("ocr", invalid).kind)
    }

    @Test fun requestClassificationDoesNotInterceptTheExistingGatewayRetry() {
        var attempts = 0
        val error = assertThrows(ClassifiedTranslationFailure::class.java) {
            runBlocking {
                withTranslationRequestFailure {
                    retryTransientTranslationRequest {
                        attempts++
                        throw HttpStatusFailure(503, false)
                    }
                }
            }
        }
        assertEquals(2, attempts)
        assertEquals(FailureKind.HTTP_SERVER, error.failure.kind)
        assertEquals("HTTP 503", safeHttpError(translationFailureCause(error)))
    }

    @Test(timeout = 1_000)
    fun sanitizeModelTranslationArtifactsHandlesLongWhitespaceRunsInLinearTime() {
        val longInterior = "a" + " ".repeat(200_000) + "b"
        assertEquals(longInterior, sanitizeModelTranslationArtifacts("一", longInterior))

        val longSpacesEndingParen = "a" + " ".repeat(200_000) + ")"
        assertEquals(longSpacesEndingParen, sanitizeModelTranslationArtifacts("一", longSpacesEndingParen))

        val longSpacesWithNote = "a" + " ".repeat(200_000) + "(※설명)"
        assertEquals("a", sanitizeModelTranslationArtifacts("一", longSpacesWithNote))

        val longSpacesBeforeClose = "a" + " ".repeat(200_000) + "</code>"
        assertEquals("a", sanitizeModelTranslationArtifacts("一", longSpacesBeforeClose))

        val longSpacesBeforeDanglingAngle = "a\n" + " ".repeat(200_000) + "<"
        assertEquals("a", sanitizeModelTranslationArtifacts("一", longSpacesBeforeDanglingAngle))

        val maxLenNote = "본문 (※" + "가".repeat(160) + ")"
        assertEquals("본문", sanitizeModelTranslationArtifacts("一", maxLenNote))

        val overLenNote = "본문 (※" + "가".repeat(161) + ")"
        assertEquals(overLenNote, sanitizeModelTranslationArtifacts("一", overLenNote))

        val emptyNote = "본문 (※)"
        assertEquals(emptyNote, sanitizeModelTranslationArtifacts("一", emptyNote))

        val nestedParenNote = "본문 (※설명 (중첩))"
        assertEquals(nestedParenNote, sanitizeModelTranslationArtifacts("一", nestedParenNote))

        val parsed = parseClassifiedTranslations(
            raw = "<|1|>$longInterior",
            count = 1,
            postProcess = null,
            sources = listOf("一"),
        )
        assertEquals(listOf(longInterior), parsed)
    }

    @Test fun leftoverKanaSoundMarksAreDroppedOnNonJapaneseRepliesOnly() {
        // Unconditional non-Japanese sanitization at parse time (Korean, English, Russian, Chinese).
        assertEquals("못 참겠어…", sanitizeModelTranslationArtifacts("我慢できない…っ", "못 참겠어…っ", "Korean"))
        assertEquals(
            "마이히메 씨는 준비 운동 종료…",
            sanitizeModelTranslationArtifacts("準備運動終了…っと", "마이히메 씨는 준비 운동 종료…っと", "Korean"),
        )
        assertEquals("싫어… 「すごい」라니", sanitizeModelTranslationArtifacts("嫌…っ", "싫어…っ 「すごい」라니", "Korean"))
        assertEquals("No… don't…", sanitizeModelTranslationArtifacts("だめ…っ", "No… don't…っ", "English"))
        assertEquals("Нет…", sanitizeModelTranslationArtifacts("だめ…っと", "Нет…っと", "Russian"))
        assertEquals("不行…", sanitizeModelTranslationArtifacts("だめ…っ", "不行…っ", "Traditional Chinese"))
        assertEquals("やめてっ", sanitizeModelTranslationArtifacts("やめてっ", "やめてっ", "Japanese"))
        assertEquals("我們去霞ヶ關…", dropLeftoverKanaMarks("我們去霞ヶ關…っ"))
        assertEquals("3ヶ月", dropLeftoverKanaMarks("3ヶ月"))

        // Display-time heuristic also keeps Japanese text, mixed quotes, and Latin-with-Japanese replies.
        assertEquals("마이히메 씨는 준비 운동 종료…", dropLeftoverKanaMarksForDisplay("마이히메 씨는 준비 운동 종료…っと"))
        assertEquals("싫어… 「すごい」라니", dropLeftoverKanaMarksForDisplay("싫어…っ 「すごい」라니"))
        assertEquals("No… don't…", dropLeftoverKanaMarksForDisplay("No… don't…っ"))
        assertEquals("No way…", dropLeftoverKanaMarksForDisplay("No way…っ"))
        assertEquals("LINEは3ヶ月", dropLeftoverKanaMarksForDisplay("LINEは3ヶ月"))
        assertEquals("OKっす！", dropLeftoverKanaMarksForDisplay("OKっす！"))
        assertEquals("ＯＫっす！", dropLeftoverKanaMarksForDisplay("ＯＫっす！"))
        assertEquals("人々…っ", dropLeftoverKanaMarksForDisplay("人々…っ"))
        assertEquals("〇〇っす", dropLeftoverKanaMarksForDisplay("〇〇っす"))
        assertEquals("ｱｲｳっす", dropLeftoverKanaMarksForDisplay("ｱｲｳっす"))
        assertEquals("やめてっ", dropLeftoverKanaMarksForDisplay("やめてっ"))
        assertTrue(isJapaneseTargetLanguage("Japanese (casual)"))
        assertTrue(isJapaneseTargetLanguage("日本語（口語）"))
        assertFalse(isJapaneseTargetLanguage("Korean"))

        // Target-language-aware display rendering preserves Japanese text with Latin/Greek/other marks
        // while still sanitizing non-Japanese or unspecified historical renders.
        assertEquals("αっす！", displayTextForRender("αっす！", "Japanese"))
        assertEquals("No…っ", displayTextForRender("No…っ", "日本語"))
        assertEquals("싫어…", displayTextForRender("싫어…っ", "Korean"))
        assertEquals("싫어…", displayTextForRender("싫어…っ", null))
        assertEquals("No… don't…", displayTextForRender("No… don't…っ", "English"))
    }

    private companion object {
        const val SECRET = "synthetic-only-private-value"
    }
}
