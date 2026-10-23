package li.joye.yakuyomi.engine

import java.nio.ByteBuffer
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TranslationContextTest {
    @Test fun routingAndSamplingChangesKeepTheEffectiveTranslationContract() {
        val cfg = koreanConfig()
        val expected = TranslationContext.fromTranslator(cfg)
        val changes = listOf(
            cfg.copy(apiBase = "https://other.invalid/v1/chat/completions"),
            cfg.copy(model = "different-model"),
            cfg.copy(provider = "custom_openai"),
            cfg.copy(temperature = 1.2),
            cfg.copy(thinking = true),
            cfg.copy(batchSize = 1, batchConcurrent = false),
            cfg.copy(targetLang = "UNUSED_LEGACY_FIELD"),
        )
        for (changed in changes) assertEquals(expected, TranslationContext.fromTranslator(changed))
    }

    @Test fun changingTheSourceOrTargetLanguageChangesTheTranslationContract() {
        val cfg = koreanConfig()
        val expected = TranslationContext.fromTranslator(cfg)
        assertNotEquals(expected, TranslationContext.fromTranslator(cfg.copy(fromLangName = "English")))
        assertNotEquals(expected, TranslationContext.fromTranslator(cfg.copy(toLangName = "Chinese")))
    }

    @Test fun languageWhitespaceIsCanonicalizedExactlyAsThePromptUsesIt() {
        val cfg = koreanConfig()
        assertEquals(
            TranslationContext.fromTranslator(cfg),
            TranslationContext.fromTranslator(cfg.copy(fromLangName = " Japanese ", toLangName = " Korean ")),
        )
    }

    @Test fun validFewShotSourceAndTargetChangesInvalidateTheContract() {
        val cfg = koreanConfig().copy(sampleSource = "<|1|>ありがとう", sampleTarget = "<|1|>고마워")
        val expected = TranslationContext.fromTranslator(cfg)
        assertNotEquals(expected, TranslationContext.fromTranslator(cfg.copy(sampleSource = "<|1|>本当？")))
        assertNotEquals(expected, TranslationContext.fromTranslator(cfg.copy(sampleTarget = "<|1|>감사합니다")))
        assertNotEquals(expected, TranslationContext.fromTranslator(koreanConfig()))
    }

    @Test fun malformedAndOmittedFewShotsHaveTheSameEffectiveContract() {
        val cfg = koreanConfig()
        val expected = TranslationContext.fromTranslator(cfg)
        val ineffectiveExamples = listOf(
            cfg.copy(sampleSource = " ", sampleTarget = "ignored"),
            cfg.copy(sampleSource = "ignored", sampleTarget = "\n"),
            cfg.copy(sampleSource = "no marker", sampleTarget = "<|1|>번역"),
            cfg.copy(sampleSource = "<|1|>one\n<|2|>two", sampleTarget = "<|1|>missing second"),
            cfg.copy(sampleSource = "<|1|>one", sampleTarget = "<|1|>first\n<|1|>duplicate"),
        )
        for (changed in ineffectiveExamples) {
            assertEquals(TranslationPrompt.messages(emptyList(), cfg), TranslationPrompt.messages(emptyList(), changed))
            assertEquals(expected, TranslationContext.fromTranslator(changed))
        }
    }

    @Test fun reorderedFewShotMarkersUseTheirNormalizedPromptOrder() {
        val cfg = koreanConfig().copy(
            sampleSource = "<|1|>one\n<|2|>two",
            sampleTarget = "<|1|>하나\n<|2|>둘",
        )
        val reordered = cfg.copy(
            sampleSource = "<|2|>two\n<|1|>one",
            sampleTarget = "<|2|>둘\n<|1|>하나",
        )
        assertEquals(TranslationPrompt.messages(emptyList(), cfg), TranslationPrompt.messages(emptyList(), reordered))
        assertEquals(TranslationContext.fromTranslator(cfg), TranslationContext.fromTranslator(reordered))
    }

    @Test fun suppressedBuiltInChineseExamplesDoNotCauseAnUnnecessaryRestart() {
        val cfg = TranslatorConfig(toLangName = "Korean")
        val withoutExample = cfg.copy(sampleSource = "", sampleTarget = "")
        assertEquals(TranslationPrompt.messages(emptyList(), cfg), TranslationPrompt.messages(emptyList(), withoutExample))
        assertEquals(TranslationContext.fromTranslator(cfg), TranslationContext.fromTranslator(withoutExample))
    }

    @Test fun fingerprintsAreDeterministicLowercaseSha256Values() {
        val cfg = koreanConfig().copy(sampleSource = "<|1|>え？😀", sampleTarget = "<|1|>어?😀")
        val context = TranslationContext.fromTranslator(cfg)
        assertTrue(context.semanticFingerprint.matches(Regex("[0-9a-f]{64}")))
        repeat(5) { assertEquals(context, TranslationContext.fromTranslator(cfg.copy())) }
        assertTrue(context.toString().contains(context.semanticFingerprint))
        assertFalse(context.toString().contains("え？"))
        assertFalse(context.toString().contains("어?"))
    }

    @Test fun persistedFingerprintsRejectMalformedOrNoncanonicalValues() {
        val invalidFingerprints = listOf(
            "",
            "a".repeat(63),
            "a".repeat(65),
            "A".repeat(64),
            "g".repeat(64),
            " ${"a".repeat(64)}",
        )
        for (invalid in invalidFingerprints) {
            val failure = runCatching { TranslationContext(invalid) }.exceptionOrNull()
            assertTrue("Expected an invalid fingerprint to be rejected", failure is IllegalArgumentException)
        }
    }

    @Test fun llmContextUsesItsActualPromptAndExcludesApiCredentials() {
        val cfg = koreanConfig()
        val first = LlmTranslator(apiKey = "synthetic-key-a", cfg = cfg).translationContext
        val second = LlmTranslator(apiKey = "synthetic-key-b", cfg = cfg).translationContext
        assertEquals(TranslationContext.fromTranslator(cfg), first)
        assertEquals(first, second)
        assertFalse(first.toString().contains("synthetic-key"))
    }

    @Test fun unidentifiedTranslatorAndCustomPostprocessingCannotClaimSafeReuse() {
        val unknown = object : Translator {
            override suspend fun translate(queries: List<String>): List<String> = queries
        }
        assertNull(unknown.translationContext)
        assertNull(LlmTranslator(apiKey = "synthetic-key", cfg = koreanConfig(), postProcess = { it }).translationContext)
    }

    @Test fun promptFieldBoundariesDoNotCollapseAdversarialValues() {
        val pairs = listOf(
            ("ab" to "c") to ("a" to "bc"),
            ("a\u0000b" to "c") to ("a" to "b\u0000c"),
            ("a\nuser\nb" to "c") to ("a" to "b\nuser\nc"),
        )
        for ((left, right) in pairs) {
            assertNotEquals(
                TranslationContext.fromTranslator(koreanConfig().copy(fromLangName = left.first, toLangName = left.second)),
                TranslationContext.fromTranslator(koreanConfig().copy(fromLangName = right.first, toLangName = right.second)),
            )
        }
    }

    @Test fun inactiveBubbleThresholdsHaveOneCanonicalPolicy() {
        val disabled = TranslationContext.forOcrPolicy(0)
        for (threshold in listOf(Int.MIN_VALUE, -1, 51, Int.MAX_VALUE)) {
            assertEquals(disabled, TranslationContext.forOcrPolicy(threshold))
        }
    }

    @Test fun everyActiveBubbleThresholdRetainsItsIntentionalFilterPolicy() {
        val contexts = (0..50).map { TranslationContext.forOcrPolicy(it) }
        assertEquals(51, contexts.toSet().size)
        assertTrue(contexts.all { it.semanticFingerprint.matches(Regex("[0-9a-f]{64}")) })
    }

    @Test fun unknownTranslatorOrOcrPolicyPreventsSafeContextReuse() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val ocr = TranslationContext.forOcrPolicy(0)
        assertNull(TranslationContext.forPipeline(null, ocr, null))
        assertNull(TranslationContext.forPipeline(translator, null, null))
        assertNull(TranslationContext.forPipeline(null, null, null))
        assertNotNull(TranslationContext.forPipeline(translator, ocr, null))
    }

    @Test fun pipelineContextUsesTheActualTranslatorRatherThanAnUnrelatedConfig() {
        val actualTranslator = LlmTranslator(apiKey = "synthetic-key", cfg = koreanConfig()).translationContext
        val pipelineConfig = EngineConfig(translator = koreanConfig().copy(toLangName = "Chinese"))
        val actualOcrPolicy = TranslationContext.forOcrPolicy(
            pipelineConfig.ocr.ignoreBubble, pipelineConfig.ocr.horizontalContextPolicy,
        )
        val combined = TranslationContext.forPipeline(actualTranslator, actualOcrPolicy, pipelineConfig.translator.filterText)
        assertEquals(TranslationContext.forPipeline(actualTranslator, actualOcrPolicy, null), combined)
        assertNotEquals(
            TranslationContext.forPipeline(TranslationContext.fromTranslator(pipelineConfig.translator), actualOcrPolicy, null),
            combined,
        )
    }

    @Test fun pipelineContextIncludesTheActualIntentionalOcrFilter() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val noFilter = TranslationContext.forPipeline(translator, TranslationContext.forOcrPolicy(0), null)
        assertNotEquals(noFilter, TranslationContext.forPipeline(translator, TranslationContext.forOcrPolicy(1), null))
        assertNotEquals(noFilter, TranslationContext.forPipeline(translator, TranslationContext.forOcrPolicy(50), null))
    }

    @Test fun pipelineContextIncludesTheOutputTextFilter() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val ocr = TranslationContext.forOcrPolicy(0)
        val noFilter = TranslationContext.forPipeline(translator, ocr, null)
        assertNotEquals(noFilter, TranslationContext.forPipeline(translator, ocr, "123"))
        assertNotEquals(
            TranslationContext.forPipeline(translator, ocr, "123"),
            TranslationContext.forPipeline(translator, ocr, "456"),
        )
    }

    @Test fun recoveryInferenceAndRenderingSettingsDoNotInvalidateExistingTargets() {
        val cfg = EngineConfig(translator = koreanConfig())
        val changed = cfg.copy(
            ocr = cfg.ocr.copy(stripPad = 12, minProb = 0.1f, useBicubic = false, concurrency = 1),
            inpainter = cfg.inpainter.copy(method = "boxfill", maskDilate = 12f),
            render = cfg.render.copy(fontSizeMax = 42, fontBorder = false),
        )
        assertEquals(contextFor(cfg), contextFor(changed))
    }

    @Test fun freshBalloonOwnershipInvalidatesPreRefinementSavedTargets() {
        val cfg = koreanConfig()
        val engine = EngineConfig(translator = cfg)
        val translator = TranslationContext.fromTranslator(cfg)
        val ocr = TranslationContext.forOcrPolicy(engine.ocr.ignoreBubble, engine.ocr.horizontalContextPolicy)
        val legacyFields = listOf(
            "pipeline-target-selection-v1", translator.semanticFingerprint, ocr.semanticFingerprint,
            "text-filter-v1", "absent", "",
        )
        val digest = MessageDigest.getInstance("SHA-256")
        legacyFields.forEach { field ->
            val bytes = field.toByteArray(Charsets.UTF_8)
            digest.update(ByteBuffer.allocate(Int.SIZE_BYTES).putInt(bytes.size).array())
            digest.update(bytes)
        }
        val legacy = TranslationContext(digest.digest().joinToString("") { "%02x".format(it) })
        assertNotEquals(legacy, TranslationContext.forPipeline(translator, ocr, null))
        assertEquals(contextFor(engine), TranslationContext.forPipeline(translator, ocr, null))
    }

    @Test fun everyLegacyOcrFingerprintRemainsByteCompatibleWithThePreCandidatePolicy() {
        val contexts = (0..50).map { value ->
            val implicit = TranslationContext.forOcrPolicy(value)
            assertEquals(implicit, TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.LEGACY_16))
            implicit.semanticFingerprint
        }
        assertEquals("2947e8d3b0cf9719cd9743767fc80945e9354378ccb13d21956ed71fd47fa8a9", contexts[0])
        val vector = MessageDigest.getInstance("SHA-256").digest(contexts.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        // Frozen digest of all51 old fingerprints, independently computed before adding the policy.
        assertEquals("0c0dd1b20c9f7f22ad13623c31902d7d09192adcc9598a8166e3167a927d9176", vector)
    }

    @Test fun everyGuarded32OcrFingerprintRemainsByteCompatibleWithTheProductionPolicy() {
        val contexts = (0..50).map { value ->
            TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.GUARDED_32).semanticFingerprint
        }
        assertEquals("db1c82f4adad3c48d2755998063c4c7ffc4db906dc1887aa694e40bfa2d0f437", contexts[0])
        val vector = MessageDigest.getInstance("SHA-256").digest(contexts.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("98d19b1d05ffaf7fff5a8d9e3c261bcc21ace972b40147f89eb3739616da3f83", vector)
    }

    @Test fun diagnostic48HasASeparateFixedContractWithoutChangingTheProductionDefault() {
        val policy = HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC
        val contexts = (0..50).map { value -> TranslationContext.forOcrPolicy(value, policy) }
        assertEquals(51, contexts.toSet().size)
        assertEquals(
            "fd445a26505d054ae4d20fd22b6346823bfac8ff2f89ea61c92ccbe61313c49c",
            contexts[0].semanticFingerprint,
        )
        val vector = MessageDigest.getInstance("SHA-256")
            .digest(contexts.joinToString("\n") { it.semanticFingerprint }.toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("f485253b52795332281512d7065b2b5f21f7f60783b0c534855499a2f6099d60", vector)
        for (value in 0..50) {
            assertNotEquals(
                TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.LEGACY_16), contexts[value],
            )
            assertNotEquals(
                TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.GUARDED_32), contexts[value],
            )
        }
        for (value in listOf(Int.MIN_VALUE, -1, 51, Int.MAX_VALUE)) {
            assertEquals(contexts[0], TranslationContext.forOcrPolicy(value, policy))
        }
        val base = EngineConfig(translator = koreanConfig())
        assertEquals(HorizontalOcrContextPolicy.GUARDED_32, base.ocr.horizontalContextPolicy)
        val diagnostic = base.copy(ocr = base.ocr.copy(horizontalContextPolicy = policy))
        assertEquals(
            base,
            diagnostic.copy(ocr = diagnostic.ocr.copy(horizontalContextPolicy = base.ocr.horizontalContextPolicy)),
        )
        assertNotEquals(contextFor(base), contextFor(diagnostic))
    }

    @Test fun changingOnlyTheHorizontalContextPolicyChangesTheActualRecognitionContract() {
        val base = EngineConfig(
            translator = koreanConfig(),
            ocr = OcrConfig(horizontalContextPolicy = HorizontalOcrContextPolicy.LEGACY_16),
        )
        val candidate = base.copy(ocr = base.ocr.copy(horizontalContextPolicy = HorizontalOcrContextPolicy.GUARDED_32))
        assertNotEquals(contextFor(base), contextFor(candidate))
        assertEquals(base.ocr, candidate.ocr.copy(horizontalContextPolicy = HorizontalOcrContextPolicy.LEGACY_16))
        assertEquals(
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.GUARDED_32),
            TranslationContext.forOcrPolicy(-1, HorizontalOcrContextPolicy.GUARDED_32),
        )
        assertNotEquals(
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.GUARDED_32),
            TranslationContext.forOcrPolicy(1, HorizontalOcrContextPolicy.GUARDED_32),
        )
    }

    @Test fun productionDefaultContextUsesItsActualPolicyWhileTheLegacyHelperStaysCompatible() {
        val engine = EngineConfig(translator = koreanConfig())
        assertEquals(HorizontalOcrContextPolicy.GUARDED_32, engine.ocr.horizontalContextPolicy)
        val actual = TranslationContext.forOcrPolicy(engine.ocr.ignoreBubble, engine.ocr.horizontalContextPolicy)
        val legacy = TranslationContext.forOcrPolicy(engine.ocr.ignoreBubble)
        assertEquals(
            TranslationContext.forOcrPolicy(engine.ocr.ignoreBubble, HorizontalOcrContextPolicy.LEGACY_16),
            legacy,
        )
        assertNotEquals(legacy, actual)
        assertEquals(
            TranslationContext.forPipeline(TranslationContext.fromTranslator(engine.translator), actual, null),
            contextFor(engine),
        )
        assertNotEquals(
            TranslationContext.forPipeline(TranslationContext.fromTranslator(engine.translator), legacy, null),
            contextFor(engine),
        )
    }

    @Test fun uniformCropKeepsAllExistingContextsWhileDiagnosticCropGetsASeparateIdentity() {
        val diagnosticContexts = mutableListOf<TranslationContext>()
        for (policy in HorizontalOcrContextPolicy.entries) {
            for (ignoreBubble in 0..50) {
                val implicitUniform = TranslationContext.forOcrPolicy(ignoreBubble, policy)
                val explicitUniform = TranslationContext.forOcrPolicy(
                    ignoreBubble, policy, HorizontalOcrCropPolicy.UNIFORM,
                )
                val diagnostic = TranslationContext.forOcrPolicy(
                    ignoreBubble, policy, HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
                )
                assertEquals(implicitUniform, explicitUniform)
                assertNotEquals(explicitUniform, diagnostic)
                diagnosticContexts += diagnostic
            }
        }
        assertEquals(153, diagnosticContexts.toSet().size)
        val guarded32Diagnostic = (0..50).map {
            TranslationContext.forOcrPolicy(
                it, HorizontalOcrContextPolicy.GUARDED_32, HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
            ).semanticFingerprint
        }
        assertEquals("4440b17da4808aa8ef94ba2a2185779c81fa19f1dc55d8ba7e956cc5c60a6186", guarded32Diagnostic[0])
        val vector = MessageDigest.getInstance("SHA-256")
            .digest(guarded32Diagnostic.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("152c2818f90a12d8c78c5a45037c493385ff842acc71b6d53855c365fc818275", vector)
        for (inactive in listOf(Int.MIN_VALUE, -1, 51, Int.MAX_VALUE)) {
            assertEquals(
                guarded32Diagnostic[0],
                TranslationContext.forOcrPolicy(
                    inactive, HorizontalOcrContextPolicy.GUARDED_32, HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
                ).semanticFingerprint,
            )
        }
        val baseline = EngineConfig(translator = koreanConfig())
        val diagnostic = baseline.copy(
            ocr = baseline.ocr.copy(horizontalCropPolicy = HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC),
        )
        assertEquals(HorizontalOcrCropPolicy.UNIFORM, baseline.ocr.horizontalCropPolicy)
        assertNotEquals(contextFor(baseline), contextFor(diagnostic))
        assertEquals(
            baseline,
            diagnostic.copy(ocr = diagnostic.ocr.copy(horizontalCropPolicy = HorizontalOcrCropPolicy.UNIFORM)),
        )
    }

    private fun contextFor(cfg: EngineConfig): TranslationContext? = TranslationContext.forPipeline(
        TranslationContext.fromTranslator(cfg.translator),
        TranslationContext.forOcrPolicy(
            cfg.ocr.ignoreBubble, cfg.ocr.horizontalContextPolicy, cfg.ocr.horizontalCropPolicy,
        ),
        cfg.translator.filterText,
    )

    private fun koreanConfig() = TranslatorConfig(
        toLangName = "Korean",
        fromLangName = "Japanese",
        sampleSource = "",
        sampleTarget = "",
    )
}
