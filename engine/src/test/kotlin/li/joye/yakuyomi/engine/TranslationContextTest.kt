package li.joye.yakuyomi.engine

import li.joye.yakuyomi.engine.promptoptions.fromTranslator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.security.MessageDigest

class TranslationContextTest {
    @Test fun defaultAndKoreanHistoricalFingerprintsRemainStable() {
        val korean = TranslatorConfig(toLangName = "Korean", sampleSource = "", sampleTarget = "")
        val appKorean = korean.copy(
            sampleSource = "<|1|>今日は寒いです。外出する予定なので、出かける前に上着を忘れずに持っていきます。\n" +
                "<|2|>今日は寒いです。外出する予定なので、出かける前に上着を忘れずに持っていってください。",
            sampleTarget = "<|1|>오늘은 춥습니다. 외출할 예정이니, 나가기 전에 외투를 잊지 말고 챙겨 가겠습니다.\n" +
                "<|2|>오늘은 춥습니다. 외출할 예정이니, 나가기 전에 외투를 잊지 말고 챙겨 가세요.",
        )
        val historical = listOf(
            TranslatorConfig() to "79b5a1009ec44aaeaa7d0d713c44ba033446eb50d13aaaace26712cfd825288a",
            korean to "7a5cb157449a264503f7209495832d26416058e2bb71cfd1be414db3ff5f51d9",
            appKorean to "5b3726dfe7b7e1476c72bdb43d3f32de8fd45594e67c1333b0ab82a90a4389f4",
        )
        for ((config, expected) in historical) {
            assertEquals(expected, TranslationContext.fromTranslator(config).semanticFingerprint)
            assertEquals(
                expected,
                TranslationContext.fromTranslator(config, TranslationPromptOptions.EMPTY).semanticFingerprint,
            )
        }
    }

    @Test fun effectiveOptionsHashExactWireMessages() {
        val config = TranslatorConfig(toLangName = "English", sampleSource = "", sampleTarget = "")
        assertEquals(
            "f70df424da5efadfe7af71cb7755bd575df31d154aff03a209459383e93fc578",
            TranslationContext.fromTranslator(config, TranslationPromptOptions.EMPTY).semanticFingerprint,
        )
        val variants = listOf(
            GlossaryEntry("A", "target"),
            GlossaryEntry("a", "target"),
            GlossaryEntry("A", "different"),
            GlossaryEntry("A", "target", "note"),
        ).map { TranslationPromptOptions(listOf(it)) } + TranslationPromptOptions(styleNote = "style")
        val hashes = variants.map { options ->
            val messages = TranslationPrompt.messages(emptyList(), config, options)
            val actual = TranslationContext.fromTranslator(config, options)
            assertEquals(
                historicalContext(
                    listOf("page-translation-exact-ids-v1") + messages.flatMap {
                        listOf(it.role, it.content)
                    },
                ),
                actual,
            )
            actual
        }
        assertEquals(variants.size, hashes.distinct().size)
    }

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

    @Test fun preTextContentPolicyPromptCannotReuseSavedTargets() {
        val cfg = koreanConfig().copy(provider = "synthetic", model = "synthetic-model", apiBase = "")
        // Captured from the preceding actual Japanese-to-Korean prompt with empty examples.
        val previous = TranslationContext("f0081c1482e0c62011ac402e797a29e1b09145f7e0f14f912fae88a7b21ffe48")
        val current = TranslationContext.fromTranslator(cfg)
        assertNotEquals(previous, current)
        val ocr = TranslationContext.forOcrPolicy(0)
        assertNotEquals(
            TranslationContext.forPipeline(previous, ocr, null),
            TranslationContext.forPipeline(current, ocr, null),
        )
    }

    @Test fun preSpeechActPolicyPromptCannotReuseSavedTargets() {
        val cfg = koreanConfig().copy(provider = "synthetic", model = "synthetic-model", apiBase = "")
        // Captured from b99c437's actual Japanese-to-Korean prompt with empty examples.
        val previous = TranslationContext("868c4879e7be44e4c95ad6f955a1ffd4f2db421709e55766188b4be6e6f2fcdd")
        val current = TranslationContext.fromTranslator(cfg)
        assertNotEquals(previous, current)
        val ocr = TranslationContext.forOcrPolicy(0)
        assertNotEquals(
            TranslationContext.forPipeline(previous, ocr, null),
            TranslationContext.forPipeline(current, ocr, null),
        )
    }

    @Test fun preKoreanDialogueExamplePromptCannotReuseSavedTargets() {
        // Captured from the previous Japanese-to-Korean prompt with empty examples.
        val previous = TranslationContext("65fb8d95018e80d8cb5c642dd394ca5997974eebfcf92c8778451408ba465040")
        val current = TranslationContext.fromTranslator(koreanConfig())
        assertNotEquals(previous, current)
        val ocr = TranslationContext.forOcrPolicy(0)
        assertNotEquals(
            TranslationContext.forPipeline(previous, ocr, null),
            TranslationContext.forPipeline(current, ocr, null),
        )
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
        assertEquals(
            TranslationPrompt.messages(emptyList(), cfg),
            TranslationPrompt.messages(emptyList(), withoutExample),
        )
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
        assertNull(
            LlmTranslator(apiKey = "synthetic-key", cfg = koreanConfig(), postProcess = {
                it
            }).translationContext,
        )
    }

    @Test fun promptFieldBoundariesDoNotCollapseAdversarialValues() {
        val pairs = listOf(
            ("ab" to "c") to ("a" to "bc"),
            ("a\u0000b" to "c") to ("a" to "b\u0000c"),
            ("a\nuser\nb" to "c") to ("a" to "b\nuser\nc"),
        )
        for ((left, right) in pairs) {
            assertNotEquals(
                TranslationContext.fromTranslator(
                    koreanConfig().copy(fromLangName = left.first, toLangName = left.second),
                ),
                TranslationContext.fromTranslator(
                    koreanConfig().copy(fromLangName = right.first, toLangName = right.second),
                ),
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
            pipelineConfig.ocr.ignoreBubble,
            pipelineConfig.ocr.horizontalContextPolicy,
        )
        val combined = TranslationContext.forPipeline(
            actualTranslator,
            actualOcrPolicy,
            pipelineConfig.translator.filterText,
        )
        assertEquals(TranslationContext.forPipeline(actualTranslator, actualOcrPolicy, null), combined)
        assertNotEquals(
            TranslationContext.forPipeline(
                TranslationContext.fromTranslator(pipelineConfig.translator),
                actualOcrPolicy,
                null,
            ),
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
        assertEquals(noFilter, TranslationContext.forPipeline(translator, ocr, ""))
        assertNotEquals(noFilter, TranslationContext.forPipeline(translator, ocr, "123"))
        assertNotEquals(
            TranslationContext.forPipeline(translator, ocr, "123"),
            TranslationContext.forPipeline(translator, ocr, "456"),
        )
    }

    @Test fun pipelineContextReflectsFuriganaBboxPadChanges() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val ocr = TranslationContext.forOcrPolicy(0)
        val defaultPad = TranslationContext.forPipeline(translator, ocr, null)
        assertEquals(defaultPad, TranslationContext.forPipeline(translator, ocr, null, furiganaBboxPad = 16))
        assertNotEquals(defaultPad, TranslationContext.forPipeline(translator, ocr, null, furiganaBboxPad = 8))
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
            "pipeline-target-selection-v1",
            translator.semanticFingerprint,
            ocr.semanticFingerprint,
            "text-filter-v1",
            "absent",
            "",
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

    @Test fun whiteEnclosureGroupingInvalidatesSavedRawAlphaGroupingTargets() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val ocrContexts = listOf(
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.LEGACY_16),
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.GUARDED_32),
            // A custom OCR contract can stay stable when only Pipeline's enclosure input changes.
            TranslationContext("1".repeat(64)),
        )
        for (ocr in ocrContexts) {
            for (filter in listOf(null, "", "123")) {
                // Freeze the earlier contract which normalized detection/OCR but read raw alpha
                // for balloon enclosure. Its already successful fragments cannot be reused.
                val rawAlphaGrouping = historicalContext(
                    listOf(
                        "pipeline-target-selection-v1",
                        AnalysisRgb.POLICY_ID,
                        "vertical-balloon-grouping-original-enclosure-v1",
                        translator.semanticFingerprint,
                        ocr.semanticFingerprint,
                        "text-filter-v1",
                        if (filter == null) "absent" else "present",
                        filter.orEmpty(),
                    ),
                )
                assertNotEquals(rawAlphaGrouping, TranslationContext.forPipeline(translator, ocr, filter))
            }
        }
    }

    @Test fun everyLegacyHorizontalContextIncludesTheWhiteAnalysisPolicy() {
        val contexts = (0..50).map { value ->
            val implicit = TranslationContext.forOcrPolicy(value)
            assertEquals(implicit, TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.LEGACY_16))
            implicit.semanticFingerprint
        }
        assertEquals("6969e65cf89e7750dd63ab18e5a6bda8f06f1611ca5f35c21de0a05a697f1780", contexts[0])
        val vector = MessageDigest.getInstance("SHA-256").digest(contexts.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        // Fixed vector of all51 thresholds after adding the source interpretation policy.
        assertEquals("85047ef06c33d82007e1cef01241c850dad1e2c4cbc725d1cc629a83ba99be47", vector)
        assertNotEquals("2947e8d3b0cf9719cd9743767fc80945e9354378ccb13d21956ed71fd47fa8a9", contexts[0])
        assertNotEquals("0c0dd1b20c9f7f22ad13623c31902d7d09192adcc9598a8166e3167a927d9176", vector)
    }

    @Test fun everyGuarded32ContextIncludesTheWhiteAnalysisPolicy() {
        val contexts = (0..50).map { value ->
            TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.GUARDED_32).semanticFingerprint
        }
        assertEquals("7984e384be0939290dfc109af6b4f242fcdd42585fa53e308fd77ed0cdbc0d51", contexts[0])
        val vector = MessageDigest.getInstance("SHA-256").digest(contexts.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("d3550f88bb8c06b922eb62dd21af62e866b49ccc6a57c0b9d96651b4041a52d8", vector)
        assertNotEquals("db1c82f4adad3c48d2755998063c4c7ffc4db906dc1887aa694e40bfa2d0f437", contexts[0])
        assertNotEquals("98d19b1d05ffaf7fff5a8d9e3c261bcc21ace972b40147f89eb3739616da3f83", vector)
    }

    @Test fun diagnostic48HasASeparateFixedContractWithoutChangingTheProductionDefault() {
        val policy = HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC
        val contexts = (0..50).map { value -> TranslationContext.forOcrPolicy(value, policy) }
        assertEquals(51, contexts.toSet().size)
        assertEquals(
            "b95b71fe48c9e00f505a6e83ba28734e96fd53223b7d3bf1d2ab0f369593c21b",
            contexts[0].semanticFingerprint,
        )
        val vector = MessageDigest.getInstance("SHA-256")
            .digest(contexts.joinToString("\n") { it.semanticFingerprint }.toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("29005dfe3b9bddebb2cec6fe3be51c5643a87d3d884457b1f54eb201b9a69bd6", vector)
        for (value in 0..50) {
            assertNotEquals(
                TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.LEGACY_16),
                contexts[value],
            )
            assertNotEquals(
                TranslationContext.forOcrPolicy(value, HorizontalOcrContextPolicy.GUARDED_32),
                contexts[value],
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

    @Test fun productionDefaultAndLegacyHorizontalHelpersUseTheSameSourcePolicy() {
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

    @Test fun uniformCropAndDiagnosticCropKeepSeparateWhiteAnalysisIdentities() {
        val diagnosticContexts = mutableListOf<TranslationContext>()
        for (policy in HorizontalOcrContextPolicy.entries) {
            for (ignoreBubble in 0..50) {
                val implicitUniform = TranslationContext.forOcrPolicy(ignoreBubble, policy)
                val explicitUniform = TranslationContext.forOcrPolicy(
                    ignoreBubble,
                    policy,
                    HorizontalOcrCropPolicy.UNIFORM,
                )
                val diagnostic = TranslationContext.forOcrPolicy(
                    ignoreBubble,
                    policy,
                    HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
                )
                assertEquals(implicitUniform, explicitUniform)
                assertNotEquals(explicitUniform, diagnostic)
                diagnosticContexts += diagnostic
            }
        }
        assertEquals(153, diagnosticContexts.toSet().size)
        val guarded32Diagnostic = (0..50).map {
            TranslationContext.forOcrPolicy(
                it,
                HorizontalOcrContextPolicy.GUARDED_32,
                HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
            ).semanticFingerprint
        }
        assertEquals("49ff8560f94d14bd4b732b74484e60369b114e6eb49099e5fe4602e130f1e3a8", guarded32Diagnostic[0])
        val vector = MessageDigest.getInstance("SHA-256")
            .digest(guarded32Diagnostic.joinToString("\n").toByteArray())
            .joinToString("") { "%02x".format(it) }
        assertEquals("162b25fcc32924bdce6b17ac25c0ef2932de5264b18a25e787af9865c7229d28", vector)
        for (inactive in listOf(Int.MIN_VALUE, -1, 51, Int.MAX_VALUE)) {
            assertEquals(
                guarded32Diagnostic[0],
                TranslationContext.forOcrPolicy(
                    inactive,
                    HorizontalOcrContextPolicy.GUARDED_32,
                    HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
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

    @Test fun preWhiteAnalysisSavedContextsCannotReuseTargets() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        for (policy in HorizontalOcrContextPolicy.entries) {
            for (crop in HorizontalOcrCropPolicy.entries) {
                for (ignoreBubble in 0..50) {
                    // Historical fields deliberately omit the new source-alpha policy. Keeping
                    // this independent fixture rejects reuse of pre-policy targets for every mode.
                    val oldFields = listOf("ocr-intentional-filter-v1", ignoreBubble.toString()) +
                        when (policy) {
                            HorizontalOcrContextPolicy.LEGACY_16 -> emptyList()
                            HorizontalOcrContextPolicy.GUARDED_32 ->
                                listOf("horizontal-white-context32-stemmed-ring-fallback16-v1")
                            HorizontalOcrContextPolicy.GUARDED_48_DIAGNOSTIC ->
                                listOf("horizontal-white-context48-stemmed-ring-fallback16-diagnostic-v1")
                        } + when (crop) {
                            HorizontalOcrCropPolicy.UNIFORM -> emptyList()
                            HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC ->
                                listOf("horizontal-crop-config4-attempt4-x4-y2-diagnostic-v1")
                        }
                    val oldOcr = historicalContext(oldFields)
                    val newOcr = TranslationContext.forOcrPolicy(ignoreBubble, policy, crop)
                    assertNotEquals(oldOcr, newOcr)
                    fun oldPipeline(ocr: TranslationContext) = historicalContext(
                        listOf(
                            "pipeline-target-selection-v1",
                            "vertical-balloon-grouping-original-enclosure-v1",
                            translator.semanticFingerprint,
                            ocr.semanticFingerprint,
                            "text-filter-v1",
                            "absent",
                            "",
                        ),
                    )
                    val current = TranslationContext.forPipeline(translator, newOcr, null)
                    assertNotEquals(oldPipeline(oldOcr), current)
                    // The pipeline's source interpretation also changes for a stable custom OCR
                    // context; relying only on the built-in Ocr fingerprint would miss that case.
                    assertNotEquals(oldPipeline(newOcr), current)
                }
            }
        }
    }

    @Test fun preFuriganaAndPolarityRefinementPipelineContextCannotReuseSavedTargets() {
        val translator = TranslationContext.fromTranslator(koreanConfig())
        val ocrContexts = listOf(
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.LEGACY_16),
            TranslationContext.forOcrPolicy(0, HorizontalOcrContextPolicy.GUARDED_32),
            TranslationContext("2".repeat(64)),
        )
        for (ocr in ocrContexts) {
            for (filter in listOf(null, "", "123")) {
                val preRefinement = historicalContext(
                    listOf(
                        "pipeline-target-selection-v1",
                        AnalysisRgb.POLICY_ID,
                        "vertical-balloon-grouping-white-analysis-enclosure-v2",
                        "horizontal-caption-local-reading-order-v1",
                        "vertical-column-local-reading-order-v1",
                        translator.semanticFingerprint,
                        ocr.semanticFingerprint,
                        "text-filter-v1",
                        if (filter == null) "absent" else "present",
                        filter.orEmpty(),
                    ),
                )
                assertNotEquals(preRefinement, TranslationContext.forPipeline(translator, ocr, filter))
            }
        }
    }

    private fun historicalContext(fields: List<String>): TranslationContext {
        val digest = MessageDigest.getInstance("SHA-256")
        fields.forEach { field ->
            val bytes = field.toByteArray(Charsets.UTF_8)
            digest.update(ByteBuffer.allocate(Int.SIZE_BYTES).putInt(bytes.size).array())
            digest.update(bytes)
        }
        return TranslationContext(digest.digest().joinToString("") { "%02x".format(it) })
    }

    private fun contextFor(cfg: EngineConfig): TranslationContext? = TranslationContext.forPipeline(
        TranslationContext.fromTranslator(cfg.translator),
        TranslationContext.forOcrPolicy(
            cfg.ocr.ignoreBubble,
            cfg.ocr.horizontalContextPolicy,
            cfg.ocr.horizontalCropPolicy,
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
