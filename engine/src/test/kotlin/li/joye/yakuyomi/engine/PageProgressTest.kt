package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class PageProgressTest {
    @Test fun captureRejectsTranslatedStateWithOnlyFormatOrControlText() {
        for (value in listOf("\u200B", "\uFEFF", "\u200D", "\u202E\u2069", "\u0000\u0007", " \n\u00A0\u200B\t")) {
            val translated = region("既知").apply { translatedText = value }
            rejected { PageProgress.capture(1000, 1400, listOf(translated), listOf(RegionState.TRANSLATED)) }
        }
    }

    @Test fun restoredTranslatedStateWithOnlyFormattingIsRejectedBeforeReconstruction() {
        val valid = PageProgress.capture(
            1000, 1400, listOf(region("既知").apply { translatedText = "이전 성공" }, region("")),
            listOf(RegionState.TRANSLATED, RegionState.OCR_PENDING),
        )
        for (value in listOf("\u200B", "\uFEFF\u200D", " \u202E\u2069\u0001")) {
            val corrupt = valid.copy(regions = valid.regions.mapIndexed { index, saved ->
                if (index == 0) saved.copy(translatedText = value) else saved
            })
            rejected { corrupt.validateFor(1000, 1400) }
            rejected { corrupt.toTextRegions() }
            assertEquals("이전 성공", valid.regions[0].translatedText)
        }
    }

    @Test fun translatedProgressPreservesVisibleTextWithJoinersExactly() {
        for (value in listOf("한\u200B글\uFEFF", "می\u200Cروم", "\u2067مرحبا\u2069", "👩\u200D💻")) {
            val translated = region("既知").apply { translatedText = value }
            val saved = PageProgress.capture(1000, 1400, listOf(translated), listOf(RegionState.TRANSLATED))
            saved.validateFor(1000, 1400)
            assertEquals(value, saved.toTextRegions().single().translatedText)
            assertEquals(value, saved.regions.single().translatedText)
        }
    }

    @Test fun explicitNoTextDetectionIsFinalButUnspecifiedEmptyStateIsInvalid() {
        val noText = PageProgress(1000, 1400, emptyList(), noTextDetected = true)
        noText.validateFor(1000, 1400)
        assertFalse(noText.hasPending)
        assertTrue(noText.pendingRegionIds.isEmpty())
        assertTrue(noText.toTextRegions().isEmpty())
        try {
            noText.copy(noTextDetected = false).validateFor(1000, 1400)
            fail("Empty progress must not acquire a completed state implicitly")
        } catch (_: IllegalArgumentException) { }
    }

    @Test fun noTextDetectionCannotHideAnyDetectedOrPendingRegion() {
        val pending = region("")
        val progress = PageProgress.capture(1000, 1400, listOf(pending), listOf(RegionState.OCR_PENDING))
        try {
            progress.copy(noTextDetected = true).validateFor(1000, 1400)
            fail("No-text proof must not coexist with detected regions")
        } catch (_: IllegalArgumentException) { }
    }

    @Test fun successfulAndPendingGroupsHaveDifferentPersistedStates() {
        val translated = region("既知").apply { translatedText = "성공" }
        val pending = region("読める", "")
        val regions = listOf(translated, pending)
        val selection = selectOcrRegions(regions, emptySet())
        val states = resolvedRegionStates(regions, null, selection, setOf(translated))
        val saved = PageProgress.capture(1000, 1400, regions, states)
        assertEquals(listOf(RegionState.TRANSLATED, RegionState.OCR_PENDING), states)
        assertTrue(saved.hasPending)
        assertEquals(listOf(1), saved.pendingRegionIds)
        assertEquals(listOf("読める", ""), saved.regions[1].lines.map { it.text })
        assertTrue(pending.preserveOriginal)
    }

    @Test fun allBlankGroupsRemainPending() {
        val regions = listOf(region(""), region("", " \n"))
        val states = resolvedRegionStates(regions, null, selectOcrRegions(regions, emptySet()), emptySet())
        val saved = PageProgress.capture(1000, 1400, regions, states)
        assertEquals(listOf(0, 1), saved.pendingRegionIds)
        assertTrue(states.all { it == RegionState.OCR_PENDING })
    }

    @Test fun filteredSuccessfulGroupCannotHideASeparatePendingGroup() {
        val regions = listOf(region("123").apply { translatedText = "123" }, region(""))
        val selection = selectOcrRegions(regions, emptySet())
        val states = resolvedRegionStates(regions, null, selection, TextFilter.apply(selection.ready).toSet())
        val saved = PageProgress.capture(1000, 1400, regions, states)
        assertEquals(listOf(RegionState.INTENTIONALLY_KEPT, RegionState.OCR_PENDING), states)
        assertTrue(saved.hasPending)
    }

    @Test fun deliberateIgnoreIsFinalOnlyWhenNoOtherLineRemainsUnread() {
        val mixed = region("", "")
        val ignored = setOf(mixed.lines[0])
        var selection = selectOcrRegions(listOf(mixed), ignored)
        assertEquals(setOf(mixed), selection.pending)
        assertTrue(selection.intentionallyKept.isEmpty())
        mixed.lines[1].text = "読めた"
        selection = selectOcrRegions(listOf(mixed), ignored)
        assertTrue(selection.pending.isEmpty())
        assertEquals(setOf(mixed), selection.intentionallyKept)
        assertTrue(selection.ready.isEmpty())
        val states = resolvedRegionStates(listOf(mixed), null, selection, emptySet())
        val saved = PageProgress.capture(1000, 1400, listOf(mixed), states, ignored)
        assertFalse(saved.hasPending)
        assertTrue(saved.regions.single().lines[0].intentionallyKept)
        assertFalse(saved.regions.single().lines[1].intentionallyKept)
    }

    @Test fun resolvingOneGroupCannotDowngradeOrResendAnExistingTranslatedGroup() {
        val old = region("既知").apply { translatedText = "이전 번역" }
        val ignored = region("123").apply { translatedText = "123" }
        val retry = region("新しく", "読めた")
        val regions = listOf(old, ignored, retry)
        val before = listOf(RegionState.TRANSLATED, RegionState.INTENTIONALLY_KEPT, RegionState.OCR_PENDING)
        val selection = selectOcrRegions(listOf(retry), emptySet())
        assertEquals(listOf(retry), selection.ready)
        retry.translatedText = "새로 읽음"
        val after = resolvedRegionStates(regions, before, selection, setOf(retry))
        assertEquals(listOf(RegionState.TRANSLATED, RegionState.INTENTIONALLY_KEPT, RegionState.TRANSLATED), after)
        assertEquals("이전 번역", old.translatedText)
        val saved = PageProgress.capture(1000, 1400, regions, after)
        assertEquals(listOf(0, 1, 2), saved.regions.map { it.id })
        assertFalse(saved.hasPending)
    }

    @Test fun unresolvedRetryKeepsPreviousTranslationAndItsStableIndex() {
        val old = region("既知").apply { translatedText = "그대로" }
        val retry = region("", "部分")
        val regions = listOf(old, retry)
        val previous = listOf(RegionState.TRANSLATED, RegionState.OCR_PENDING)
        val after = resolvedRegionStates(regions, previous, selectOcrRegions(listOf(retry), emptySet()), emptySet())
        val saved = PageProgress.capture(1000, 1400, regions, after)
        assertEquals(previous, after)
        assertEquals("그대로", saved.regions[0].translatedText)
        assertEquals(1, saved.pendingRegionIds.single())
    }

    @Test fun captureAndRestoreDoNotShareMutableRecognitionOrTargets() {
        val original = region("一行", "二行").apply { translatedText = "원래 번역"; onArt = true }
        val saved = PageProgress.capture(1000, 1400, listOf(original), listOf(RegionState.TRANSLATED))
        original.lines[0].text = "変えた"
        original.translatedText = "변경"
        original.onArt = false
        val restored = saved.toTextRegions().single()
        assertEquals(listOf("一行", "二行"), restored.lines.map { it.text })
        assertEquals("원래 번역", restored.translatedText)
        assertTrue(restored.onArt)
        restored.lines[0].text = "別の変更"
        restored.translatedText = "다시 변경"
        assertEquals("一行", saved.regions.single().lines[0].text)
        assertEquals("원래 번역", saved.regions.single().translatedText)
    }

    @Test fun restoredGeometryAndProtectionAreIdentical() {
        val pending = region("", "読めた")
        val saved = PageProgress.capture(1000, 1400, listOf(pending), listOf(RegionState.OCR_PENDING))
        val restored = saved.toTextRegions().single()
        assertEquals(pending.lines.map { it.quad }, restored.lines.map { it.quad })
        assertEquals(pending.lines.map { it.score }, restored.lines.map { it.score })
        assertEquals(pending.direction, restored.direction)
        assertEquals(pending.angle, restored.angle)
        assertEquals(pending.cx, restored.cx)
        assertEquals(pending.cy, restored.cy)
        assertEquals(pending.boxW, restored.boxW)
        assertEquals(pending.boxH, restored.boxH)
        assertTrue(restored.preserveOriginal)
    }

    @Test fun mismatchedOriginalDimensionsAndUnknownSchemaAreRejected() {
        val saved = pendingProgress()
        rejected { saved.validateFor(999, 1400) }
        rejected { saved.copy(schemaVersion = 999).validateFor(1000, 1400) }
    }

    @Test fun duplicateOrReorderedIdsAreRejected() {
        val first = pendingProgress().regions.single()
        rejected { PageProgress(1000, 1400, listOf(first, first)).validateFor(1000, 1400) }
        rejected { PageProgress(1000, 1400, listOf(first.copy(id = 2))).validateFor(1000, 1400) }
    }

    @Test fun aBlankLineCannotBeDeclaredTranslatedOrIntentionallyKept() {
        val saved = pendingProgress()
        val region = saved.regions.single()
        rejected { saved.copy(regions = listOf(region.copy(state = RegionState.TRANSLATED, translatedText = "오류"))).validateFor(1000, 1400) }
        rejected { saved.copy(regions = listOf(region.copy(state = RegionState.INTENTIONALLY_KEPT))).validateFor(1000, 1400) }
        rejected { saved.copy(regions = listOf(region.copy(translatedText = "완료인 척"))).validateFor(1000, 1400) }
    }

    @Test fun nonfiniteAndMissingGeometryAreRejectedBeforeRendering() {
        val saved = pendingProgress()
        val region = saved.regions.single()
        rejected { saved.copy(regions = listOf(region.copy(angle = Float.NaN))).validateFor(1000, 1400) }
        rejected {
            val bad = region.lines.single().copy(quad = listOf(Pt(Float.POSITIVE_INFINITY, 0f)))
            saved.copy(regions = listOf(region.copy(lines = listOf(bad)))).validateFor(1000, 1400)
        }
        rejected { saved.copy(regions = emptyList()).validateFor(1000, 1400) }
    }

    @Test fun aNonCandidateCannotBeSilentlyTreatedAsTranslated() {
        val pending = region("")
        val selection = selectOcrRegions(listOf(pending), emptySet())
        rejected { resolvedRegionStates(listOf(pending), null, selection, setOf(pending)) }
    }

    @Test fun finiteButOutOfImageCoordinatesAreRejected() {
        val saved = pendingProgress()
        val region = saved.regions.single()
        val line = region.lines.single()
        val outside = line.copy(quad = line.quad.map { Pt(it.x + 1000, it.y) })
        rejected { saved.copy(regions = listOf(region.copy(lines = listOf(outside)))).validateFor(1000, 1400) }
    }

    @Test fun rotatedRegionsRequirePositiveBoxDimensionsWhileUnrotatedRetainFiniteValues() {
        val saved = pendingProgress()
        val region = saved.regions.single()
        rejected { saved.copy(regions = listOf(region.copy(angle = 15f, boxW = 0f, boxH = 40f))).validateFor(1000, 1400) }
        rejected { saved.copy(regions = listOf(region.copy(angle = -15f, boxW = 40f, boxH = 0f))).validateFor(1000, 1400) }
        rejected { saved.copy(regions = listOf(region.copy(angle = 15f, boxW = -1f, boxH = 40f))).validateFor(1000, 1400) }
        rejected { saved.copy(regions = listOf(region.copy(angle = -15f, boxW = 40f, boxH = -1f))).validateFor(1000, 1400) }
        saved.copy(regions = listOf(region.copy(angle = 0f, boxW = 0f, boxH = 0f))).validateFor(1000, 1400)
        saved.copy(regions = listOf(region.copy(angle = -0.0f, boxW = -4f, boxH = 25f))).validateFor(1000, 1400)
    }

    @Test fun rotatedAsymmetricEdgeGroupRejectsMovedCenterAndResizedBox() {
        val first = TextLine(listOf(Pt(2f, 0f), Pt(62f, 6f), Pt(60f, 26f), Pt(0f, 20f)), 1f)
        val second = TextLine(listOf(Pt(5f, 24f), Pt(45f, 28f), Pt(43f, 48f), Pt(3f, 44f)), 1f)
        val group = Grouping.group(listOf(first, second)).single()
        assertTrue(kotlin.math.abs(group.angle) >= 1f)
        first.text = "first"
        second.text = "second"
        group.translatedText = "완료"
        val progress = PageProgress.capture(
            500, 500, listOf(group, region("")), listOf(RegionState.TRANSLATED, RegionState.OCR_PENDING),
        )
        val original = progress.regions.first()
        for (changed in listOf(original.copy(cx = 350f), original.copy(cy = 350f),
            original.copy(boxW = 350f), original.copy(boxH = 350f))) {
            rejected { progress.copy(regions = listOf(changed, progress.regions.last())).toTextRegions() }
        }
    }

    private fun pendingProgress(): PageProgress = PageProgress.capture(
        1000, 1400, listOf(region("")), listOf(RegionState.OCR_PENDING),
    )

    private fun region(vararg text: String): TextRegion = TextRegion(
        text.mapIndexed { i, value ->
            val y = 20f + i * 45f
            TextLine(listOf(Pt(20f, y), Pt(180f, y), Pt(180f, y + 40f), Pt(20f, y + 40f)), 0.9f)
                .apply { this.text = value; direction = "h" }
        },
        direction = "h",
    )

    private fun rejected(block: () -> Unit) {
        try {
            block()
            fail("Invalid progress must be rejected")
        } catch (_: IllegalArgumentException) {
            // Expected; never coerce corrupt progress into a completed page.
        }
    }
}
