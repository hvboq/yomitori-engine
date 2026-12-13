package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import kotlinx.coroutines.runBlocking
import li.joye.yakuyomi.engine.promptoptions.translate
import li.joye.yakuyomi.engine.promptoptions.translationContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test

class TranslatorOptionsCompatibilityTest {
    private val options = TranslationPromptOptions(styleNote = "polite")

    @Test fun oldTranslatorDefaultDelegatesOnlyForEmpty() = runBlocking<Unit> {
        var calls = 0
        val old = object : Translator {
            override val translationContext = TranslationContext("a".repeat(64))
            override suspend fun translate(queries: List<String>) = queries.also { calls++ }
        }
        assertSame(old.translationContext, old.translationContext(TranslationPromptOptions.EMPTY))
        assertNull(old.translationContext(options))
        assertEquals(listOf("a"), old.translate(listOf("a"), TranslationPromptOptions.EMPTY))
        assertThrows(IllegalStateException::class.java) { runBlocking { old.translate(emptyList(), options) } }
        assertEquals(1, calls)
    }

    @Test fun oldEngineDefaultContextAndRejectPaths() {
        val old = object : TranslationEngine {
            override suspend fun translatePage(page: Bitmap): PageResult = error("unexpected inference")
            override fun warmUp() = Unit
            override fun close() = Unit
        }
        assertNull(old.translationContext(options))
        assertNull(old.translationContext(TranslationPromptOptions.EMPTY))
    }

    @Test fun unknownContextFailsBeforeComponentWork() = runBlocking<Unit> {
        LlmTranslator("", postProcess = { it }).use { llm ->
            assertNull(llm.contextForOptions(options))
            assertNotNull(llm.translateDetailedWithOptions(emptyList(), options).error)
            assertThrows(IllegalStateException::class.java) {
                runBlocking { llm.translateWithOptions(emptyList(), options) }
            }
            assertNull(llm.lastRaw)
            assertNull(llm.translateDetailed(emptyList()).error)
        }
    }
}
