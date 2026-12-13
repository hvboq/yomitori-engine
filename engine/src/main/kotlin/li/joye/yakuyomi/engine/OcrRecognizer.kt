package li.joye.yakuyomi.engine

import android.graphics.Bitmap

/**
 * Recognition fills only the supplied lines. The returned input-line identities were deliberately
 * excluded by an OCR policy (for example ignoreBubble), rather than unsuccessfully recognized.
 * An empty return never means recognition succeeded: blank line text remains pending.
 */
interface OcrRecognizer : AutoCloseable {
    /** Only intentional exclusion semantics; decorators must delegate the actual recognizer's policy. */
    val intentionalFilterContext: TranslationContext? get() = null

    suspend fun recognize(page: Bitmap, lines: List<TextLine>): Set<TextLine>

    /**
     * Normal return requires the warm-up attempt to complete. Implementations propagate failures;
     * the lifetime owner decides whether an ordinary failure permits a serialized fallback.
     */
    fun warmUp()
    override fun close()
}
