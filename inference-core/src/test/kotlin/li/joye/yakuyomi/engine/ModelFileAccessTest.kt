package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.Closeable
import java.io.FileNotFoundException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.concurrent.thread

class ModelFileAccessTest {
    @Test(timeout = 5_000)
    fun normalPinnedPairHoldsLockOnlyWhileSelectingAndOpeningAndClosesBothDescriptors() {
        val closed = mutableListOf<String>()
        val openEvents = mutableListOf<String>()
        var loadSawOpen = false

        val result = ModelFileAccess.withPinnedPair(
            selectParam = {
                assertTrue(ModelFileAccess.holdsStableNamesLock())
                openEvents += "select"
                "/models/ocr.param"
            },
            binPath = "/models/ocr.bin",
            open = { file ->
                assertTrue(ModelFileAccess.holdsStableNamesLock())
                openEvents += "open:${file.name}"
                ModelFileAccess.PinnedDescriptor(
                    "/proc/self/fd/fake-${file.name}",
                    Closeable { closed += file.name },
                )
            },
        ) { param, bin ->
            assertFalse(ModelFileAccess.holdsStableNamesLock())
            assertEquals("/proc/self/fd/fake-ocr.param", param)
            assertEquals("/proc/self/fd/fake-ocr.bin", bin)
            assertTrue(closed.isEmpty())
            assertStableNamesAvailableConcurrently()
            loadSawOpen = true
            42
        }

        assertEquals(42, result)
        assertTrue(loadSawOpen)
        assertEquals(listOf("select", "open:ocr.param", "open:ocr.bin"), openEvents)
        assertEquals(listOf("ocr.bin", "ocr.param"), closed)
    }

    @Test(timeout = 5_000)
    fun normalPinnedPairClosesBothDescriptorsWhenLoadThrows() {
        val closed = mutableListOf<String>()
        val expected = IllegalStateException("synthetic native failure")
        try {
            ModelFileAccess.withPinnedPair(
                selectParam = { "/models/ocr.param" },
                binPath = "/models/ocr.bin",
                open = { file ->
                    ModelFileAccess.PinnedDescriptor(
                        "/proc/self/fd/fake-${file.name}",
                        Closeable { closed += file.name },
                    )
                },
            ) { _, _ ->
                assertFalse(ModelFileAccess.holdsStableNamesLock())
                throw expected
            }
            fail("Expected load failure to propagate")
        } catch (actual: IllegalStateException) {
            assertSame(expected, actual)
        }
        assertEquals(listOf("ocr.bin", "ocr.param"), closed)
    }

    @Test(timeout = 5_000)
    fun missingParamFallbackRunsLoadOutsideStableNamesLock() {
        val called = AtomicBoolean(false)
        val result = ModelFileAccess.withPinnedPair(
            selectParam = {
                assertTrue(ModelFileAccess.holdsStableNamesLock())
                "/models/missing.param"
            },
            binPath = "/models/present.bin",
            open = { throw FileNotFoundException(it.path) },
        ) { param, bin ->
            called.set(true)
            assertFalse("Fallback load must not hold global stable-name lock", ModelFileAccess.holdsStableNamesLock())
            assertEquals("", param)
            assertEquals("", bin)
            assertStableNamesAvailableConcurrently()
            0L
        }
        assertTrue(called.get())
        assertEquals(0L, result)
    }

    @Test(timeout = 5_000)
    fun publicationRacingSecondOpenCannotRepairAMissingBinForThisAttempt() {
        val paramOpened = CountDownLatch(1)
        val writerReady = CountDownLatch(1)
        val writerPublished = CountDownLatch(1)
        val paramClosed = AtomicBoolean(false)
        val generation = AtomicReference("A")
        val writer = thread {
            if (paramOpened.await(2, TimeUnit.SECONDS)) {
                writerReady.countDown()
                ModelFileAccess.withStableNames { generation.set("B") }
                writerPublished.countDown()
            }
        }
        try {
            ModelFileAccess.withPinnedPair(
                selectParam = { "/models/present.param" },
                binPath = "/models/missing.bin",
                open = { file ->
                    if (file.extension == "bin") throw FileNotFoundException(file.path)
                    paramOpened.countDown()
                    assertTrue(writerReady.await(2, TimeUnit.SECONDS))
                    ModelFileAccess.PinnedDescriptor(generation.get(), Closeable { paramClosed.set(true) })
                },
            ) { param, bin ->
                assertTrue(writerPublished.await(2, TimeUnit.SECONDS))
                assertEquals("B", generation.get())
                assertFalse(paramClosed.get())
                assertEquals("A", param)
                assertEquals("", bin)
            }
        } finally {
            writer.join(2_000)
        }
        assertTrue(paramClosed.get())
    }

    @Test
    fun ocrCtcRejectsInvalidHandleDimensionsVocabularyAndBufferLengthsBeforeJni() {
        val chw = FloatArray(3 * 8 * 48)
        val pe = FloatArray(320)
        val idx = IntArray(1)
        val logp = FloatArray(1)

        assertEquals(-1, NcnnBackend.ocrCtc(0L, chw, 8, 48, pe, 1, 16, idx, logp, true))
        for (invalidVocab in listOf(Int.MIN_VALUE, -1, 0, NcnnBackend.OCR_MAX_VOCAB + 1)) {
            assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 48, pe, 1, invalidVocab, idx, logp, true))
        }
        for (invalidT in listOf(Int.MIN_VALUE, -1, 0, NcnnBackend.OCR_MAX_TIME_STEPS + 1)) {
            assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 48, pe, invalidT, 16, idx, logp, true))
        }
        assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 0, 48, pe, 1, 16, idx, logp, true))
        assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 0, pe, 1, 16, idx, logp, true))
        assertEquals(-2, NcnnBackend.ocrCtc(1L, FloatArray(1), 8, 48, pe, 1, 16, idx, logp, true))
        assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 48, FloatArray(319), 1, 16, idx, logp, true))
        assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 48, pe, 1, 16, IntArray(0), logp, true))
        assertEquals(-2, NcnnBackend.ocrCtc(1L, chw, 8, 48, pe, 1, 16, idx, FloatArray(0), true))
    }

    private fun assertStableNamesAvailableConcurrently() {
        val completed = CountDownLatch(1)
        val failure = AtomicReference<Throwable?>()
        val peer = thread(name = "stable-names-probe") {
            try {
                ModelFileAccess.withStableNames { completed.countDown() }
            } catch (error: Throwable) {
                failure.set(error)
            }
        }
        try {
            assertTrue("Another thread could not acquire withStableNames during load", completed.await(2, TimeUnit.SECONDS))
        } finally {
            peer.join(2_000)
        }
        failure.get()?.let { throw it }
        assertFalse(peer.isAlive)
    }
}
