package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Test

class OcrConstructionTest {
    @Test fun throwingTraceReleasesAcquiredHandleAndSuccessfulSetupTransfersOwnership() {
        val previous = EngineTrace.sink
        var releases = 0
        val owner = AutoCloseable { releases++ }
        try {
            val error = AssertionError("trace")
            EngineTrace.sink = { throw error }
            assertSame(error, assertThrows(AssertionError::class.java) {
                finishOcrConstruction(owner) { EngineTrace.log("ocr.load") }
            })
            assertEquals(1, releases)
            EngineTrace.sink = null
            finishOcrConstruction(owner) { EngineTrace.log("ocr.load") }
            assertEquals(1, releases)
            owner.close()
            assertEquals(2, releases)
        } finally {
            EngineTrace.sink = previous
        }
    }
}
