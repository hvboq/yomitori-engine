package li.joye.yakuyomi.engine

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DetectorErrorFormattingTest {

    @Test
    fun sentinelCodesMapToDistinctAccurateMessages() {
        val codes = listOf(-1, -2, -3, -4, -100, 0, -7)
        val messages = codes.associateWith { rc -> Detector.formatForwardFailure(rc, 1024, 768) }

        assertEqualsDistinct(messages.values)
        for ((rc, message) in messages) {
            assertTrue("Message for rc=$rc should start with NCNN DBNet: $message", message.startsWith("NCNN DBNet"))
            assertTrue("Message for rc=$rc should include rc=$rc: $message", message.contains("rc=$rc"))
            assertFalse("Message for rc=$rc must not misreport db.w=0 mask.w=100: $message", message.contains("db.w="))
            assertFalse("Message for rc=$rc must not misreport mask.w=: $message", message.contains("mask.w="))
        }

        assertTrue(messages.getValue(-1).contains("handle"))
        assertTrue(messages.getValue(-2).contains("1024x768"))
        assertTrue(messages.getValue(-3).contains("extractor"))
        assertTrue(messages.getValue(-4).contains("1024x768"))
        assertTrue(messages.getValue(-100).contains("JNI"))
        assertTrue(messages.getValue(0).contains("rc=0"))
    }

    private fun assertEqualsDistinct(values: Collection<String>) {
        assertTrue("Expected distinct messages per sentinel code: $values", values.toSet().size == values.size)
    }
}
