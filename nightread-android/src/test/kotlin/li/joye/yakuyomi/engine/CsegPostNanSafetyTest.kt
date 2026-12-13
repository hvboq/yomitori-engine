package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CsegPostNanSafetyTest {

    @Test
    fun decodeAndUnionMaskRejectNanAndInfiniteClassScores() {
        for (badScore in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            val outs = CsegPost.allocOutputs()
            outs[0].fill(badScore)
            outs[1].fill(badScore)
            outs[2].fill(badScore)

            val dets = CsegPost.decode(outs)
            assertTrue("Expected no detections for cls=$badScore, got ${dets.size}", dets.isEmpty())

            val mask = CsegPost.unionMask(outs, nw = 640, nh = 640, w = 64, h = 64)
            assertEquals(64 * 64, mask.size)
            assertFalse("Expected all-false mask for cls=$badScore", mask.any { it })
        }
    }

    @Test
    fun decodeAndUnionMaskRejectNanAndInfiniteRegressionOffsets() {
        for (badReg in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            val outs = CsegPost.allocOutputs()
            outs[0].fill(-10.0f)
            outs[1].fill(-10.0f)
            outs[2].fill(-10.0f)
            val hw0 = (CsegPost.SIZE / CsegPost.STRIDES[0]) * (CsegPost.SIZE / CsegPost.STRIDES[0])
            outs[0][0] = 5.0f
            outs[3][0] = badReg
            outs[3][hw0] = 2.0f
            outs[3][2 * hw0] = 4.0f
            outs[3][3 * hw0] = 4.0f
            outs[6][168 * hw0] = 5.0f

            val dets = CsegPost.decode(outs)
            assertTrue("Expected non-finite reg=$badReg to be skipped", dets.isEmpty())

            val mask = CsegPost.unionMask(outs, nw = 640, nh = 640, w = 64, h = 64)
            assertFalse("Expected all-false mask when reg=$badReg", mask.any { it })
        }
    }

    @Test
    fun validFiniteDetectionsSurviveAlongsideNanEntries() {
        val outs = CsegPost.allocOutputs()
        val hw0 = (CsegPost.SIZE / CsegPost.STRIDES[0]) * (CsegPost.SIZE / CsegPost.STRIDES[0])
        // Corrupt most anchors with NaN and +Infinity while keeping one valid detection at index 5.
        outs[0].fill(Float.NaN)
        outs[1].fill(Float.POSITIVE_INFINITY)
        outs[2].fill(Float.NaN)
        outs[0][5] = 2.5f
        outs[3][5] = 2.0f
        outs[3][hw0 + 5] = 2.0f
        outs[3][2 * hw0 + 5] = 4.0f
        outs[3][3 * hw0 + 5] = 4.0f
        outs[6][168 * hw0 + 5] = 3.0f

        val dets = CsegPost.decode(outs)
        assertEquals(1, dets.size)
        assertEquals(5, dets[0].index)
        assertTrue(dets[0].score.isFinite() && dets[0].score > CsegPost.PIPELINE_SCORE)

        val mask = CsegPost.unionMask(outs, nw = 640, nh = 640, w = 64, h = 64)
        assertTrue("Valid finite detection should still produce foreground pixels", mask.any { it })
    }
}
