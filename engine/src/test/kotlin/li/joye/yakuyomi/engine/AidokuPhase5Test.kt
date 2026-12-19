package li.joye.yakuyomi.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class AidokuPhase5Test {

    @Test
    fun pureAidokuGateRequiresLayoutDetectorMaskUnetAndNonBoxfill() {
        assertTrue(AidokuPipelineSupport.shouldUsePureAidokuS6S7(hasLayoutDetector = true, hasMaskUnet = true, inpainterMethod = "aot"))
        assertFalse(AidokuPipelineSupport.shouldUsePureAidokuS6S7(hasLayoutDetector = false, hasMaskUnet = true, inpainterMethod = "aot"))
        assertFalse(AidokuPipelineSupport.shouldUsePureAidokuS6S7(hasLayoutDetector = true, hasMaskUnet = false, inpainterMethod = "aot"))
        assertFalse(AidokuPipelineSupport.shouldUsePureAidokuS6S7(hasLayoutDetector = true, hasMaskUnet = true, inpainterMethod = "boxfill"))
    }

    @Test
    fun mergeSpeculativeS3ReadsReusesUnjoinedPolygonsAndFillsMergedOnes() {
        val polyA = listOf(Pt(0f, 0f), Pt(20f, 0f), Pt(20f, 80f), Pt(0f, 80f))
        val polyB = listOf(Pt(40f, 0f), Pt(60f, 0f), Pt(60f, 80f), Pt(40f, 80f))
        val lineA = AidokuLine(0, polyA, AidokuRect(0.0, 0.0, 20.0, 80.0), true, 0.9f)
        val lineB = AidokuLine(1, polyB, AidokuRect(40.0, 0.0, 60.0, 80.0), true, 0.9f)
        val merged = AidokuPipelineSupport.mergeSpeculativeS3Reads(
            assembled = listOf(lineA, lineB),
            speculative = listOf(lineA.copy(text = "あいう", confidence = 0.92f)),
            restReads = listOf(lineB.copy(text = "えおか", confidence = 0.88f)),
        )
        assertEquals(2, merged.size)
        assertEquals("あいう", merged[0].text)
        assertEquals(0.92f, merged[0].confidence, 1e-6f)
        assertEquals("えおか", merged[1].text)
        assertEquals(0.88f, merged[1].confidence, 1e-6f)
    }

    @Test
    fun tallPageBandOffsetsShiftGeometryAndRestoreRowSpans() {
        val r = AidokuRect(10.0, 20.0, 80.0, 120.0)
        val ln = AidokuLine(2, r.corners(), r, true, 0.95f, "안녕", 0.95f)
        val spans = AidokuRowSpans(top = 15.0, step = 4.0, centre = 45.0, halfWidths = doubleArrayOf(30.0, 32.0))
        val blk = AidokuBlock(
            id = 1,
            lines = listOf(ln),
            bounds = r,
            polygon = r.corners(),
            vertical = true,
            readingOrder = 1,
            sourceText = "안녕",
            balloon = AidokuRect(5.0, 10.0, 90.0, 130.0),
            detectedBalloon = AidokuRect(5.0, 10.0, 90.0, 130.0),
            rows = spans,
            ground = AidokuRect(0.0, 0.0, 100.0, 150.0),
            panel = AidokuRect(0.0, 0.0, 100.0, 200.0),
        )
        val shifted = AidokuPipelineSupport.offsetBlockY(blk, dy = 1000.0, idOffset = 10, orderOffset = 5, lineIdOffset = 100)
        assertEquals(11, shifted.id)
        assertEquals(6, shifted.readingOrder)
        assertEquals(102, shifted.lines[0].id)
        assertEquals(1020.0, shifted.bounds.minY, 1e-9)
        assertEquals(1010.0, shifted.balloon!!.minY, 1e-9)
        assertEquals(1015.0, shifted.rows!!.top, 1e-9)
        assertEquals(1000.0, shifted.panel!!.minY, 1e-9)
    }

    @Test
    fun settlePostTranslationRestoresInteriorGeometryAndAppliesArtAndBorderChecks() {
        val balloon = AidokuRect(10.0, 10.0, 200.0, 200.0)
        val interior = AidokuBlock(
            id = 0,
            lines = listOf(AidokuLine(0, AidokuRect(50.0, 50.0, 80.0, 140.0).corners(), AidokuRect(50.0, 50.0, 80.0, 140.0), true, 0.99f, "おはよう", 0.99f)),
            bounds = AidokuRect(50.0, 50.0, 80.0, 140.0),
            polygon = AidokuRect(50.0, 50.0, 80.0, 140.0).corners(),
            vertical = true,
            readingOrder = 0,
            sourceText = "おはよう",
            balloon = balloon,
            detectedBalloon = balloon,
            rows = AidokuRowSpans(50.0, 4.0, 65.0, doubleArrayOf(50.0)),
            ground = balloon,
            panel = AidokuRect(0.0, 0.0, 300.0, 300.0),
        )
        val postLlm = interior.copy(
            role = AidokuRole.SFX,
            translation = "좋은 아침",
            balloon = null,
            detectedBalloon = null,
            rows = null,
            ground = null,
            panel = null,
        )
        val layout = listOf(AidokuLayoutRegion(AidokuLayoutKind.BALLOON, balloon, 0.9f))
        val settled = AidokuPipelineSupport.settlePostTranslation(listOf(postLlm), listOf(interior), layout).single()
        assertEquals(AidokuRole.DIALOGUE, settled.role)
        assertEquals(balloon, settled.balloon)
        assertEquals(balloon, settled.detectedBalloon)
        assertEquals(50.0, settled.rows!!.top, 1e-9)

        val borderDropped = AidokuPipelineSupport.settlePostTranslation(
            listOf(postLlm), listOf(interior), layout, borderArtifactCheck = { true },
        ).single()
        assertEquals(AidokuRole.BACKGROUND, borderDropped.role)
    }

    @Test
    fun spareRunsAfterDilationClearsOversizedErasedOverlapWithoutTouchingSafePixels() {
        val w = 40
        val h = 40
        val mask = ByteArray(w * h)
        // Put foreground at (15, 15) inside oversized erased box [2..38, 2..38].
        // Dilation radius 3 reaches [12..18, 12..18]; spare clears kept [15..20, 15..20] inset -2px => [13..22, 13..22].
        mask[15 * w + 15] = 1
        AidokuRemovalMask.dilateByteMask(mask, w, h, 3)
        assertEquals(1, mask[17 * w + 17].toInt())
        assertEquals(1, mask[12 * w + 12].toInt())
        val erased = AidokuBlock(
            id = 0,
            lines = listOf(AidokuLine(0, AidokuRect(2.0, 2.0, 38.0, 38.0).corners(), AidokuRect(2.0, 2.0, 38.0, 38.0), false, 0.9f)),
            bounds = AidokuRect(2.0, 2.0, 38.0, 38.0),
            polygon = AidokuRect(2.0, 2.0, 38.0, 38.0).corners(),
            vertical = false,
            readingOrder = 0,
            sourceText = "big",
        )
        val kept = AidokuBlock(
            id = 1,
            lines = listOf(AidokuLine(1, AidokuRect(15.0, 15.0, 20.0, 20.0).corners(), AidokuRect(15.0, 15.0, 20.0, 20.0), false, 0.9f)),
            bounds = AidokuRect(15.0, 15.0, 20.0, 20.0),
            polygon = AidokuRect(15.0, 15.0, 20.0, 20.0).corners(),
            vertical = false,
            readingOrder = 1,
            sourceText = "small",
        )
        AidokuRemovalMask.spare(mask, w, h, kept = listOf(kept), erased = listOf(erased))
        assertEquals(0, mask[17 * w + 17].toInt())
        assertEquals(1, mask[12 * w + 12].toInt())
    }
}
