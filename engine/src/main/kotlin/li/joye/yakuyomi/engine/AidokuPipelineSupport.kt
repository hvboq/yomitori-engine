package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import android.graphics.Color
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Pure helpers for Aidoku V2 pipeline orchestration (banding, S1||S3 merge, post-S5 settlement). */
internal object AidokuPipelineSupport {
    fun shouldUsePureAidokuS6S7(
        hasLayoutDetector: Boolean,
        hasMaskUnet: Boolean,
        inpainterMethod: String,
    ): Boolean = hasLayoutDetector && hasMaskUnet && inpainterMethod != "boxfill"

    fun polygonKey(polygon: List<Pt>): List<Float> {
        val out = ArrayList<Float>(polygon.size * 2)
        for (pt in polygon) {
            out.add(pt.x)
            out.add(pt.y)
        }
        return out
    }

    /**
     * Merges speculative S3 reads (on S2 fragments) with S3 reads on newly assembled polygons
     * so unjoined fragments reuse their overlapped read without a second OCR pass.
     */
    fun mergeSpeculativeS3Reads(
        assembled: List<AidokuLine>,
        speculative: List<AidokuLine>?,
        restReads: List<AidokuLine>,
    ): List<AidokuLine> {
        val byPoly = HashMap<List<Float>, Pair<String, Float>>()
        for (ln in restReads) {
            byPoly.putIfAbsent(polygonKey(ln.polygon), ln.text to ln.confidence)
        }
        if (speculative != null) {
            for (ln in speculative) {
                byPoly.putIfAbsent(polygonKey(ln.polygon), ln.text to ln.confidence)
            }
        }
        return assembled.mapNotNull { line ->
            val hit = byPoly[polygonKey(line.polygon)] ?: return@mapNotNull null
            line.copy(text = hit.first, confidence = hit.second)
        }
    }

    fun offsetRectY(rect: AidokuRect, dy: Double): AidokuRect =
        AidokuRect(rect.x0, rect.y0 + dy, rect.x1, rect.y1 + dy)

    fun offsetLayoutY(region: AidokuLayoutRegion, dy: Double): AidokuLayoutRegion =
        region.copy(bounds = offsetRectY(region.bounds, dy))

    fun offsetLineY(line: AidokuLine, dy: Double, idOffset: Int): AidokuLine {
        val dyF = dy.toFloat()
        return line.copy(
            id = line.id + idOffset,
            polygon = line.polygon.map { Pt(it.x, it.y + dyF) },
            bounds = offsetRectY(line.bounds, dy),
            measure = line.measure?.map { Pt(it.x, it.y + dyF) },
        )
    }

    fun offsetBlockY(
        block: AidokuBlock,
        dy: Double,
        idOffset: Int,
        orderOffset: Int,
        lineIdOffset: Int,
    ): AidokuBlock = block.copy(
        id = block.id + idOffset,
        lines = block.lines.map { offsetLineY(it, dy, lineIdOffset) },
        bounds = offsetRectY(block.bounds, dy),
        polygon = block.polygon.map { Pt(it.x, it.y + dy.toFloat()) },
        readingOrder = block.readingOrder + orderOffset,
        balloon = block.balloon?.let { offsetRectY(it, dy) },
        measureBounds = block.measureBounds?.let { offsetRectY(it, dy) },
        detectedBalloon = block.detectedBalloon?.let { offsetRectY(it, dy) },
        readingLines = block.readingLines.map { offsetLineY(it, dy, lineIdOffset) },
        rows = block.rows?.let {
            AidokuRowSpans(it.top + dy, it.step, it.centre, it.halfWidths.copyOf())
        },
        ground = block.ground?.let { offsetRectY(it, dy) },
        panel = block.panel?.let { offsetRectY(it, dy) },
    )

    /** Predicts the S6/S7 erase set before S5 finishes, mirroring `TranslationPipeline.swift`. */
    fun predictAidokuErasedFlags(
        blocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        eligibleFlags: BooleanArray,
    ): BooleanArray {
        val expected = blocks.mapIndexed { idx, block ->
            if (block.role == AidokuRole.BACKGROUND || idx >= eligibleFlags.size || !eligibleFlags[idx]) {
                block
            } else {
                val filled = block.copy(translation = block.sourceText)
                val asSfx = filled.copy(role = AidokuRole.SFX)
                if (AidokuRoleFilter.keepsSource(asSfx) &&
                    AidokuRoleFilter.evidence(AidokuLayoutKind.TEXT, block.bounds, layout) < 0.50
                ) {
                    asSfx
                } else {
                    filled
                }
            }
        }
        val rescued = AidokuRoleFilter.rescuingSpeech(expected, layout)
        val filtered = AidokuRoleFilter.keepingArt(rescued, layout)
        return BooleanArray(blocks.size) { idx ->
            idx < eligibleFlags.size && eligibleFlags[idx] &&
                filtered[idx].role != AidokuRole.BACKGROUND &&
                filtered[idx].translation != null &&
                !AidokuRoleFilter.keepsSource(filtered[idx])
        }
    }

    /**
     * Port of Aidoku `TranslationPipeline.settled`:
     * runs `rescuingSpeech` -> restores S4b interior geometry (`balloon`, `detectedBalloon`, `rows`,
     * `ground`, `panel`) -> runs `keepingArt` -> optional Yomitori border/ignoreBubble checks.
     */
    fun settlePostTranslation(
        output: List<AidokuBlock>,
        interior: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        borderArtifactCheck: (AidokuBlock) -> Boolean = { false },
        ignoreBubbleCheck: (AidokuBlock) -> Boolean = { false },
    ): List<AidokuBlock> {
        val interiorById = interior.associateBy { it.id }
        val rescued = AidokuRoleFilter.rescuingSpeech(output, layout).map { block ->
            val src = interiorById[block.id] ?: return@map block
            block.copy(
                balloon = src.balloon,
                detectedBalloon = src.detectedBalloon,
                rows = src.rows,
                ground = src.ground,
                panel = src.panel,
            )
        }
        val artFiltered = AidokuRoleFilter.keepingArt(rescued, layout)
        return artFiltered.map { block ->
            if (block.role != AidokuRole.BACKGROUND &&
                (borderArtifactCheck(block) || ignoreBubbleCheck(block))
            ) {
                block.copy(role = AidokuRole.BACKGROUND)
            } else {
                block
            }
        }
    }

    /**
     * Runs pure Aidoku S6+S7 per band on a tall page (`bands.size > 1`), stitching tight mask
     * and cleaned pixels back onto full-page bitmaps while preserving `page.density` and unmasked alpha.
     */
    suspend fun runAidokuS6S7Banded(
        inpainter: Inpainter,
        page: Bitmap,
        input: AnalysisRgb,
        erasedBlocks: List<AidokuBlock>,
        keptBlocks: List<AidokuBlock>,
        layout: List<AidokuLayoutRegion>,
        regions: List<TextRegion>,
        bands: List<IntRange>,
        checkActive: () -> Unit,
    ): Pair<Bitmap, Bitmap> {
        val w = page.width
        val h = page.height
        val fullMask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888).apply {
            density = page.density
            eraseColor(Color.BLACK)
        }
        val fullCleaned = page.copy(Bitmap.Config.ARGB_8888, true).apply {
            density = page.density
        }
        var transferred = false
        try {
            val rowBuf = IntArray(w * 64)
            for (band in bands) {
                checkActive()
                val y0 = band.first
                val bh = band.last - band.first + 1
                if (bh <= 0) continue
                val bandRect = AidokuRect.fromXYWH(0.0, y0.toDouble(), w.toDouble(), bh.toDouble())
                val bandErased = erasedBlocks.filter { it.bounds.intersects(bandRect) }
                    .map { offsetBlockY(it, -y0.toDouble(), 0, 0, 0) }
                if (bandErased.isEmpty()) continue
                val bandKept = keptBlocks.filter { it.bounds.intersects(bandRect) }
                    .map { offsetBlockY(it, -y0.toDouble(), 0, 0, 0) }
                val bandLayout = layout.filter { it.bounds.intersects(bandRect) }
                    .map { offsetLayoutY(it, -y0.toDouble()) }
                val bandPage = Bitmap.createBitmap(page, 0, y0, w, bh).apply { density = page.density }
                val bandInputBmp = if (input.bitmap === page) {
                    bandPage
                } else {
                    Bitmap.createBitmap(input.bitmap, 0, y0, w, bh).apply { density = page.density }
                }
                try {
                    AnalysisRgb.acquire(bandInputBmp).use { bandInput ->
                        val maskPair = inpainter.buildAidokuTightAndDilatedMasks(
                            input = bandInput,
                            erasedBlocks = bandErased,
                            keptBlocks = bandKept,
                            layout = bandLayout,
                            checkActive = checkActive,
                        )
                        try {
                            val bandCleaned = inpainter.inpaintAidokuDirectAot(
                                page = bandPage,
                                input = bandInput,
                                maskBytes = maskPair.dilatedBytes,
                                regions = emptyList(),
                                checkActive = checkActive,
                            )
                            try {
                                var dy = 0
                                while (dy < bh) {
                                    val rows = min(64, bh - dy)
                                    maskPair.tightBitmap.getPixels(rowBuf, 0, w, 0, dy, w, rows)
                                    fullMask.setPixels(rowBuf, 0, w, 0, y0 + dy, w, rows)
                                    bandCleaned.getPixels(rowBuf, 0, w, 0, dy, w, rows)
                                    fullCleaned.setPixels(rowBuf, 0, w, 0, y0 + dy, w, rows)
                                    dy += rows
                                }
                            } finally {
                                if (bandCleaned !== bandPage) bandCleaned.recycle()
                            }
                        } finally {
                            maskPair.tightBitmap.recycle()
                        }
                    }
                } finally {
                    if (bandInputBmp !== bandPage) bandInputBmp.recycle()
                    bandPage.recycle()
                }
            }
            for (r in regions) {
                if (!r.preserveOriginal) r.onArt = true
            }
            transferred = true
            return fullMask to fullCleaned
        } finally {
            if (!transferred) {
                fullMask.recycle()
                fullCleaned.recycle()
            }
        }
    }
}
