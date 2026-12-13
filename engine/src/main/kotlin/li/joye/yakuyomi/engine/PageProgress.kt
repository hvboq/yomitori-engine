package li.joye.yakuyomi.engine

import kotlin.math.abs

/** Completion is per detected group; OCR failure and deliberate source preservation differ. */
enum class RegionState { TRANSLATED, INTENTIONALLY_KEPT, OCR_PENDING }

/** Bitmap-free, persistable recognition state. Detection geometry never changes during resume. */
data class OcrLineProgress(
    val quad: List<Pt>,
    val score: Float,
    val direction: String,
    val text: String,
    val intentionallyKept: Boolean = false,
)

data class RegionProgress(
    /** Stable zero-based index assigned by the first detection/grouping pass. */
    val id: Int,
    val state: RegionState,
    val lines: List<OcrLineProgress>,
    val direction: String,
    val angle: Float = 0f,
    val cx: Float = 0f,
    val cy: Float = 0f,
    val boxW: Float = 0f,
    val boxH: Float = 0f,
    val translatedText: String = "",
    val onArt: Boolean = false,
) {
    fun toTextRegion(): TextRegion = TextRegion(
        lines.map { saved ->
            TextLine(saved.quad.map { Pt(it.x, it.y) }, saved.score).apply {
                direction = saved.direction
                text = saved.text
            }
        },
        direction, angle, cx, cy, boxW, boxH,
    ).also {
        it.translatedText = translatedText
        it.preserveOriginal = state != RegionState.TRANSLATED
        it.onArt = onArt
    }
}

/** The caller additionally binds this data and its raw detector mask to an original-image hash. */
data class PageProgress(
    val width: Int,
    val height: Int,
    val regions: List<RegionProgress>,
    val schemaVersion: Int = SCHEMA_VERSION,
    /** Explicit final detector result; ordinary empty progress is never guessed as completed. */
    val noTextDetected: Boolean = false,
) {
    val hasPending: Boolean get() = regions.any { it.state == RegionState.OCR_PENDING }
    val pendingRegionIds: List<Int> get() = regions.filter { it.state == RegionState.OCR_PENDING }.map { it.id }

    /** Reject unsupported/corrupt state instead of erasing source pixels using a guessed state. */
    fun validateFor(width: Int, height: Int) {
        require(schemaVersion == SCHEMA_VERSION) { "Unsupported OCR progress schema" }
        require(this.width == width && this.height == height && width > 0 && height > 0) {
            "OCR progress dimensions do not match original"
        }
        if (noTextDetected) {
            require(regions.isEmpty()) { "No-text OCR progress contains detected regions" }
            return
        }
        require(regions.isNotEmpty() && regions.size <= MAX_REGIONS) { "Invalid OCR progress region count" }
        var lineCount = 0
        regions.forEachIndexed { index, region ->
            require(region.id == index) { "OCR progress IDs must preserve detection order" }
            require(region.lines.isNotEmpty()) { "OCR progress region has no lines" }
            lineCount += region.lines.size
            require(lineCount <= MAX_LINES) { "OCR progress has too many lines" }
            require(region.direction == "h" || region.direction == "v") { "Invalid region direction" }
            require(
                listOf(region.angle, region.cx, region.cy, region.boxW, region.boxH).all { it.isFinite() } &&
                    (kotlin.math.abs(region.angle) < 1f || (region.boxW > 0f && region.boxH > 0f)),
            ) {
                "Invalid OCR region geometry"
            }
            region.lines.forEach { line ->
                require(line.quad.size == 4 && line.quad.all {
                    it.x.isFinite() && it.y.isFinite() && it.x in 0f..width.toFloat() && it.y in 0f..height.toFloat()
                }) {
                    "Invalid OCR line geometry"
                }
                require(line.score.isFinite() && (line.direction == "h" || line.direction == "v")) {
                    "Invalid OCR line metadata"
                }
            }
            if (abs(region.angle) >= 1f) {
                val points = region.lines.flatMap { it.quad }
                val cx = points.sumOf { it.x.toDouble() }.div(points.size).toFloat()
                val cy = points.sumOf { it.y.toDouble() }.div(points.size).toFloat()
                val (boxW, boxH) = Grouping.orientedBox(points, cx, cy, region.angle)
                // Schema 1 stores float coordinates. Allow subpixel rounding at the page scale.
                val tolerance = maxOf(0.001f, 4 * Math.ulp(maxOf(width, height).toFloat()))
                require(abs(region.cx - cx) <= tolerance && abs(region.cy - cy) <= tolerance &&
                    abs(region.boxW - boxW) <= tolerance && abs(region.boxH - boxH) <= tolerance
                ) { "Rotated OCR box does not match its lines" }
            }
            val unresolved = region.lines.any { it.text.isBlank() && !it.intentionallyKept }
            when (region.state) {
                RegionState.TRANSLATED -> require(
                    !unresolved && region.lines.none { it.intentionallyKept } && region.translatedText.hasTranslationContent(),
                ) { "Translated OCR progress contains unresolved or excluded text" }
                RegionState.INTENTIONALLY_KEPT -> require(!unresolved) { "Kept OCR progress contains unresolved text" }
                RegionState.OCR_PENDING -> require(unresolved && region.translatedText.isBlank()) {
                    "Pending OCR progress must describe unresolved source text"
                }
            }
        }
    }

    fun toTextRegions(): List<TextRegion> {
        validateFor(width, height)
        return toTextRegionsUnchecked()
    }

    internal fun toTextRegionsUnchecked(): List<TextRegion> = regions.map { it.toTextRegion() }

    companion object {
        const val SCHEMA_VERSION = 1
        private const val MAX_REGIONS = 4096
        private const val MAX_LINES = 16384

        /** Copies every mutable region/line so subsequent inference cannot mutate saved progress. */
        fun capture(
            width: Int,
            height: Int,
            regions: List<TextRegion>,
            states: List<RegionState>,
            intentionallyKeptLines: Set<TextLine> = emptySet(),
        ): PageProgress {
            require(regions.size == states.size) { "OCR progress state count mismatch" }
            return PageProgress(width, height, regions.mapIndexed { index, region ->
                RegionProgress(
                    id = index,
                    state = states[index],
                    lines = region.lines.map { line ->
                        OcrLineProgress(
                            line.quad.map { Pt(it.x, it.y) }, line.score, line.direction, line.text,
                            line in intentionallyKeptLines,
                        )
                    },
                    direction = region.direction,
                    angle = region.angle,
                    cx = region.cx,
                    cy = region.cy,
                    boxW = region.boxW,
                    boxH = region.boxH,
                    translatedText = region.translatedText,
                    onArt = region.onArt,
                )
            }).also { it.validateFor(width, height) }
        }
    }
}

internal data class OcrRegionSelection(
    val ready: List<TextRegion>,
    val pending: Set<TextRegion>,
    val intentionallyKept: Set<TextRegion>,
)

/** Pending takes precedence over ignore policy; a mixed group cannot silently lose unread lines. */
internal fun selectOcrRegions(regions: List<TextRegion>, intentionallyKeptLines: Set<TextLine>): OcrRegionSelection {
    val pending = regions.filter { region -> region.lines.any { it.text.isBlank() && it !in intentionallyKeptLines } }.toSet()
    val ignored = regions.filter { it !in pending && it.lines.any { line -> line in intentionallyKeptLines } }.toSet()
    val ready = regions.filter { it !in pending && it !in ignored && it.lines.isNotEmpty() }
    regions.forEach { it.preserveOriginal = it in pending || it in ignored }
    return OcrRegionSelection(ready, pending, ignored)
}

/** A retry can resolve pending groups but cannot downgrade or replace earlier final states. */
internal fun resolvedRegionStates(
    regions: List<TextRegion>,
    previous: List<RegionState>?,
    selection: OcrRegionSelection,
    kept: Set<TextRegion>,
): List<RegionState> {
    require(previous == null || previous.size == regions.size) { "OCR progress state count mismatch" }
    require(kept.all { it in selection.ready }) { "Translated region was not OCR-complete" }
    return regions.mapIndexed { index, region ->
        previous?.get(index)?.takeIf { it != RegionState.OCR_PENDING } ?: when (region) {
            in selection.pending -> RegionState.OCR_PENDING
            in kept -> RegionState.TRANSLATED
            in selection.intentionallyKept, in selection.ready -> RegionState.INTENTIONALLY_KEPT
            else -> error("OCR region has no explicit completion state")
        }
    }
}
