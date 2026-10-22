package li.joye.yakuyomi.engine

internal const val OCR_MAX_TIME_STEPS = 2048

/** A capacity error is not an empty OCR result: callers must keep the page retryable. */
internal class OcrInputTooLong(width: Long) : IllegalArgumentException(
    "OCR input exceeds model capacity: width=$width, maximum time steps=$OCR_MAX_TIME_STEPS",
)

/** Check before warp/CHW allocation; Long arithmetic also rejects overflowing width sums. */
internal fun checkedOcrInputWidth(stripWidth: Int, rightMargin: Int): Int {
    require(stripWidth > 0 && rightMargin >= 0) { "Invalid OCR input dimensions" }
    val width = stripWidth.toLong() + rightMargin
    if (width / 4 - 1 > OCR_MAX_TIME_STEPS) throw OcrInputTooLong(width)
    return width.toInt()
}

/** Never erase a whole grouped balloon when any of its detected lines remains unread. */
internal fun completeOcrRegions(regions: List<TextRegion>): List<TextRegion> = regions.filter { region ->
    val complete = region.lines.isNotEmpty() && region.lines.all { it.text.isNotBlank() }
    region.preserveOriginal = !complete
    complete
}.also { complete ->
    // All-blank pages keep their existing skip policy. A partly read page with nothing safe
    // to translate is different: do not let the caller mark it as an OCR-empty success.
    check(complete.isNotEmpty() || regions.none { it.sourceText.isNotBlank() }) {
        "incomplete OCR: recognized text exists but no complete region can be translated"
    }
}
