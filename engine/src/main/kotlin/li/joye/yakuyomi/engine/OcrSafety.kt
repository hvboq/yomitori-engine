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
