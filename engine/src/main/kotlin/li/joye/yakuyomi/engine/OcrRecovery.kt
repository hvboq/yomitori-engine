package li.joye.yakuyomi.engine

/** Alternate source crops are bounded and affect recognition only, never removal geometry. */
internal data class OcrAttempt(val stripPad: Int, val bicubic: Boolean)

internal fun ocrRecoveryAttempts(stripPad: Int, bicubic: Boolean): List<OcrAttempt> {
    val pad = stripPad.coerceAtLeast(0)
    fun expanded(extra: Int): Int = (pad.toLong() + extra).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
    return listOf(
        OcrAttempt(pad, bicubic),
        OcrAttempt(expanded(4), !bicubic),
        OcrAttempt(expanded(8), bicubic),
    ).distinct()
}

/**
 * The first nonblank recognition wins. Native/capacity failures and cancellation deliberately
 * propagate; they must never be relabelled as a blank or intentionally ignored line.
 * [recognize] returns true only for a deliberate ignore policy, which stops recovery.
 */
internal suspend fun recognizeWithRecovery(
    line: TextLine,
    attempts: List<OcrAttempt>,
    recognize: suspend (OcrAttempt, Boolean) -> Boolean,
): Boolean {
    if (line.text.isNotBlank()) return false
    for ((index, attempt) in attempts.withIndex()) {
        val intentionallyKept = recognize(attempt, index == 0)
        if (intentionallyKept) return true
        if (line.text.isNotBlank()) return false
    }
    return false
}
