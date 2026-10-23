package li.joye.yakuyomi.engine

/**
 * A target needs content beyond whitespace and Unicode control/format characters before source
 * pixels may be removed. This checks code-point categories, not whether every font draws ink.
 * Meaningful joiners and direction controls in otherwise usable text are preserved unchanged.
 */
internal fun String.hasTranslationContent(): Boolean {
    var offset = 0
    while (offset < length) {
        val codePoint = Character.codePointAt(this, offset)
        val type = Character.getType(codePoint)
        if (!Character.isWhitespace(codePoint) && !Character.isSpaceChar(codePoint) &&
            type != Character.CONTROL.toInt() && type != Character.FORMAT.toInt()) {
            return true
        }
        offset += Character.charCount(codePoint)
    }
    return false
}
