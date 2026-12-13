package li.joye.yakuyomi.engine

/** Owns only the two model inputs, never the temporary pixel readback buffers. */
internal class AotInputs(val imageChw: FloatArray, val mask: FloatArray) {
    override fun toString(): String = "AotInputs(redacted)"
}

/** Reads each image once while preserving the existing AOT planar RGB and binary-mask bits. */
internal fun prepareAotInputs(
    side: Int,
    readImagePixels: (IntArray) -> Unit,
    readMaskPixels: (IntArray) -> Unit,
): AotInputs {
    val areaLong = side.toLong() * side
    require(side > 0 && areaLong <= Int.MAX_VALUE / 3) { "Invalid AOT input dimensions" }
    val area = areaLong.toInt()
    val maskPixels = IntArray(area)
    // The image IntArray is confined to this call and is not retained through mask packing.
    val imageChw = readAndPackAotImage(area, maskPixels, readImagePixels, readMaskPixels)
    val mask = FloatArray(area)
    for (i in mask.indices) mask[i] = if ((maskPixels[i] and 0xFF) > 127) 1f else 0f
    return AotInputs(imageChw, mask)
}

private val AOT_CHANNEL_LUT = FloatArray(256) { it / 127.5f - 1f }

private fun readAndPackAotImage(
    area: Int,
    maskPixels: IntArray,
    readImagePixels: (IntArray) -> Unit,
    readMaskPixels: (IntArray) -> Unit,
): FloatArray {
    val imagePixels = IntArray(area)
    readImagePixels(imagePixels)
    readMaskPixels(maskPixels)
    val imageChw = FloatArray(3 * area)
    val area2 = 2 * area
    val lut = AOT_CHANNEL_LUT
    for (i in 0 until area) {
        // Keep the default positive zero bits in holes, including transparent-black warm-up input.
        if ((maskPixels[i] and 0xFF) > 127) continue
        val pixel = imagePixels[i]
        imageChw[i] = lut[(pixel shr 16) and 0xFF]
        imageChw[area + i] = lut[(pixel shr 8) and 0xFF]
        imageChw[area2 + i] = lut[pixel and 0xFF]
    }
    return imageChw
}
