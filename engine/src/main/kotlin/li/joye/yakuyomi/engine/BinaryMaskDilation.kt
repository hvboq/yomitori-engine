package li.joye.yakuyomi.engine

/**
 * In-place square dilation of the first [width] * [height] ARGB pixels.
 * A low byte greater than 127 is on, regardless of the other channels. Positive
 * radii produce opaque black/white pixels; nonpositive radii leave every byte alone.
 * Elements after the active rectangle are untouched.
 */
internal fun dilateBinaryMask(pixels: IntArray, width: Int, height: Int, radius: Int) {
    if (radius <= 0) return
    require(width > 0 && height > 0 && width.toLong() * height <= pixels.size) {
        "Binary mask dimensions exceed the pixel array"
    }

    // No clipped neighborhood can extend farther than its axis. Clamping also
    // makes an Int.MAX_VALUE radius safe without changing any included pixel.
    val radiusX = minOf(radius, width - 1)
    val radiusY = minOf(radius, height - 1)
    val ringRows = minOf(height.toLong(), 2L * radiusY + 1L).toInt()
    val ring = ByteArray(ringRows * width)
    val rowHasOn = BooleanArray(ringRows)
    var windowActiveRows = 0
    val colActive = IntArray(width)
    val maxAddX = width - radiusX - 1
    val maxAddY = height - radiusY - 1

    fun dilateRowAndAdd(srcY: Int, slotIdx: Int) {
        val row = srcY * width
        var firstOn = -1
        for (x in 0 until width) {
            if ((pixels[row + x] and 0xFF) > 127) {
                firstOn = x
                break
            }
        }
        if (firstOn < 0) {
            rowHasOn[slotIdx] = false
            return
        }
        var lastOn = width - 1
        while (lastOn > firstOn && (pixels[row + lastOn] and 0xFF) <= 127) {
            lastOn--
        }
        rowHasOn[slotIdx] = true
        windowActiveRows++
        val slotOffset = slotIdx * width
        val bandStart = maxOf(0, firstOn - radiusX)
        val bandEnd = minOf(width - 1, lastOn + radiusX)
        if (bandStart > 0) {
            ring.fill(MASK_OFF, slotOffset, slotOffset + bandStart)
        }
        if (bandEnd + 1 < width) {
            ring.fill(MASK_OFF, slotOffset + bandEnd + 1, slotOffset + width)
        }
        var active = 0
        val winStart = maxOf(0, bandStart - radiusX)
        val winEnd = minOf(width - 1, bandStart + radiusX)
        for (x in winStart..winEnd) {
            if ((pixels[row + x] and 0xFF) > 127) active++
        }
        for (x in bandStart..bandEnd) {
            val bit: Byte = if (active > 0) MASK_ON else MASK_OFF
            ring[slotOffset + x] = bit
            if (bit != MASK_OFF) colActive[x]++
            if (x >= radiusX && (pixels[row + x - radiusX] and 0xFF) > 127) active--
            // Test before adding so x + radiusX + 1 cannot overflow.
            if (x < maxAddX && (pixels[row + x + radiusX + 1] and 0xFF) > 127) active++
        }
    }

    // Seed initial vertical window [0..radiusY], row-major.
    for (y in 0..radiusY) {
        dilateRowAndAdd(y, y)
    }

    for (y in 0 until height) {
        val outRow = y * width
        val hasNext = y + 1 < height
        val leave = hasNext && y >= radiusY
        val enter = hasNext && y < maxAddY

        if (windowActiveRows == 0) {
            pixels.fill(OPAQUE_BLACK, outRow, outRow + width)
        } else {
            for (x in 0 until width) {
                pixels[outRow + x] = if (colActive[x] > 0) OPAQUE_WHITE else OPAQUE_BLACK
            }
        }

        if (leave) {
            val leaveSlotIdx = (y - radiusY) % ringRows
            if (rowHasOn[leaveSlotIdx]) {
                val leaveOffset = leaveSlotIdx * width
                for (x in 0 until width) {
                    colActive[x] -= ring[leaveOffset + x].toInt()
                }
                rowHasOn[leaveSlotIdx] = false
                windowActiveRows--
            }
        }

        if (enter) {
            val enterY = y + radiusY + 1
            // Because enterY - (y - radiusY) == 2 * radiusY + 1 == ringRows when both run,
            // leave already subtracted the retiring slot before enter overwrites it.
            dilateRowAndAdd(enterY, enterY % ringRows)
        }
    }
}

private const val MASK_ON: Byte = 1
private const val MASK_OFF: Byte = 0
private const val OPAQUE_WHITE = -1
private const val OPAQUE_BLACK = -0x1000000
