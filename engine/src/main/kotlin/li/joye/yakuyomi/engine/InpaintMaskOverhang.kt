package li.joye.yakuyomi.engine

import kotlin.math.ceil
import kotlin.math.floor

internal data class RegionOverhang(
    val region: TextRegion,
    val pixels: IntArray, // packed page indices (y * width + x) outside allow
    val bounds: PixelBounds,
)

internal object InpaintMaskOverhang {
    const val MAX_REACH_PX = 12
    const val MAX_REACH_HI_RES_PX = 20
    const val SIDE_PAD_CAP_PX = 4
    const val SEED_LOOKBACK_PX = 24
    const val MAX_ROI_PIXELS = 65_536
    const val MAX_COMPONENT_AREA = 600
    const val MAX_COMPONENT_AREA_HI_RES = 900
    const val DETACHED_MAX_GAP_PX = 10
    const val DETACHED_MAX_GAP_HI_RES_PX = 14
    const val DETACHED_MAX_AREA = 256
    const val DETACHED_MAX_AREA_HI_RES = 400
    const val DETACHED_MAX_SIDE = 16
    const val DETACHED_MAX_SIDE_HI_RES = 20
    const val DARK_WALL_LUMA = 90
    const val DARK_WALL_COVERAGE = 0.90f

    /**
     * Pure-JVM testable bounded scan for DBNet textMask (seg > 127) terminal punctuation
     * extending up to [MAX_REACH_PX] beyond an upright region's padded reading-end edge.
     * Reads only tiny per-line ROIs via callbacks; never allocates full-page scratch arrays.
     */
    fun findRegionOverhangs(
        regions: List<TextRegion>,
        protectedBounds: List<PixelBounds>,
        allowMask: IntArray?,
        pad: Int,
        dilationRadius: Int,
        pageWidth: Int,
        pageHeight: Int,
        readSegRoi: (x: Int, y: Int, w: Int, h: Int, dst: IntArray) -> Unit,
        readSourceRoi: (x: Int, y: Int, w: Int, h: Int, dst: IntArray) -> Unit,
    ): Map<TextRegion, RegionOverhang> {
        if (pageWidth <= 0 || pageHeight <= 0 || regions.isEmpty()) return emptyMap()
        val safePad = pad.coerceAtLeast(0)
        val safeRadius = dilationRadius.coerceAtLeast(0)
        val sidePad = minOf(safePad, SIDE_PAD_CAP_PX)

        val expandedProtected = protectedBounds.mapNotNull { box ->
            val expanded = PixelBounds(
                (box.left - safeRadius).coerceIn(0, pageWidth),
                (box.top - safeRadius).coerceIn(0, pageHeight),
                (box.right + safeRadius).coerceIn(0, pageWidth),
                (box.bottom + safeRadius).coerceIn(0, pageHeight),
            )
            expanded.takeIf { it.left < it.right && it.top < it.bottom }
        }
        val regionCores = regions.map { r ->
            r to PixelBounds(
                floor(r.x0).toInt().coerceIn(0, pageWidth),
                floor(r.y0).toInt().coerceIn(0, pageHeight),
                ceil(r.x1).toInt().coerceIn(0, pageWidth),
                ceil(r.y1).toInt().coerceIn(0, pageHeight),
            )
        }

        val result = LinkedHashMap<TextRegion, RegionOverhang>()
        for (region in regions) {
            if (region.preserveOriginal || obliqueRegionBox(region) != null || region.lines.isEmpty()) continue
            val isVertical = when (region.direction) {
                "v" -> true
                "h" -> false
                else -> continue
            }
            val regionAllow = PixelBounds(
                (floor(region.x0).toInt() - safePad).coerceIn(0, pageWidth),
                (floor(region.y0).toInt() - safePad).coerceIn(0, pageHeight),
                (ceil(region.x1).toInt() + safePad).coerceIn(0, pageWidth),
                (ceil(region.y1).toInt() + safePad).coerceIn(0, pageHeight),
            )
            val foreignCores = regionCores.mapNotNull { (other, core) ->
                if (other === region || core.left >= core.right || core.top >= core.bottom) null else core
            }

            fun isAllowed(x: Int, y: Int): Boolean =
                if (allowMask != null) {
                    (allowMask[y * pageWidth + x] and 0xFF) > 127
                } else {
                    regionAllow.containsPixel(x, y)
                }

            fun isOwnAllowed(x: Int, y: Int): Boolean =
                isAllowed(x, y) && regionAllow.containsPixel(x, y)

            var collected: LinkedHashSet<Int>? = null
            var minX = pageWidth
            var minY = pageHeight
            var maxX = -1
            var maxY = -1

            for (line in region.lines) {
                if (line.direction != region.direction || line.quad.size < 4) continue
                if (line.quad.any { !it.x.isFinite() || !it.y.isFinite() }) continue
                val lx0 = line.quad.minOf { it.x }
                val ly0 = line.quad.minOf { it.y }
                val lx1 = line.quad.maxOf { it.x }
                val ly1 = line.quad.maxOf { it.y }

                val lineCross = if (isVertical) {
                    (ceil(lx1) - floor(lx0)).toInt()
                } else {
                    (ceil(ly1) - floor(ly0)).toInt()
                }
                val reachPx = (lineCross * 0.35f).toInt().coerceIn(MAX_REACH_PX, MAX_REACH_HI_RES_PX)
                val maxArea = if (reachPx > MAX_REACH_PX) {
                    maxOf(
                        MAX_COMPONENT_AREA,
                        (lineCross * reachPx * 0.65f).toInt().coerceAtMost(MAX_COMPONENT_AREA_HI_RES),
                    )
                } else {
                    MAX_COMPONENT_AREA
                }
                val detachedMaxGap = if (reachPx > MAX_REACH_PX) {
                    (lineCross * 0.22f).toInt().coerceIn(DETACHED_MAX_GAP_PX, DETACHED_MAX_GAP_HI_RES_PX)
                } else {
                    DETACHED_MAX_GAP_PX
                }
                val detachedMaxSide = if (reachPx > MAX_REACH_PX) {
                    (lineCross * 0.32f).toInt().coerceIn(DETACHED_MAX_SIDE, DETACHED_MAX_SIDE_HI_RES)
                } else {
                    DETACHED_MAX_SIDE
                }
                val detachedMaxArea = if (reachPx > MAX_REACH_PX) {
                    (detachedMaxSide * detachedMaxSide).coerceAtMost(DETACHED_MAX_AREA_HI_RES)
                } else {
                    DETACHED_MAX_AREA
                }

                val extLeft: Int
                val extTop: Int
                val extRight: Int
                val extBottom: Int
                val roiLeft: Int
                val roiTop: Int
                val roiRight: Int
                val roiBottom: Int
                if (isVertical) {
                    extLeft = (floor(lx0).toInt() - sidePad).coerceIn(0, pageWidth)
                    extRight = (ceil(lx1).toInt() + sidePad).coerceIn(0, pageWidth)
                    extTop = (ceil(ly1).toInt() + safePad).coerceIn(0, pageHeight)
                    extBottom = (extTop + reachPx).coerceAtMost(pageHeight)
                    roiLeft = (extLeft - 2).coerceAtLeast(0)
                    roiRight = (extRight + 2).coerceAtMost(pageWidth)
                    roiTop = (extTop - SEED_LOOKBACK_PX).coerceAtLeast(0)
                    roiBottom = (extBottom + 2).coerceAtMost(pageHeight)
                } else {
                    extTop = (floor(ly0).toInt() - sidePad).coerceIn(0, pageHeight)
                    extBottom = (ceil(ly1).toInt() + sidePad).coerceIn(0, pageHeight)
                    extLeft = (ceil(lx1).toInt() + safePad).coerceIn(0, pageWidth)
                    extRight = (extLeft + reachPx).coerceAtMost(pageWidth)
                    roiTop = (extTop - 2).coerceAtLeast(0)
                    roiBottom = (extBottom + 2).coerceAtMost(pageHeight)
                    roiLeft = (extLeft - SEED_LOOKBACK_PX).coerceAtLeast(0)
                    roiRight = (extRight + 2).coerceAtMost(pageWidth)
                }

                if (extLeft >= extRight || extTop >= extBottom) continue
                val roiW = roiRight - roiLeft
                val roiH = roiBottom - roiTop
                val roiArea = roiW.toLong() * roiH.toLong()
                if (roiW <= 0 || roiH <= 0 || roiArea > MAX_ROI_PIXELS) continue

                val segRoi = IntArray(roiArea.toInt())
                readSegRoi(roiLeft, roiTop, roiW, roiH, segRoi)

                // Fast exit when no unmasked segmentation pixels exist in the extension strip.
                var hasCandidateSeed = false
                for (py in extTop until extBottom) {
                    val row = (py - roiTop) * roiW
                    for (px in extLeft until extRight) {
                        if ((segRoi[row + (px - roiLeft)] and 0xFF) > 127 && !isAllowed(px, py)) {
                            hasCandidateSeed = true
                            break
                        }
                    }
                    if (hasCandidateSeed) break
                }
                if (!hasCandidateSeed) continue

                val roiBounds = PixelBounds(roiLeft, roiTop, roiRight, roiBottom)
                val localProtected = expandedProtected.filter { intersects(it, roiBounds) }
                val localForeign = foreignCores.filter { intersects(it, roiBounds) }
                val crossAxisSize = if (isVertical) extRight - extLeft else extBottom - extTop
                val maxExtent = maxOf(24, (crossAxisSize * 0.85f).toInt())

                var sourceRoi: IntArray? = null
                fun ensureSourceRoi(): IntArray = sourceRoi ?: IntArray(segRoi.size).also {
                    readSourceRoi(roiLeft, roiTop, roiW, roiH, it)
                    sourceRoi = it
                }

                val visited = BooleanArray(segRoi.size)
                val queue = IntArray(segRoi.size)
                val outsideList = IntArray(maxArea + 1)

                fun processSeed(sx: Int, sy: Int) {
                    val seedLocal = (sy - roiTop) * roiW + (sx - roiLeft)
                    if (visited[seedLocal] || (segRoi[seedLocal] and 0xFF) <= 127 || isAllowed(sx, sy)) return

                    var head = 0
                    var tail = 0
                    var outsideCount = 0
                    var escaped = false
                    var blocked = false
                    var attachedInsideAllow = false
                    var oLeft = pageWidth
                    var oTop = pageHeight
                    var oRight = -1
                    var oBottom = -1

                    visited[seedLocal] = true
                    queue[tail++] = seedLocal

                    while (head < tail) {
                        val cell = queue[head++]
                        val lx = cell % roiW
                        val ly = cell / roiW
                        val px = roiLeft + lx
                        val py = roiTop + ly
                        val allowed = isAllowed(px, py)
                        if (allowed) {
                            if (!regionAllow.containsPixel(px, py)) {
                                // allowMask (AOT mode) includes other regions' allow areas; crossing into
                                // a foreign region's allow zone must block this overhang component.
                                blocked = true
                            } else {
                                val inLineSpan = if (isVertical) {
                                    px in extLeft until extRight && py < extTop
                                } else {
                                    py in extTop until extBottom && px < extLeft
                                }
                                if (inLineSpan) attachedInsideAllow = true
                            }
                        } else {
                            // Barrier 1: ROI / reach boundary escape outside allow.
                            val exceedsReach = if (isVertical) py >= extBottom else px >= extRight
                            val hitsBoundary = (px == roiLeft && roiLeft > 0) ||
                                (px == roiRight - 1 && roiRight < pageWidth) ||
                                (py == roiTop && roiTop > 0) ||
                                (py == roiBottom - 1 && roiBottom < pageHeight)
                            if (exceedsReach || hitsBoundary) {
                                escaped = true
                            }
                            // Barrier 2: Protected or foreign region exclusion.
                            if (!blocked &&
                                (
                                    localProtected.any { it.containsPixel(px, py) } ||
                                        localForeign.any { it.containsPixel(px, py) }
                                    )
                            ) {
                                blocked = true
                            }
                            if (outsideCount <= maxArea) {
                                outsideList[outsideCount] = py * pageWidth + px
                            }
                            outsideCount++
                            if (px < oLeft) oLeft = px
                            if (px > oRight) oRight = px
                            if (py < oTop) oTop = py
                            if (py > oBottom) oBottom = py
                        }

                        for (dy in -1..1) {
                            val nly = ly + dy
                            if (nly !in 0 until roiH) continue
                            val nRow = nly * roiW
                            for (dx in -1..1) {
                                if (dx == 0 && dy == 0) continue
                                val nlx = lx + dx
                                if (nlx !in 0 until roiW) continue
                                val next = nRow + nlx
                                if (visited[next] || (segRoi[next] and 0xFF) <= 127) continue
                                visited[next] = true
                                queue[tail++] = next
                            }
                        }
                    }

                    if (escaped || blocked) return
                    // Barrier 3: Size and cross-axis caps.
                    if (outsideCount !in 4..maxArea) return
                    val ow = oRight - oLeft + 1
                    val oh = oBottom - oTop + 1
                    val crossSpan = if (isVertical) ow else oh
                    if (ow > maxExtent || oh > maxExtent || crossSpan > crossAxisSize) return

                    // Barrier 4: Stroke attachment or tight detached punctuation without dark wall.
                    val admitted = if (attachedInsideAllow) {
                        true
                    } else {
                        outsideCount <= detachedMaxArea &&
                            ow <= detachedMaxSide &&
                            oh <= detachedMaxSide &&
                            hasUnblockedUpstreamStroke(
                                isVertical = isVertical,
                                oLeft = oLeft,
                                oTop = oTop,
                                oRight = oRight,
                                oBottom = oBottom,
                                extLeft = extLeft,
                                extTop = extTop,
                                extRight = extRight,
                                extBottom = extBottom,
                                roiLeft = roiLeft,
                                roiTop = roiTop,
                                roiW = roiW,
                                pageWidth = pageWidth,
                                detachedMaxGap = detachedMaxGap,
                                segRoi = segRoi,
                                admittedOverhang = collected,
                                isOwnAllowed = ::isOwnAllowed,
                                readSource = ::ensureSourceRoi,
                            )
                    }
                    if (!admitted) return

                    val target = collected ?: LinkedHashSet<Int>().also { collected = it }
                    for (i in 0 until outsideCount) {
                        target.add(outsideList[i])
                    }
                    if (oLeft < minX) minX = oLeft
                    if (oTop < minY) minY = oTop
                    if (oRight > maxX) maxX = oRight
                    if (oBottom > maxY) maxY = oBottom
                }

                // Scan reading-axis outer so upstream overhanging stems are admitted before detached dots.
                if (isVertical) {
                    for (sy in extTop until extBottom) {
                        for (sx in extLeft until extRight) {
                            processSeed(sx, sy)
                        }
                    }
                } else {
                    for (sx in extLeft until extRight) {
                        for (sy in extTop until extBottom) {
                            processSeed(sx, sy)
                        }
                    }
                }
            }

            val pixelsSet = collected
            if (pixelsSet != null && pixelsSet.isNotEmpty() && minX <= maxX && minY <= maxY) {
                val pixels = IntArray(pixelsSet.size)
                var idx = 0
                for (p in pixelsSet) pixels[idx++] = p
                result[region] = RegionOverhang(
                    region = region,
                    pixels = pixels,
                    bounds = PixelBounds(minX, minY, maxX + 1, maxY + 1),
                )
            }
        }
        return result
    }

    private fun hasUnblockedUpstreamStroke(
        isVertical: Boolean,
        oLeft: Int,
        oTop: Int,
        oRight: Int,
        oBottom: Int,
        extLeft: Int,
        extTop: Int,
        extRight: Int,
        extBottom: Int,
        roiLeft: Int,
        roiTop: Int,
        roiW: Int,
        pageWidth: Int,
        detachedMaxGap: Int,
        segRoi: IntArray,
        admittedOverhang: Set<Int>?,
        isOwnAllowed: (Int, Int) -> Boolean,
        readSource: () -> IntArray,
    ): Boolean {
        fun isUpstreamSupport(x: Int, y: Int): Boolean =
            isOwnAllowed(x, y) || (admittedOverhang != null && (y * pageWidth + x) in admittedOverhang)

        if (isVertical) {
            val minUpstreamY = maxOf(roiTop, oTop - detachedMaxGap - 1)
            val searchLeft = maxOf(extLeft, oLeft - 2)
            val searchRight = minOf(extRight - 1, oRight + 2)
            var upstreamY = -1
            for (py in oTop - 1 downTo minUpstreamY) {
                val row = (py - roiTop) * roiW
                for (px in searchLeft..searchRight) {
                    if (isUpstreamSupport(px, py) && (segRoi[row + (px - roiLeft)] and 0xFF) > 127) {
                        upstreamY = py
                        break
                    }
                }
                if (upstreamY >= 0) break
            }
            if (upstreamY < 0) return false
            val src = readSource()
            val span = oRight - oLeft + 1
            for (wy in upstreamY + 1 until oTop) {
                val row = (wy - roiTop) * roiW
                var dark = 0
                for (wx in oLeft..oRight) {
                    if (admittedOverhang != null && (wy * pageWidth + wx) in admittedOverhang) continue
                    if (isDarkOverWhite(src[row + (wx - roiLeft)])) dark++
                }
                if (dark >= span * DARK_WALL_COVERAGE) return false
            }
            return true
        } else {
            val minUpstreamX = maxOf(roiLeft, oLeft - detachedMaxGap - 1)
            val searchTop = maxOf(extTop, oTop - 2)
            val searchBottom = minOf(extBottom - 1, oBottom + 2)
            var upstreamX = -1
            for (px in oLeft - 1 downTo minUpstreamX) {
                val lx = px - roiLeft
                for (py in searchTop..searchBottom) {
                    if (isUpstreamSupport(px, py) && (segRoi[(py - roiTop) * roiW + lx] and 0xFF) > 127) {
                        upstreamX = px
                        break
                    }
                }
                if (upstreamX >= 0) break
            }
            if (upstreamX < 0) return false
            val src = readSource()
            val span = oBottom - oTop + 1
            for (wx in upstreamX + 1 until oLeft) {
                val lx = wx - roiLeft
                var dark = 0
                for (wy in oTop..oBottom) {
                    if (admittedOverhang != null && (wy * pageWidth + wx) in admittedOverhang) continue
                    if (isDarkOverWhite(src[(wy - roiTop) * roiW + lx])) dark++
                }
                if (dark >= span * DARK_WALL_COVERAGE) return false
            }
            return true
        }
    }

    /** Composite pixel RGB over opaque white so raw ARGB and flattened AnalysisRgb match bit-for-bit. */
    private fun isDarkOverWhite(argb: Int): Boolean {
        val a = (argb ushr 24) and 0xFF
        var r = (argb ushr 16) and 0xFF
        var g = (argb ushr 8) and 0xFF
        var b = argb and 0xFF
        if (a < 255) {
            val inv = 255 - a
            r = (r * a + 255 * inv + 127) / 255
            g = (g * a + 255 * inv + 127) / 255
            b = (b * a + 255 * inv + 127) / 255
        }
        val luma = (299 * r + 587 * g + 114 * b) / 1000
        return luma < DARK_WALL_LUMA
    }

    private fun intersects(a: PixelBounds, b: PixelBounds): Boolean =
        a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top
}
