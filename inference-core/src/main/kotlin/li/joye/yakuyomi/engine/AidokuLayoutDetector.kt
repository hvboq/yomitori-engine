package li.joye.yakuyomi.engine

import android.util.Log
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

@InternalEngineApi
enum class AidokuLayoutKind {
    TEXT,
    SFX,
    BALLOON,
    FRAME,
    OTHER,
    WEAK_BALLOON,
}

/**
 * Top-left origin rectangle in page pixel coordinates, mirroring CoreGraphics `CGRect` semantics
 * across Aidoku V2 pipeline stages.
 */
@InternalEngineApi
data class AidokuRect(
    val x0: Double,
    val y0: Double,
    val x1: Double,
    val y1: Double,
) {
    val minX: Double get() = min(x0, x1)
    val minY: Double get() = min(y0, y1)
    val maxX: Double get() = max(x0, x1)
    val maxY: Double get() = max(y0, y1)
    val width: Double get() = max(0.0, maxX - minX)
    val height: Double get() = max(0.0, maxY - minY)
    val midX: Double get() = (minX + maxX) * 0.5
    val midY: Double get() = (minY + maxY) * 0.5
    val area: Double get() = width * height
    val isEmpty: Boolean get() = !(width > 0.0 && height > 0.0)
    val isFinite: Boolean get() = x0.isFinite() && y0.isFinite() && x1.isFinite() && y1.isFinite()

    fun union(other: AidokuRect): AidokuRect = AidokuRect(
        x0 = min(minX, other.minX),
        y0 = min(minY, other.minY),
        x1 = max(maxX, other.maxX),
        y1 = max(maxY, other.maxY),
    )

    fun intersection(other: AidokuRect): AidokuRect? {
        val nx0 = max(minX, other.minX)
        val ny0 = max(minY, other.minY)
        val nx1 = min(maxX, other.maxX)
        val ny1 = min(maxY, other.maxY)
        return if (nx1 >= nx0 && ny1 >= ny0) AidokuRect(nx0, ny0, nx1, ny1) else null
    }

    fun intersects(other: AidokuRect): Boolean {
        val nx0 = max(minX, other.minX)
        val ny0 = max(minY, other.minY)
        val nx1 = min(maxX, other.maxX)
        val ny1 = min(maxY, other.maxY)
        return nx1 > nx0 && ny1 > ny0
    }

    fun contains(px: Double, py: Double): Boolean =
        px >= minX && px <= maxX && py >= minY && py <= maxY

    fun insetBy(dx: Double, dy: Double): AidokuRect = AidokuRect(
        x0 = minX + dx,
        y0 = minY + dy,
        x1 = maxX - dx,
        y1 = maxY - dy,
    )

    fun offsetBy(dx: Double, dy: Double): AidokuRect = AidokuRect(
        x0 = minX + dx,
        y0 = minY + dy,
        x1 = maxX + dx,
        y1 = maxY + dy,
    )

    /** CoreGraphics-faithful inset: returns null if the rectangle collapses. */
    fun insetByOrNull(dx: Double, dy: Double): AidokuRect? {
        val nx0 = minX + dx
        val ny0 = minY + dy
        val nx1 = maxX - dx
        val ny1 = maxY - dy
        return if (nx0 <= nx1 && ny0 <= ny1) AidokuRect(nx0, ny0, nx1, ny1) else null
    }

    /** CoreGraphics-faithful `CGRect.contains(CGRect)`: false if receiver or other is null/empty/non-finite. */
    fun containsRect(other: AidokuRect?): Boolean {
        if (other == null || isEmpty || !isFinite || !other.isFinite) return false
        return other.minX >= minX && other.maxX <= maxX && other.minY >= minY && other.maxY <= maxY
    }

    fun integral(): AidokuRect = if (isEmpty) {
        this
    } else {
        AidokuRect(floor(minX), floor(minY), ceil(maxX), ceil(maxY))
    }

    fun corners(): List<Pt> = listOf(
        Pt(minX.toFloat(), minY.toFloat()),
        Pt(maxX.toFloat(), minY.toFloat()),
        Pt(maxX.toFloat(), maxY.toFloat()),
        Pt(minX.toFloat(), maxY.toFloat()),
    )

    companion object {
        fun fromXYWH(x: Double, y: Double, w: Double, h: Double): AidokuRect =
            AidokuRect(x, y, x + w, y + h)

        fun fromPoints(points: List<Pt>): AidokuRect {
            var minX = Double.POSITIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY
            var maxX = Double.NEGATIVE_INFINITY
            var maxY = Double.NEGATIVE_INFINITY
            for (p in points) {
                val px = p.x.toDouble()
                val py = p.y.toDouble()
                if (px < minX) minX = px
                if (py < minY) minY = py
                if (px > maxX) maxX = px
                if (py > maxY) maxY = py
            }
            return if (minX <= maxX && minY <= maxY) AidokuRect(minX, minY, maxX, maxY) else AidokuRect(0.0, 0.0, 0.0, 0.0)
        }
    }
}

@InternalEngineApi
data class AidokuLayoutRegion(
    val kind: AidokuLayoutKind,
    val bounds: AidokuRect,
    val score: Float,
)

/**
 * Aidoku V2 Stage S1: Koharu RF-DETR 648 layout detector (`koharu_rfdetr_648.ncnn.{param,bin}`).
 *
 * Exact Kotlin port of `PipelineLayoutDetection.swift`:
 *  - PyTorch CPU bilinear antialiased separable triangle resize to `648 x 648` RGB,
 *  - ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`),
 *  - Global top-160 `(query, class)` ranking with per-class floors (`text=0.25`, `sfx=0.20`,
 *    `balloon=0.40` with `weakBalloon=0.05..0.40`, `frame=0.50`).
 */
@InternalEngineApi
class AidokuLayoutDetector(
    modelPath: String,
    private val flavor: NcnnFlavor = NcnnFlavor.DEFAULT,
    fp16Storage: Boolean = false,
    fp16Arith: Boolean = false,
) : AutoCloseable {

    @Volatile
    private var ncnnHandle: Long = 0L
    private val handleLock = ReentrantReadWriteLock()

    init {
        require(modelPath.endsWith(".param")) { "Layout detector requires NCNN `.param` model: $modelPath" }
        check(NcnnBackend.available) { "NCNN native backend unavailable for layout detector" }
        val bin = modelPath.removeSuffix(".param") + ".bin"
        ncnnHandle = NcnnBackend.createNetEx(
            paramPath = modelPath,
            binPath = bin,
            numThreads = flavor.numThreads,
            fp16Storage = fp16Storage,
            fp16Arith = fp16Arith,
        )
        check(ncnnHandle != 0L) { "Failed to load NCNN layout model: $modelPath" }
        Log.i(TAG, "NCNN layout detector loaded $modelPath")
    }

    fun detectAnalysis(input: AnalysisRgb, checkActive: () -> Unit = {}): List<AidokuLayoutRegion> {
        val bmp = input.bitmap
        val w = bmp.width
        val h = bmp.height
        if (w <= 0 || h <= 0) return emptyList()
        val chw = preprocessToChw(
            sourceWidth = w,
            sourceHeight = h,
            readRows = { y, rows, dst -> bmp.getPixels(dst, 0, w, 0, y, w, rows) },
            checkActive = checkActive,
        )
        checkActive()
        val boxes = FloatArray(QUERIES * 4)
        val logits = FloatArray(QUERIES * CLASSES)
        val rc = handleLock.readLock().withLock {
            check(ncnnHandle != 0L) { "Layout detector is closed" }
            NcnnBackend.detectRfdetr648(
                ncnnHandle,
                chw,
                boxes,
                logits,
                flavor,
            )
        }
        check(rc == 0) { "NCNN RF-DETR layout forward failed (rc=$rc)" }
        return decode(boxes, logits, w, h)
    }

    fun warmUp() {
        val area = SIDE * SIDE
        val blank = FloatArray(3 * area)
        for (c in 0 until 3) {
            val v = (1f - MEAN[c]) / STD[c]
            blank.fill(v, c * area, (c + 1) * area)
        }
        val boxes = FloatArray(QUERIES * 4)
        val logits = FloatArray(QUERIES * CLASSES)
        val rc = handleLock.readLock().withLock {
            check(ncnnHandle != 0L) { "Layout detector is closed" }
            NcnnBackend.detectRfdetr648(ncnnHandle, blank, boxes, logits, flavor)
        }
        check(rc == 0) { "NCNN RF-DETR layout warm-up failed (rc=$rc)" }
    }

    override fun close() {
        handleLock.writeLock().withLock {
            val h = ncnnHandle
            if (h == 0L) return
            ncnnHandle = 0L
            NcnnBackend.releaseNet(h)
        }
    }

    internal class Taps(source: Int, target: Int) {
        val first = IntArray(target)
        val count = IntArray(target)
        val offset = IntArray(target)
        val weights: FloatArray

        init {
            val scale = source.toFloat() / target.toFloat()
            val support = max(scale, 1f)
            val inverse = 1f / support
            val allWeights = FloatArray(target * (ceil(support * 2f).toInt() + 4))
            var cursor = 0
            for (i in 0 until target) {
                val center = scale * (i.toFloat() + 0.5f)
                val lower = max(0, (center - support + 0.5f).toInt())
                val end = min(source, (center + support + 0.5f).toInt())
                val startOff = cursor
                var sum = 0f
                for (j in lower until end) {
                    val w = max(0f, 1f - abs((j.toFloat() + 0.5f - center) * inverse))
                    allWeights[cursor++] = w
                    sum += w
                }
                val cnt = cursor - startOff
                if (sum > 0f) {
                    for (k in startOff until cursor) {
                        allWeights[k] /= sum
                    }
                }
                first[i] = lower
                count[i] = cnt
                offset[i] = startOff
            }
            weights = allWeights.copyOf(cursor)
        }
    }

    companion object {
        private const val TAG = "AidokuLayoutDetector"
        const val SIDE = 648
        const val QUERIES = 300
        const val CLASSES = 5
        const val SELECTED_COUNT = 160
        const val LAYOUT_TEXT_FLOOR = 0.25f
        const val LAYOUT_SFX_FLOOR = 0.20f
        const val BALLOON_FLOOR = 0.40f
        const val LAYOUT_FRAME_FLOOR = 0.50f
        const val WEAK_BALLOON_FLOOR = 0.05f
        private const val ROWS_PER_BAND = 54

        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
        private val KINDS = arrayOf(
            AidokuLayoutKind.TEXT,
            AidokuLayoutKind.SFX,
            AidokuLayoutKind.BALLOON,
            AidokuLayoutKind.FRAME,
        )
        private val THRESHOLDS = floatArrayOf(
            LAYOUT_TEXT_FLOOR,
            LAYOUT_SFX_FLOOR,
            BALLOON_FLOOR,
            LAYOUT_FRAME_FLOOR,
        )
        private val UNIT_LUT = FloatArray(256) { it.toFloat() / 255f }
        private val OUT_NAMES = arrayOf("out0", "out1")

        fun preprocessToChw(
            sourceWidth: Int,
            sourceHeight: Int,
            readRow: (y: Int, dst: IntArray) -> Unit,
            checkActive: () -> Unit = {},
        ): FloatArray {
            val singleRow = IntArray(sourceWidth)
            return preprocessToChw(
                sourceWidth = sourceWidth,
                sourceHeight = sourceHeight,
                readRows = { y, rows, dst ->
                    for (dy in 0 until rows) {
                        readRow(y + dy, singleRow)
                        System.arraycopy(singleRow, 0, dst, dy * sourceWidth, sourceWidth)
                    }
                },
                checkActive = checkActive,
            )
        }

        fun preprocessToChw(
            sourceWidth: Int,
            sourceHeight: Int,
            readRows: (y: Int, rows: Int, dst: IntArray) -> Unit,
            checkActive: () -> Unit = {},
        ): FloatArray {
            require(sourceWidth > 0 && sourceHeight > 0) { "Invalid layout source size ${sourceWidth}x$sourceHeight" }
            val horizontal = Taps(sourceWidth, SIDE)
            val vertical = Taps(sourceHeight, SIDE)
            val plane = SIDE * SIDE
            val output = FloatArray(3 * plane)
            val readChunkRows = min(64, sourceHeight)
            val chunkArgb = IntArray(sourceWidth * readChunkRows)
            val lineR = FloatArray(sourceWidth)
            val lineG = FloatArray(sourceWidth)
            val lineB = FloatArray(sourceWidth)
            val hWeights = horizontal.weights
            val hFirst = horizontal.first
            val hCount = horizontal.count
            val hOffset = horizontal.offset
            val vWeights = vertical.weights

            var outStart = 0
            while (outStart < SIDE) {
                checkActive()
                val outEnd = min(SIDE, outStart + ROWS_PER_BAND)
                val firstSrcRow = vertical.first[outStart]
                val lastOut = outEnd - 1
                val lastSrcRow = vertical.first[lastOut] + vertical.count[lastOut]
                val srcRowCount = lastSrcRow - firstSrcRow
                if (srcRowCount > 0) {
                    val scratch = FloatArray(srcRowCount * 3 * SIDE)
                    var rowCursor = firstSrcRow
                    while (rowCursor < lastSrcRow) {
                        val rows = min(readChunkRows, lastSrcRow - rowCursor)
                        readRows(rowCursor, rows, chunkArgb)
                        for (dy in 0 until rows) {
                            val srcRow = rowCursor + dy
                            val argbOff = dy * sourceWidth
                            for (x in 0 until sourceWidth) {
                                val p = chunkArgb[argbOff + x]
                                lineR[x] = UNIT_LUT[(p ushr 16) and 0xFF]
                                lineG[x] = UNIT_LUT[(p ushr 8) and 0xFF]
                                lineB[x] = UNIT_LUT[p and 0xFF]
                            }
                            val base = (srcRow - firstSrcRow) * 3 * SIDE
                            for (x in 0 until SIDE) {
                                val off = hOffset[x]
                                val f0 = hFirst[x]
                                val cnt = hCount[x]
                                var sr = 0f
                                var sg = 0f
                                var sb = 0f
                                for (j in 0 until cnt) {
                                    val w = hWeights[off + j]
                                    val sx = f0 + j
                                    sr += lineR[sx] * w
                                    sg += lineG[sx] * w
                                    sb += lineB[sx] * w
                                }
                                scratch[base + x] = sr
                                scratch[base + SIDE + x] = sg
                                scratch[base + 2 * SIDE + x] = sb
                            }
                        }
                        rowCursor += rows
                    }
                    for (y in outStart until outEnd) {
                        val cnt = vertical.count[y]
                        val vOff = vertical.offset[y]
                        val srcBaseRow = vertical.first[y] - firstSrcRow
                        for (c in 0 until 3) {
                            val mean = MEAN[c]
                            val invStd = 1f / STD[c]
                            val dstRow = c * plane + y * SIDE
                            for (x in 0 until SIDE) {
                                var sum = 0f
                                for (j in 0 until cnt) {
                                    sum += scratch[(srcBaseRow + j) * 3 * SIDE + c * SIDE + x] * vWeights[vOff + j]
                                }
                                output[dstRow + x] = (sum - mean) * invStd
                            }
                        }
                    }
                }
                outStart = outEnd
            }
            return output
        }

        private fun sigmoid(value: Float): Float =
            if (value >= 0f) 1f / (1f + exp(-value)) else {
                val e = exp(value)
                e / (1f + e)
            }

        fun decode(
            boxes: FloatArray,
            logits: FloatArray,
            width: Int,
            height: Int,
        ): List<AidokuLayoutRegion> {
            require(boxes.size >= QUERIES * 4 && logits.size >= QUERIES * CLASSES) {
                "Unexpected RF-DETR output buffer sizes: boxes=${boxes.size}, logits=${logits.size}"
            }
            if (width <= 0 || height <= 0) return emptyList()

            val balloonClass = 2
            val floors = floatArrayOf(
                THRESHOLDS[0],
                THRESHOLDS[1],
                min(THRESHOLDS[2], WEAK_BALLOON_FLOOR),
                THRESHOLDS[3],
            )
            val globalFloor = floors.min()

            class ScoredQuery(val flat: Int, val confidence: Float)

            val scores = ArrayList<ScoredQuery>(256)
            for (q in 0 until QUERIES) {
                val base = q * CLASSES
                for (c in 0 until CLASSES) {
                    val raw = logits[base + c]
                    check(raw.isFinite()) { "RF-DETR layout detector produced non-finite logit at q=$q c=$c" }
                    val conf = sigmoid(raw)
                    if (conf >= globalFloor) {
                        scores.add(ScoredQuery(q * CLASSES + c, conf))
                    }
                }
            }
            scores.sortWith { a, b ->
                if (a.confidence == b.confidence) a.flat.compareTo(b.flat) else b.confidence.compareTo(a.confidence)
            }

            val page = AidokuRect(0.0, 0.0, width.toDouble(), height.toDouble())
            val regions = ArrayList<AidokuLayoutRegion>()
            val limit = min(SELECTED_COUNT, scores.size)
            for (idx in 0 until limit) {
                val cand = scores[idx]
                val c = cand.flat % CLASSES
                if (c >= floors.size || cand.confidence < floors[c]) continue
                val q = cand.flat / CLASSES
                val kind = if (c == balloonClass && cand.confidence < THRESHOLDS[c]) {
                    AidokuLayoutKind.WEAK_BALLOON
                } else {
                    KINDS[c]
                }
                val bOff = q * 4
                val cx = boxes[bOff]
                val cy = boxes[bOff + 1]
                val bw = boxes[bOff + 2]
                val bh = boxes[bOff + 3]
                check(cx.isFinite() && cy.isFinite() && bw.isFinite() && bh.isFinite() && bw >= 0f && bh >= 0f) {
                    "RF-DETR layout detector produced invalid box at q=$q: [$cx, $cy, $bw, $bh]"
                }
                val box = AidokuRect.fromXYWH(
                    x = (cx.toDouble() - bw.toDouble() * 0.5) * width.toDouble(),
                    y = (cy.toDouble() - bh.toDouble() * 0.5) * height.toDouble(),
                    w = bw.toDouble() * width.toDouble(),
                    h = bh.toDouble() * height.toDouble(),
                )
                val clipped = box.integral().intersection(page) ?: continue
                if (clipped.width < 1.0 || clipped.height < 1.0) continue
                regions.add(AidokuLayoutRegion(kind = kind, bounds = clipped, score = cand.confidence))
            }
            return regions
        }
    }
}
