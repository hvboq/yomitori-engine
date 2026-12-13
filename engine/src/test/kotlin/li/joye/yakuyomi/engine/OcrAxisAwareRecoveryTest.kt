package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

@OptIn(InternalEngineApi::class)
class OcrAxisAwareRecoveryTest {
    @Test
    fun verticalSourceExpandsReadingAxisBy10AndCapsOrthogonalAt2() {
        val source = rectangle(cx = 100f, cy = 200f, width = 30f, height = 140f, angle = 0.0)
        val originalBits = quadBits(source)
        val prior = ocrRecoveryAttempts(4, true).map { attempt ->
            sortPnts(uniformExpand(source, attempt.stripPad, 400, 500)).first
        }
        val plan = buildAxisAwareRecoveryCrop(
            sourceQuad = source,
            priorOrderedQuads = prior,
            configuredStripPad = 4,
            pageWidth = 400,
            pageHeight = 500,
            orderQuad = ::sortPnts,
        )
        assertNotNull(plan)
        val resolved = checkNotNull(plan)
        assertTrue(resolved.isVertical)
        assertEquals(14, resolved.readingPad)
        assertEquals(2, resolved.orthogonalPad)
        // Width (orthogonal) = 30 + 2*2 = 34; height (reading) = 140 + 2*14 = 168.
        val minX = resolved.orderedQuad.minOf { it.x }
        val maxX = resolved.orderedQuad.maxOf { it.x }
        val minY = resolved.orderedQuad.minOf { it.y }
        val maxY = resolved.orderedQuad.maxOf { it.y }
        assertEquals(34f, maxX - minX, 0.01f)
        assertEquals(168f, maxY - minY, 0.01f)
        assertEquals(originalBits, quadBits(source))
    }

    @Test
    fun horizontalSourceExpandsReadingAxisBy10AndCapsOrthogonalAt2() {
        for (angleDeg in listOf(-20.0, 0.0, 20.0)) {
            val angle = Math.toRadians(angleDeg)
            val source = rectangle(cx = 200f, cy = 150f, width = 120f, height = 28f, angle = angle)
            val prior = ocrRecoveryAttempts(4, true).map { attempt ->
                sortPnts(uniformExpand(source, attempt.stripPad, 500, 400)).first
            }
            val plan = buildAxisAwareRecoveryCrop(
                sourceQuad = source,
                priorOrderedQuads = prior,
                configuredStripPad = 4,
                pageWidth = 500,
                pageHeight = 400,
                orderQuad = ::sortPnts,
            )
            assertNotNull("Expected plan for angle=$angleDeg", plan)
            val resolved = checkNotNull(plan)
            assertFalse(resolved.isVertical)
            assertEquals(14, resolved.readingPad)
            assertEquals(2, resolved.orthogonalPad)
            val ux = cos(angle).toFloat()
            val uy = sin(angle).toFloat()
            val u = resolved.orderedQuad.map { it.x * ux + it.y * uy }
            val v = resolved.orderedQuad.map { -it.x * uy + it.y * ux }
            assertEquals(148f, u.max() - u.min(), 0.05f)
            assertEquals(32f, v.max() - v.min(), 0.05f)
        }
    }

    @Test
    fun clampedQuadMatchingPriorOrdinaryOrSourceQuadIsSkipped() {
        // Full-page quad clamps every expansion back to the exact same page corners.
        val fullPage = listOf(Pt(0f, 0f), Pt(99f, 0f), Pt(99f, 199f), Pt(0f, 199f))
        assertNull(
            buildAxisAwareRecoveryCrop(
                sourceQuad = fullPage,
                priorOrderedQuads = emptyList(),
                configuredStripPad = 4,
                pageWidth = 100,
                pageHeight = 200,
                orderQuad = ::sortPnts,
            ),
        )
        // Non-full-page quad whose candidate matches an explicit prior ordinary quad bit-for-bit.
        val source = rectangle(cx = 100f, cy = 200f, width = 30f, height = 140f, angle = 0.0)
        val firstPlan = checkNotNull(
            buildAxisAwareRecoveryCrop(source, emptyList(), 4, 400, 500, ::sortPnts),
        )
        assertNull(
            buildAxisAwareRecoveryCrop(
                sourceQuad = source,
                priorOrderedQuads = listOf(firstPlan.orderedQuad.map { Pt(it.x, it.y) }),
                configuredStripPad = 4,
                pageWidth = 400,
                pageHeight = 500,
                orderQuad = ::sortPnts,
            ),
        )
    }

    @Test
    fun degenerateNonFiniteTieOrDirectionFlippingCandidateIsRejected() {
        val badQuads = listOf(
            emptyList(),
            listOf(Pt(0f, 0f), Pt(10f, 0f), Pt(20f, 0f), Pt(30f, 0f)),
            listOf(Pt(Float.NaN, 0f), Pt(40f, 0f), Pt(40f, 80f), Pt(0f, 80f)),
            listOf(Pt(0f, 0f), Pt(Float.POSITIVE_INFINITY, 0f), Pt(40f, 80f), Pt(0f, 80f)),
        )
        for (quad in badQuads) {
            assertNull(buildAxisAwareRecoveryCrop(quad, emptyList(), 4, 400, 400, ::sortPnts))
        }
        // 45-degree square tie where alignmentU == alignmentV.
        val tieSource = rectangle(cx = 100f, cy = 100f, width = 40f, height = 40f, angle = 0.0)
        val diagonalOrder: (List<Pt>) -> Pair<List<Pt>, Boolean> = {
            rectangle(cx = 100f, cy = 100f, width = 40f, height = 40f, angle = Math.PI / 4) to false
        }
        assertNull(buildAxisAwareRecoveryCrop(tieSource, emptyList(), 4, 400, 400, diagonalOrder))

        // Direction flip after expansion ("v" -> "h") must be rejected.
        val verticalSource = rectangle(cx = 100f, cy = 100f, width = 30f, height = 120f, angle = 0.0)
        var calls = 0
        val flippingOrder: (List<Pt>) -> Pair<List<Pt>, Boolean> = { q ->
            calls++
            val (ordered, _) = sortPnts(q)
            ordered to (calls == 1)
        }
        assertNull(buildAxisAwareRecoveryCrop(verticalSource, emptyList(), 4, 400, 400, flippingOrder))
        assertEquals(2, calls)
    }

    @Test
    fun strictConfidenceFloorRequiresAtLeast065AndRespectsHigherUserMinProb() {
        assertTrue(acceptsAxisAwareOcrCandidate(candidate(probability = 0.65f), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = 0.649f), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = 0.70f), 0.80f))
        assertTrue(acceptsAxisAwareOcrCandidate(candidate(probability = 0.80f), 0.80f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = Float.NaN), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = Float.POSITIVE_INFINITY), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = Float.NEGATIVE_INFINITY), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = 0.90f), Float.NaN))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(probability = 0.90f), Float.POSITIVE_INFINITY))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(text = "   ", probability = 0.95f), 0.5f))
        assertFalse(acceptsAxisAwareOcrCandidate(candidate(direction = "x", probability = 0.95f), 0.5f))
    }

    @Test
    fun rejectedAxisAwareCandidateLeavesLineUntouched(): Unit = runBlocking {
        for (rejected in listOf(null, candidate(text = ""), candidate(text = "  "), candidate(probability = 0.64f))) {
            val line = line().apply { direction = "v" }
            val originalQuad = line.quad
            val originalScoreBits = line.score.toRawBits()
            assertFalse(recoverAxisAwareOcr(line, false, 0.5f) { rejected })
            assertEquals("", line.text)
            assertEquals("v", line.direction)
            assertSame(originalQuad, line.quad)
            assertEquals(originalScoreBits, line.score.toRawBits())
        }
    }

    @Test
    fun ordinarySuccessExistingTextAndIntentionalIgnoreNeverEnterAxisAware(): Unit = runBlocking {
        val existing = line().apply { text = "済" }
        assertFalse(
            recoverAxisAwareOcr(existing, false, 0.5f) {
                fail("Existing text must not run axis-aware recovery")
                null
            },
        )
        val ignored = line()
        assertFalse(
            recoverAxisAwareOcr(ignored, true, 0.5f) {
                fail("Intentionally ignored lines must not run axis-aware recovery")
                null
            },
        )
        val ordinaryLine = line()
        val kept = recognizeWithRecovery(ordinaryLine, ocrRecoveryAttempts(4, true)) { _, _ ->
            ordinaryLine.text = "読めた"
            false
        }
        assertFalse(
            recoverAxisAwareOcr(ordinaryLine, kept, 0.5f) {
                fail("Ordinary success must not run axis-aware recovery")
                null
            },
        )
        assertEquals("読めた", ordinaryLine.text)
    }

    @Test
    fun cancellationCapacityAndNativeFailuresPropagateWithoutCommit(): Unit = runBlocking {
        val failures = listOf(
            CancellationException("stop"),
            OcrInputTooLong(10000),
            IllegalStateException("native failure"),
            AssertionError("fatal"),
        )
        for (failure in failures) {
            val line = line().apply { direction = "v" }
            try {
                recoverAxisAwareOcr(line, false, 0.5f) { throw failure }
                fail("Failures must propagate unmodified")
            } catch (caught: Throwable) {
                assertSame(failure, caught)
            }
            assertEquals("", line.text)
            assertEquals("v", line.direction)
        }

        // Cancellation after prediction prevents commit.
        val line = line().apply { direction = "v" }
        val job = async {
            recoverAxisAwareOcr(line, false, 0.5f) {
                currentCoroutineContext().cancel()
                candidate(text = "確定不可", direction = "h", probability = 0.99f)
            }
        }
        try {
            job.await()
            fail("Cancellation before commit must throw")
        } catch (_: CancellationException) {
            assertEquals("", line.text)
            assertEquals("v", line.direction)
        }
    }

    @Test
    fun saturatedStripPadCannotOverflowToNegativeDimensions() {
        val source = rectangle(cx = 100f, cy = 200f, width = 30f, height = 140f, angle = 0.0)
        val plan = buildAxisAwareRecoveryCrop(
            sourceQuad = source,
            priorOrderedQuads = emptyList(),
            configuredStripPad = Int.MAX_VALUE,
            pageWidth = 400,
            pageHeight = 500,
            orderQuad = ::sortPnts,
        )
        if (plan != null) {
            assertEquals(Int.MAX_VALUE, plan.readingPad)
            assertEquals(AXIS_AWARE_ORTHOGONAL_MAX_PAD, plan.orthogonalPad)
            assertTrue(plan.orderedQuad.all { it.x in 0f..399f && it.y in 0f..499f })
            assertTrue(plan.isVertical)
        }
    }

    private fun candidate(
        text: String = "回復",
        direction: String = "v",
        probability: Float = 0.85f,
    ) = OcrAxisAwareCandidate(
        text = text,
        direction = direction,
        probability = probability,
        sourceQuad = listOf(Pt(10f, 10f), Pt(40f, 10f), Pt(40f, 120f), Pt(10f, 120f)),
    )

    private fun line() = TextLine(listOf(Pt(10f, 10f), Pt(40f, 10f), Pt(40f, 120f), Pt(10f, 120f)), 0.9f)

    private fun quadBits(quad: List<Pt>): List<Int> = quad.flatMap { listOf(it.x.toRawBits(), it.y.toRawBits()) }

    private fun rectangle(cx: Float, cy: Float, width: Float, height: Float, angle: Double): List<Pt> {
        val ux = cos(angle).toFloat()
        val uy = sin(angle).toFloat()
        fun pt(x: Float, y: Float) = Pt(cx + x * ux - y * uy, cy + x * uy + y * ux)
        return listOf(
            pt(-width / 2f, -height / 2f),
            pt(width / 2f, -height / 2f),
            pt(width / 2f, height / 2f),
            pt(-width / 2f, height / 2f),
        )
    }

    private fun uniformExpand(source: List<Pt>, pad: Int, width: Int, height: Int): List<Pt> {
        val rect = Geometry.minAreaRect(source) ?: return source
        return rect.expand(pad.toFloat()).corners().map {
            Pt(it.x.coerceIn(0f, (width - 1).toFloat()), it.y.coerceIn(0f, (height - 1).toFloat()))
        }
    }

    private fun sortPnts(quad: List<Pt>): Pair<List<Pt>, Boolean> {
        val n = quad.size
        val norms = FloatArray(n * n)
        for (i in 0 until n) for (j in 0 until n) {
            val vx = quad[i].x - quad[j].x
            val vy = quad[i].y - quad[j].y
            norms[i * n + j] = hypot(vx.toDouble(), vy.toDouble()).toFloat()
        }
        val order = (0 until n * n).sortedBy { norms[it] }
        val best0 = order[8]
        val best1 = order[10]
        var l0x = quad[best0 / n].x - quad[best0 % n].x
        var l0y = quad[best0 / n].y - quad[best0 % n].y
        val l1x = quad[best1 / n].x - quad[best1 % n].x
        val l1y = quad[best1 / n].y - quad[best1 % n].y
        if (l0x * l1x + l0y * l1y < 0f) {
            l0x = -l0x
            l0y = -l0y
        }
        val sx = abs((l0x + l1x) / 2f)
        val sy = abs((l0y + l1y) / 2f)
        val isV = sx <= sy
        return if (isV) {
            val byY = quad.sortedBy { it.y }
            val first2 = listOf(byY[0], byY[1]).sortedBy { it.x }
            val last2 = listOf(byY[2], byY[3]).sortedBy { it.x }
            listOf(first2[0], first2[1], last2[1], last2[0]) to true
        } else {
            val byX = quad.sortedBy { it.x }
            val ls = listOf(byX[0], byX[1]).sortedBy { it.y }
            val rs = listOf(byX[2], byX[3]).sortedBy { it.y }
            listOf(ls[0], rs[0], rs[1], ls[1]) to false
        }
    }
}
