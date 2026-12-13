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
class OcrSiblingOverlapRecoveryTest {
    @Test
    fun verticalLeftAndRightSideSiblingOverlapTrimsIntrudedEdgeAcrossUprightAndTiltedQuads() {
        for (angleDeg in listOf(-20.0, 0.0, 20.0)) {
            val angle = Math.toRadians(angleDeg)
            val cx = 250f
            val cy = 250f
            val w = 40f
            val h = 110f
            val source = rectangle(cx, cy, w, h, angle)
            val originalBits = quadBits(source)
            val uCrossX = cos(angle).toFloat()
            val uCrossY = sin(angle).toFloat()

            // Left-side sibling intrudes 16px (40% of 40px) from the left (start) side.
            val leftSibling = rectangle(cx - 24f * uCrossX, cy - 24f * uCrossY, w, 150f, angle)
            val leftPlan = checkNotNull(
                buildSiblingDeoverlapRecoveryCrop(
                    sourceQuad = source,
                    siblingQuads = listOf(source, leftSibling),
                    configuredStripPad = 4,
                    pageWidth = 500,
                    pageHeight = 500,
                    orderQuad = ::sortPnts,
                ),
            )
            assertTrue("Expected vertical plan at angle=$angleDeg", leftPlan.isVertical)
            assertEquals(4, leftPlan.stripPad)
            assertTrue(nondegenerateCropQuad(leftPlan.orderedQuad))
            assertEquals(originalBits, quadBits(source))

            val (orderedSource, _) = sortPnts(source)
            val origin = orderedSource[0]
            val uReadX = -uCrossY
            val uReadY = uCrossX
            val leftCrossProj = leftPlan.orderedQuad.map {
                (it.x - origin.x) * uCrossX + (it.y - origin.y) * uCrossY
            }
            val leftReadProj = leftPlan.orderedQuad.map {
                (it.x - origin.x) * uReadX + (it.y - origin.y) * uReadY
            }
            // Start side trimmed to sibC1 - 2 = 16 - 2 = 14; right side padded to 40 + 4 = 44.
            assertEquals(14f, leftCrossProj.min(), 0.25f)
            assertEquals(44f, leftCrossProj.max(), 0.25f)
            // Reading axis padded by 4 on both ends: -4 .. 114.
            assertEquals(-4f, leftReadProj.min(), 0.25f)
            assertEquals(114f, leftReadProj.max(), 0.25f)

            // Right-side sibling intrudes 16px from the right (end) side.
            val rightSibling = rectangle(cx + 24f * uCrossX, cy + 24f * uCrossY, w, 150f, angle)
            val rightPlan = checkNotNull(
                buildSiblingDeoverlapRecoveryCrop(
                    sourceQuad = source,
                    siblingQuads = listOf(source, rightSibling),
                    configuredStripPad = 4,
                    pageWidth = 500,
                    pageHeight = 500,
                    orderQuad = ::sortPnts,
                ),
            )
            assertTrue(rightPlan.isVertical)
            val rightCrossProj = rightPlan.orderedQuad.map {
                (it.x - origin.x) * uCrossX + (it.y - origin.y) * uCrossY
            }
            // Left side padded to -4; right side trimmed to sibC0 + 2 = 24 + 2 = 26.
            assertEquals(-4f, rightCrossProj.min(), 0.25f)
            assertEquals(26f, rightCrossProj.max(), 0.25f)
        }
    }

    @Test
    fun horizontalTopAndBottomSiblingOverlapTrimsIntrudedEdgeAcrossUprightAndTiltedQuads() {
        for (angleDeg in listOf(-15.0, 0.0, 15.0)) {
            val angle = Math.toRadians(angleDeg)
            val cx = 250f
            val cy = 250f
            val w = 130f
            val h = 36f
            val source = rectangle(cx, cy, w, h, angle)
            val uReadX = cos(angle).toFloat()
            val uReadY = sin(angle).toFloat()
            val uCrossX = -uReadY
            val uCrossY = uReadX

            // Top-side sibling intrudes 14px (~39% of 36px) from top (start of cross axis).
            val topSibling = rectangle(cx - 22f * uCrossX, cy - 22f * uCrossY, 160f, h, angle)
            val topPlan = checkNotNull(
                buildSiblingDeoverlapRecoveryCrop(
                    sourceQuad = source,
                    siblingQuads = listOf(source, topSibling),
                    configuredStripPad = 4,
                    pageWidth = 500,
                    pageHeight = 500,
                    orderQuad = ::sortPnts,
                ),
            )
            assertFalse("Expected horizontal plan at angle=$angleDeg", topPlan.isVertical)
            assertEquals(4, topPlan.stripPad)
            assertTrue(nondegenerateCropQuad(topPlan.orderedQuad))

            val (orderedSource, _) = sortPnts(source)
            val origin = orderedSource[0]
            val crossProj = topPlan.orderedQuad.map {
                (it.x - origin.x) * uCrossX + (it.y - origin.y) * uCrossY
            }
            val readProj = topPlan.orderedQuad.map {
                (it.x - origin.x) * uReadX + (it.y - origin.y) * uReadY
            }
            // Top trimmed to 14 - 2 = 12; bottom padded to 36 + 4 = 40.
            assertEquals(12f, crossProj.min(), 0.25f)
            assertEquals(40f, crossProj.max(), 0.25f)
            // Reading axis padded by 4 on both ends: -4 .. 134.
            assertEquals(-4f, readProj.min(), 0.25f)
            assertEquals(134f, readProj.max(), 0.25f)
            // Verify [LT, RT, RB, LB] ordering: LT->RT moves along +uRead, LT->LB moves along +uCross.
            val lt = topPlan.orderedQuad[0]
            val rt = topPlan.orderedQuad[1]
            val lb = topPlan.orderedQuad[3]
            assertTrue((rt.x - lt.x) * uReadX + (rt.y - lt.y) * uReadY > 100f)
            assertTrue((lb.x - lt.x) * uCrossX + (lb.y - lt.y) * uCrossY > 20f)

            // Bottom-side sibling intrudes 14px (~39% of 36px) from bottom (end of cross axis).
            val bottomSibling = rectangle(cx + 22f * uCrossX, cy + 22f * uCrossY, 160f, h, angle)
            val bottomPlan = checkNotNull(
                buildSiblingDeoverlapRecoveryCrop(
                    sourceQuad = source,
                    siblingQuads = listOf(source, bottomSibling),
                    configuredStripPad = 4,
                    pageWidth = 500,
                    pageHeight = 500,
                    orderQuad = ::sortPnts,
                ),
            )
            assertFalse(bottomPlan.isVertical)
            val bottomCrossProj = bottomPlan.orderedQuad.map {
                (it.x - origin.x) * uCrossX + (it.y - origin.y) * uCrossY
            }
            // Top padded to -4; bottom trimmed to sibC0 + 2 = 22 + 2 = 24.
            assertEquals(-4f, bottomCrossProj.min(), 0.25f)
            assertEquals(24f, bottomCrossProj.max(), 0.25f)
        }
    }

    @Test
    fun rejectsSmallHugeOppositeDirectionLowReadingOverlapAndDegenerateCases() {
        val source = listOf(Pt(100f, 100f), Pt(140f, 100f), Pt(140f, 200f), Pt(100f, 200f))

        // Overlap too small: intrudes only 6px (15% < 18% of 40px).
        val tooSmall = listOf(Pt(66f, 90f), Pt(106f, 90f), Pt(106f, 210f), Pt(66f, 210f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(source, tooSmall), 4, 400, 400, ::sortPnts))

        // Overlap too huge from left: intrudes 32px (80% > 75% of 40px).
        val tooHugeSingle = listOf(Pt(80f, 90f), Pt(132f, 90f), Pt(132f, 210f), Pt(80f, 210f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(source, tooHugeSingle), 4, 400, 400, ::sortPnts))

        // Both sides intrude heavily leaving < max(14, 0.35 * 40) = 14px remaining (left trim 18, right trim 24 -> 6px).
        val heavyLeft = listOf(Pt(70f, 90f), Pt(120f, 90f), Pt(120f, 210f), Pt(70f, 210f))
        val heavyRight = listOf(Pt(122f, 90f), Pt(170f, 90f), Pt(170f, 210f), Pt(122f, 210f))
        assertNull(
            buildSiblingDeoverlapRecoveryCrop(source, listOf(source, heavyLeft, heavyRight), 4, 400, 400, ::sortPnts),
        )

        // Small source (crossLen = 20) where remaining < 14f (left intrudes 10 -> trim=8 -> remaining=12 < 14).
        val narrowSource = listOf(Pt(100f, 100f), Pt(120f, 100f), Pt(120f, 200f), Pt(100f, 200f))
        val narrowSib = listOf(Pt(80f, 90f), Pt(110f, 90f), Pt(110f, 210f), Pt(80f, 210f))
        assertNull(
            buildSiblingDeoverlapRecoveryCrop(narrowSource, listOf(narrowSource, narrowSib), 4, 400, 400, ::sortPnts),
        )

        // Opposite direction (horizontal sibling overlapping vertical source) must be ignored.
        val horizontalSib = listOf(Pt(40f, 130f), Pt(118f, 130f), Pt(118f, 170f), Pt(40f, 170f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(source, horizontalSib), 4, 400, 400, ::sortPnts))

        // Reading-axis overlap below 50% (only 30px of 100px).
        val lowReadOverlap = listOf(Pt(70f, 170f), Pt(118f, 170f), Pt(118f, 270f), Pt(70f, 270f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(source, lowReadOverlap), 4, 400, 400, ::sortPnts))

        // Self-only or empty sibling list returns null.
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, emptyList(), 4, 400, 400, ::sortPnts))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(source), 4, 400, 400, ::sortPnts))

        // Too-small source (< 16px crossLen), non-finite, or invalid page dimensions return null.
        val tiny = listOf(Pt(100f, 100f), Pt(114f, 100f), Pt(114f, 200f), Pt(100f, 200f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(tiny, listOf(tiny, heavyLeft), 4, 400, 400, ::sortPnts))
        val nanQuad = listOf(Pt(Float.NaN, 100f), Pt(140f, 100f), Pt(140f, 200f), Pt(100f, 200f))
        assertNull(buildSiblingDeoverlapRecoveryCrop(nanQuad, listOf(heavyLeft), 4, 400, 400, ::sortPnts))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(heavyLeft), 4, 0, 400, ::sortPnts))
        assertNull(buildSiblingDeoverlapRecoveryCrop(source, listOf(heavyLeft), 4, 400, 0, ::sortPnts))
    }

    @Test
    fun authoritativeIsVerticalIsPreservedEvenWhenTrimmedAndPaddedBoxAspectFlips() {
        // Vertical source (40x46) near top/bottom page boundaries of a 400x52 page.
        val source = listOf(Pt(100f, 2f), Pt(140f, 2f), Pt(140f, 48f), Pt(100f, 48f))
        assertTrue(sortPnts(source).second)
        // Left-side vertical sibling (42x50) intrudes 12px (30% of 40px) from the left.
        val leftSibling = listOf(Pt(70f, 1f), Pt(112f, 1f), Pt(112f, 51f), Pt(70f, 51f))
        assertTrue(sortPnts(leftSibling).second)

        val plan = checkNotNull(
            buildSiblingDeoverlapRecoveryCrop(
                sourceQuad = source,
                siblingQuads = listOf(source, leftSibling),
                configuredStripPad = 24,
                pageWidth = 400,
                pageHeight = 52,
                orderQuad = ::sortPnts,
            ),
        )
        // Trimmed left=110, padded right=164 (width=54), clamped top=0..bottom=51 (height=51):
        // re-running sortPnts would flip to horizontal, yet plan.isVertical stays authoritatively true.
        val trimmedWidth = plan.orderedQuad[1].x - plan.orderedQuad[0].x
        val trimmedHeight = plan.orderedQuad[3].y - plan.orderedQuad[0].y
        assertTrue("Expected aspect flip width=$trimmedWidth > height=$trimmedHeight", trimmedWidth > trimmedHeight)
        assertFalse(sortPnts(plan.orderedQuad).second)
        assertTrue(plan.isVertical)
    }

    @Test
    fun confidenceFloorAndValidationRulesEnforceMinProb065AndValidFields() {
        assertTrue(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = 0.65f), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = 0.649f), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = 0.70f), 0.80f))
        assertTrue(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = 0.80f), 0.80f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = Float.NaN), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = Float.POSITIVE_INFINITY), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(probability = 0.90f), Float.NaN))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(text = ""), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(text = "   "), 0.5f))
        assertFalse(acceptsSiblingDeoverlapOcrCandidate(candidate(direction = "x"), 0.5f))
        assertFalse(
            acceptsSiblingDeoverlapOcrCandidate(
                OcrSiblingDeoverlapCandidate("あいう", "v", 0.95f, listOf(Pt(0f, 0f))),
                0.5f,
            ),
        )
    }

    @Test
    fun recoverSiblingDeoverlapLeavesLineQuadImmutableAndNoOpsWhenNonBlankOrIgnored(): Unit = runBlocking {
        // Existing text no-op.
        val existing = line().apply { text = "済" }
        assertFalse(
            recoverSiblingDeoverlapOcr(existing, false, 0.5f) {
                fail("Existing text must not run sibling de-overlap recovery")
                null
            },
        )

        // Intentionally kept no-op.
        val ignored = line()
        assertFalse(
            recoverSiblingDeoverlapOcr(ignored, true, 0.5f) {
                fail("Intentionally ignored line must not run sibling de-overlap recovery")
                null
            },
        )

        // Rejected candidates leave line untouched.
        for (rejected in listOf(null, candidate(text = ""), candidate(probability = 0.64f))) {
            val line = line().apply { direction = "v" }
            val originalQuad = line.quad
            val originalBits = quadBits(originalQuad)
            val originalScoreBits = line.score.toRawBits()
            assertFalse(recoverSiblingDeoverlapOcr(line, false, 0.5f) { rejected })
            assertEquals("", line.text)
            assertEquals("v", line.direction)
            assertSame(originalQuad, line.quad)
            assertEquals(originalBits, quadBits(line.quad))
            assertEquals(originalScoreBits, line.score.toRawBits())
        }

        // Accepted candidate commits text and direction without mutating line.quad.
        val target = line().apply { direction = "h" }
        val originalQuad = target.quad
        val originalBits = quadBits(originalQuad)
        assertTrue(
            recoverSiblingDeoverlapOcr(target, false, 0.5f) {
                candidate(text = "かきく", direction = "v", probability = 0.88f)
            },
        )
        assertEquals("かきく", target.text)
        assertEquals("v", target.direction)
        assertSame(originalQuad, target.quad)
        assertEquals(originalBits, quadBits(target.quad))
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
                recoverSiblingDeoverlapOcr(line, false, 0.5f) { throw failure }
                fail("Failures must propagate unmodified")
            } catch (caught: Throwable) {
                assertSame(failure, caught)
            }
            assertEquals("", line.text)
            assertEquals("v", line.direction)
        }

        val line = line().apply { direction = "v" }
        val job = async {
            recoverSiblingDeoverlapOcr(line, false, 0.5f) {
                currentCoroutineContext().cancel()
                candidate(text = "あいう", direction = "v", probability = 0.99f)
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
    fun ocrReflectionInvariantsRemainNonOverloadedWithSiblingRecovery() {
        val methodsByName = Ocr::class.java.declaredMethods.groupBy { it.name }
        for (name in listOf(
            "pickParam",
            "expandQuad",
            "sortPnts",
            "transformedRegion",
            "unsharp",
            "stripToChwWithMargin",
            "infer",
            "recoverAxisAwareLine",
            "recoverOrthogonalLine",
            "recoverSiblingDeoverlapLine",
            "recoverInvertedLine",
        )) {
            val matches = methodsByName[name].orEmpty()
            assertEquals("Ocr.$name must not be overloaded", 1, matches.size)
        }
        val publicThreeArg = Ocr::class.java.getConstructor(
            String::class.java,
            List::class.java,
            OcrConfig::class.java,
        )
        assertNotNull(publicThreeArg)
        val diagFourArg = Ocr::class.java.getDeclaredConstructor(
            String::class.java,
            List::class.java,
            OcrConfig::class.java,
            OcrSelectionDiagnostics::class.java,
        )
        assertNotNull(diagFourArg)
    }

    private fun candidate(
        text: String = "あいう",
        direction: String = "v",
        probability: Float = 0.85f,
    ) = OcrSiblingDeoverlapCandidate(
        text = text,
        direction = direction,
        probability = probability,
        sourceQuad = listOf(Pt(100f, 100f), Pt(140f, 100f), Pt(140f, 200f), Pt(100f, 200f)),
    )

    private fun line() = TextLine(listOf(Pt(100f, 100f), Pt(140f, 100f), Pt(140f, 200f), Pt(100f, 200f)), 0.9f)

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
