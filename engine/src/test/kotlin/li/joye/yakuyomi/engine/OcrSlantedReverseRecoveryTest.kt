package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class OcrSlantedReverseRecoveryTest {

    private fun rotatedRect(angleDeg: Double, length: Float = 240f, height: Float = 44f): List<Pt> {
        val rad = Math.toRadians(angleDeg)
        val ux = cos(rad).toFloat()
        val uy = sin(rad).toFloat()
        val vx = -uy
        val vy = ux
        val hw = length / 2f
        val hh = height / 2f
        val cx = 400f
        val cy = 400f
        return listOf(
            Pt(cx - hw * ux - hh * vx, cy - hw * uy - hh * vy),
            Pt(cx + hw * ux - hh * vx, cy + hw * uy - hh * vy),
            Pt(cx + hw * ux + hh * vx, cy + hw * uy + hh * vy),
            Pt(cx - hw * ux + hh * vx, cy - hw * uy + hh * vy),
        )
    }

    private fun sortVerticalOrdered(quad: List<Pt>): List<Pt> {
        val byY = quad.sortedBy { it.y }
        val first2 = listOf(byY[0], byY[1]).sortedBy { it.x }
        val last2 = listOf(byY[2], byY[3]).sortedBy { it.x }
        return listOf(first2[0], first2[1], last2[1], last2[0])
    }

    @Test fun geometryPredicateTargetsOnlySteeplySlantedDownwardLeftwardElongatedQuads() {
        // -51° and -47° horizontal captions are vertical-ordered with downward-leftward long axis.
        assertTrue(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(-51.0)), isVertical = true))
        assertTrue(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(-47.0)), isVertical = true))
        assertTrue(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(-60.0)), isVertical = true))

        // Horizontal-ordered boxes never trigger.
        assertFalse(isSlantedVerticalReverseCandidate(rotatedRect(-44.0), isVertical = false))
        assertFalse(isSlantedVerticalReverseCandidate(rotatedRect(0.0), isVertical = false))

        // Upright vertical (90°) and downward-rightward (+47° / +60°) never trigger.
        assertFalse(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(90.0)), isVertical = true))
        assertFalse(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(47.0)), isVertical = true))
        assertFalse(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(60.0)), isVertical = true))

        // Nearly vertical column (-80° horizontal = +10° CW from vertical, -dx/dy = tan(10°) < 0.5) skips.
        assertFalse(isSlantedVerticalReverseCandidate(sortVerticalOrdered(rotatedRect(-80.0)), isVertical = true))

        // Near-square boxes at -51° (longLen < 2 * shortLen) never trigger.
        assertFalse(
            isSlantedVerticalReverseCandidate(
                sortVerticalOrdered(rotatedRect(-51.0, length = 70f, height = 50f)),
                isVertical = true,
            ),
        )

        // Malformed / non-finite quads never trigger.
        assertFalse(isSlantedVerticalReverseCandidate(emptyList(), isVertical = true))
        assertFalse(
            isSlantedVerticalReverseCandidate(
                listOf(Pt(Float.NaN, 0f), Pt(10f, 0f), Pt(10f, 50f), Pt(0f, 50f)),
                isVertical = true,
            ),
        )
    }

    @Test fun recoversBlankAndReplacesLowerConfidenceMisreadWhilePreservingStrongUprightRead() = runBlocking {
        val quad = sortVerticalOrdered(rotatedRect(-51.0))

        // Blank original -> accepts valid reversed read.
        val blankLine = TextLine(quad, 0.9f).apply { direction = "v" }
        val recoveredBlank = recoverSlantedReversedOcr(
            line = blankLine,
            intentionallyKept = false,
            preexisting = false,
            originalProb = 0f,
            minProbability = 0.5f,
        ) {
            OcrSlantedReverseCandidate("広い道", "v", 0.98f, quad)
        }
        assertTrue(recoveredBlank)
        assertEquals("広い道", blankLine.text)

        // Upside-down misread with lower confidence -> replaced by higher-confidence reversed read.
        val misreadLine = TextLine(quad, 0.9f).apply {
            direction = "v"
            text = "ロ一"
        }
        val replaced = recoverSlantedReversedOcr(
            line = misreadLine,
            intentionallyKept = false,
            preexisting = false,
            originalProb = 0.62f,
            minProbability = 0.5f,
        ) {
            OcrSlantedReverseCandidate("秋の空", "v", 0.97f, quad)
        }
        assertTrue(replaced)
        assertEquals("秋の空", misreadLine.text)

        // Strong upright vertical column -> reversed read with equal/lower confidence is rejected.
        val uprightLine = TextLine(quad, 0.9f).apply {
            direction = "v"
            text = "小さな橋"
        }
        val keptUpright = recoverSlantedReversedOcr(
            line = uprightLine,
            intentionallyKept = false,
            preexisting = false,
            originalProb = 0.96f,
            minProbability = 0.5f,
        ) {
            OcrSlantedReverseCandidate("誤読", "v", 0.96f, quad)
        }
        assertFalse(keptUpright)
        assertEquals("小さな橋", uprightLine.text)
    }

    @Test fun skipsIntentionallyKeptAndPreexistingLinesAndPropagatesCancellation() = runBlocking {
        val quad = sortVerticalOrdered(rotatedRect(-51.0))
        var calls = 0

        val ignoredLine = TextLine(quad, 0.9f).apply { direction = "v" }
        assertFalse(
            recoverSlantedReversedOcr(ignoredLine, intentionallyKept = true, preexisting = false, 0f, 0.5f) {
                calls++
                OcrSlantedReverseCandidate("広い道", "v", 0.99f, quad)
            },
        )

        val preexistingLine = TextLine(quad, 0.9f).apply {
            direction = "v"
            text = "既読"
        }
        assertFalse(
            recoverSlantedReversedOcr(preexistingLine, intentionallyKept = false, preexisting = true, 0f, 0.5f) {
                calls++
                OcrSlantedReverseCandidate("上書き", "v", 0.99f, quad)
            },
        )
        assertEquals(0, calls)
        assertEquals("既読", preexistingLine.text)

        try {
            recoverSlantedReversedOcr(TextLine(quad, 0.9f), false, false, 0f, 0.5f) {
                throw CancellationException("cancelled")
            }
            fail("Expected cancellation to propagate")
        } catch (_: CancellationException) {
            // Expected.
        }
    }
}
