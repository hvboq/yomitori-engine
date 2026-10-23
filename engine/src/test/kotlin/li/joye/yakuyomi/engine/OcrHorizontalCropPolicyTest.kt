package li.joye.yakuyomi.engine

import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

@OptIn(InternalEngineApi::class)
class OcrHorizontalCropPolicyTest {
    @Test fun productionDefaultsKeepUniform4Guarded32AndTheExistingOcrConfiguration() {
        val baseline = OcrConfig()
        assertEquals(HorizontalOcrCropPolicy.UNIFORM, baseline.horizontalCropPolicy)
        assertEquals(baseline, EngineConfig().ocr)
        assertEquals(4, baseline.stripPad)
        assertEquals(HorizontalOcrContextPolicy.GUARDED_32, baseline.horizontalContextPolicy)
        assertEquals(48, baseline.textHeight)
        assertTrue(baseline.useBicubic && baseline.ocrUnsharp)
        val diagnostic = baseline.copy(horizontalCropPolicy = HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC)
        assertEquals(baseline, diagnostic.copy(horizontalCropPolicy = HorizontalOcrCropPolicy.UNIFORM))
    }

    @Test fun uniformReturnsTheExactLegacyPointsAndOrderWithoutCallingDirection() {
        for (source in listOf(
            rectangle(100f, 100f, 80f, 20f, 0.0),
            rectangle(100f, 100f, 80f, 20f, 0.4),
            rectangle(4f, 5f, 18f, 8f, -0.3),
            rectangle(100f, 100f, 20f, 80f, 0.0),
        )) {
            val original = source.toList()
            val legacy = legacy(source, 4, 200, 200)
            val bits = legacy.flatMap { listOf(it.x.toRawBits(), it.y.toRawBits()) }
            val selected = select(source, legacy, policy = HorizontalOcrCropPolicy.UNIFORM) {
                fail("Uniform must preserve the old path without a direction callback")
                it to false
            }
            assertSame(legacy, selected)
            assertEquals(bits, selected.flatMap { listOf(it.x.toRawBits(), it.y.toRawBits()) })
            assertEquals(original, source)
        }
    }

    @Test fun axisAlignedDiagnosticUsesReading4AndOrthogonal2FromTheOriginalRectangle() {
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val legacy = legacy(source, 4, 200, 200)
        var directionCalls = 0
        val actual = select(source, legacy) {
            directionCalls++
            orderAlong(it, 0.0) to false
        }
        assertProjectedDimensions(actual, 0.0, 88f, 24f)
        assertProjectedDimensions(legacy, 0.0, 88f, 28f)
        assertEquals(2, directionCalls)
        assertNotEquals(legacy, actual)
        assertEquals(rectangle(100f, 100f, 80f, 20f, 0.0), source)
    }

    @Test fun rotatedLocalAxesStayCorrectAcrossMinAreaRectAxisSwapsAndSourcePointPermutations() {
        for (angle in listOf(-0.5, -0.2, 0.2, 0.5)) {
            val source = rectangle(100f, 100f, 80f, 20f, angle)
            for (quad in listOf(source, source.reversed(), listOf(source[2], source[0], source[3], source[1]))) {
                val original = quad.toList()
                val legacy = legacy(quad, 4, 200, 200)
                val actual = select(quad, legacy) { orderAlong(it, angle) to false }
                assertProjectedDimensions(actual, angle, 88f, 24f)
                assertEquals(original, quad)
            }
        }
    }

    @Test fun legacyVerticalClassificationKeepsItsExactGeometryWithoutClassifyingACandidate() {
        // The callback classifies the expanded/clamped legacy crop, even if the source looks wide.
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val legacy = legacy(source, 4, 200, 200)
        var calls = 0
        assertSame(legacy, select(source, legacy) { calls++; it to true })
        assertEquals(1, calls)
    }

    @Test fun changedCandidateDirectionFallsBackToTheWholeLegacyQuad() {
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val legacy = legacy(source, 4, 200, 200)
        var calls = 0
        val actual = select(source, legacy) {
            calls++
            orderAlong(it, 0.0) to (calls == 2)
        }
        assertSame(legacy, actual)
        assertEquals(2, calls)
    }

    @Test fun recoveryAndNon4ConfiguredPadsKeepLegacyEvenWhenTheAttemptPadIs4() {
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        for ((configuredPad, attemptPad) in listOf(0 to 4, -4 to 4, 8 to 4, 4 to 0, 4 to 8, 4 to 12)) {
            val legacy = legacy(source, attemptPad, 200, 200)
            val actual = select(source, legacy, configuredPad, attemptPad) {
                fail("Only configured4/attempt4 can enter diagnostic direction selection")
                it to false
            }
            assertSame(legacy, actual)
        }
    }

    @Test fun diagnosticClampsEachCornerToThePageWithoutMutatingTheSource() {
        val source = listOf(Pt(2f, 3f), Pt(9f, 3f), Pt(9f, 8f), Pt(2f, 8f))
        val original = source.toList()
        val legacy = legacy(source, 4, 20, 12)
        val actual = select(source, legacy, width = 20, height = 12) { orderAlong(it, 0.0) to false }
        assertEquals(listOf(Pt(0f, 1f), Pt(13f, 1f), Pt(13f, 10f), Pt(0f, 10f)), orderAlong(actual, 0.0))
        assertTrue(actual.all { it.x in 0f..19f && it.y in 0f..11f })
        assertEquals(original, source)
    }

    @Test fun degenerateNonfiniteOrAmbiguousSourceGeometryFallsBackWithoutChangingLegacy() {
        val legacy = rectangle(100f, 100f, 88f, 28f, 0.0)
        val sources = listOf(
            emptyList(),
            listOf(Pt(0f, 0f)),
            listOf(Pt(0f, 0f), Pt(1f, 0f), Pt(2f, 0f), Pt(3f, 0f)),
            listOf(Pt(0f, 0f), Pt(1f, 0f), Pt(1f, 1f), Pt(1f, 1f)),
            listOf(Pt(Float.NaN, 0f), Pt(1f, 0f), Pt(1f, 1f), Pt(0f, 1f)),
            listOf(Pt(Float.POSITIVE_INFINITY, 0f), Pt(1f, 0f), Pt(1f, 1f), Pt(0f, 1f)),
        )
        for (source in sources) {
            assertSame(legacy, select(source, legacy) { orderAlong(it, 0.0) to false })
        }
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val diagonalLegacy = rectangle(100f, 100f, 88f, 28f, Math.PI / 4)
        assertSame(diagonalLegacy, select(source, diagonalLegacy) { it to false })
    }

    @Test fun degenerateLegacyCropReturnsWithoutInvokingDirection() {
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val legacy = List(4) { Pt(0f, 0f) }
        assertSame(legacy, select(source, legacy) {
            fail("A degenerate legacy crop cannot supply a reading axis")
            it to false
        })
    }

    @Test fun candidateClippingDegeneracyKeepsTheUsableLegacyQuad() {
        val source = listOf(Pt(30f, -7f), Pt(130f, -7f), Pt(130f, -3f), Pt(30f, -3f))
        val legacy = legacy(source, 4, 200, 200)
        var calls = 0
        val actual = select(source, legacy) { calls++; orderAlong(it, 0.0) to false }
        assertSame(legacy, actual)
        assertEquals(1, calls)
        assertProjectedDimensions(legacy, 0.0, 108f, 1f)
    }

    @Test fun directionFailuresAndCancellationPropagateRatherThanSelectingUnverifiedGeometry() {
        val source = rectangle(100f, 100f, 80f, 20f, 0.0)
        val legacy = legacy(source, 4, 200, 200)
        for (failure in listOf(IllegalStateException("direction"), CancellationException("cancel crop"))) {
            for (failingCall in 1..2) {
                var calls = 0
                val actual = runCatching {
                    select(source, legacy) {
                        calls++
                        if (calls == failingCall) throw failure
                        orderAlong(it, 0.0) to false
                    }
                }.exceptionOrNull()
                assertSame(failure, actual)
                assertEquals(failingCall, calls)
            }
        }
    }

    private fun select(
        source: List<Pt>,
        legacy: List<Pt>,
        configuredPad: Int = 4,
        attemptPad: Int = 4,
        width: Int = 200,
        height: Int = 200,
        policy: HorizontalOcrCropPolicy = HorizontalOcrCropPolicy.X4_Y2_DIAGNOSTIC,
        order: (List<Pt>) -> Pair<List<Pt>, Boolean>,
    ) = selectHorizontalOcrCropQuad(source, legacy, configuredPad, attemptPad, width, height, policy, order)

    private fun legacy(source: List<Pt>, pad: Int, width: Int, height: Int): List<Pt> {
        val rect = Geometry.minAreaRect(source) ?: return source
        return rect.expand(pad.toFloat()).corners().map {
            Pt(it.x.coerceIn(0f, (width - 1).toFloat()), it.y.coerceIn(0f, (height - 1).toFloat()))
        }
    }

    private fun rectangle(cx: Float, cy: Float, width: Float, height: Float, angle: Double): List<Pt> {
        val ux = cos(angle).toFloat()
        val uy = sin(angle).toFloat()
        fun point(x: Float, y: Float) = Pt(cx + x * ux - y * uy, cy + x * uy + y * ux)
        return listOf(
            point(-width / 2f, -height / 2f), point(width / 2f, -height / 2f),
            point(width / 2f, height / 2f), point(-width / 2f, height / 2f),
        )
    }

    private fun orderAlong(quad: List<Pt>, angle: Double): List<Pt> {
        val ux = cos(angle).toFloat()
        val uy = sin(angle).toFloat()
        fun u(p: Pt) = p.x * ux + p.y * uy
        fun v(p: Pt) = -p.x * uy + p.y * ux
        val byU = quad.sortedBy(::u)
        val left = byU.take(2).sortedBy(::v)
        val right = byU.takeLast(2).sortedBy(::v)
        return listOf(left[0], right[0], right[1], left[1])
    }

    private fun assertProjectedDimensions(quad: List<Pt>, angle: Double, width: Float, height: Float) {
        val ux = cos(angle).toFloat()
        val uy = sin(angle).toFloat()
        val u = quad.map { it.x * ux + it.y * uy }
        val v = quad.map { -it.x * uy + it.y * ux }
        assertEquals(width, u.max() - u.min(), 0.001f)
        assertEquals(height, v.max() - v.min(), 0.001f)
    }
}
