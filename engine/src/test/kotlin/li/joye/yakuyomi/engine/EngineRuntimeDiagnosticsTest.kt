package li.joye.yakuyomi.engine

import android.graphics.Bitmap
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.lang.reflect.Modifier
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(EngineRuntimeDiagnosticsApi::class)
class EngineRuntimeDiagnosticsTest {
    @Test fun declaredConfigurationHasEveryNonTranslatorFieldAndKeepsExactFloatBits() {
        val minusZero = Float.fromBits(Int.MIN_VALUE)
        val nan = Float.fromBits(0x7fc01234)
        val config = EngineConfig(
            detector = DetectorConfig(
                minSide = minusZero, segThreshold = nan, dbnetInputSize = 987,
                detectUnsharp = true, dbBinThreshold = 0.25f, dbBoxThreshold = 0.6f, dbUnclipRatio = 1.75f,
            ),
            ocr = OcrConfig(minProb = minusZero, concurrency = 3, stripPad = 7),
            inpainter = InpainterConfig(maskDilate = nan, tileSize = 512, bboxPad = 29),
            render = RenderConfig(artStrokeRatio = minusZero, expandW = nan, fontScale = 1.125f),
        )
        val projected = config.configurationDiagnostics()
        assertEquals(Int.MIN_VALUE, projected.detector.minSideBits)
        assertEquals(0x7fc01234, projected.detector.segThresholdBits)
        assertEquals(Int.MIN_VALUE, projected.ocr.minProbBits)
        assertEquals(0x7fc01234, projected.inpainter.maskDilateBits)
        assertEquals(0x7fc01234, projected.render.expandWBits)
        assertEquals(1.125f.toRawBits(), projected.render.fontScaleBits)
        assertEquals(987, projected.detector.dbnetInputSize)
        assertEquals(3, projected.ocr.concurrency)
        assertEquals(29, projected.inpainter.bboxPad)
        assertConfigurationFields(DetectorConfig::class.java, DetectorConfigurationSnapshot::class.java)
        assertConfigurationFields(OcrConfig::class.java, OcrConfigurationSnapshot::class.java)
        assertConfigurationFields(InpainterConfig::class.java, InpainterConfigurationSnapshot::class.java)
        assertConfigurationFields(RenderConfig::class.java, RenderConfigurationSnapshot::class.java)
        assertEquals(setOf("detector", "ocr", "inpainter", "render"), fields(EngineConfigurationSnapshot::class.java).keys)
    }

    @Test fun translatorAndArbitraryMethodStringsCannotEnterTheAllowlist() {
        val marker = "private-marker-with-url-and-key"
        val config = EngineConfig(
            translator = TranslatorConfig(
                provider = marker, model = marker, apiBase = marker, toLangName = marker,
                fromLangName = marker, sampleSource = marker, sampleTarget = marker, filterText = marker,
            ),
            inpainter = InpainterConfig(method = marker),
            render = RenderConfig(colorMode = marker),
        )
        val snapshot = config.configurationDiagnostics()
        assertEquals(InpaintRuntimeMethod.OTHER, snapshot.inpainter.method)
        assertEquals(RenderRuntimeColorMode.OTHER, snapshot.render.colorMode)
        assertFalse(snapshot.toString().contains(marker))
        val allowedTypes = listOf(
            EngineRuntimeSnapshot::class.java, EngineConfigurationSnapshot::class.java,
            DetectorRuntimeSnapshot::class.java, DetectorConfigurationSnapshot::class.java,
            OcrRuntimeSnapshot::class.java, OcrConfigurationSnapshot::class.java,
            InpainterRuntimeSnapshot::class.java, InpainterConfigurationSnapshot::class.java,
            RenderConfigurationSnapshot::class.java, RuntimeNetSnapshot::class.java,
            RuntimeNetOptions::class.java,
        )
        for (type in allowedTypes) {
            assertFalse(type.name, fields(type).values.any {
                it == String::class.java || it == EngineConfig::class.java || it == TranslatorConfig::class.java
            })
        }
    }

    @Test fun knownRemovalAndColorModesAreMappedWithoutChangingCaseOrGuessing() {
        assertEquals(InpaintRuntimeMethod.BOXFILL, InpainterConfig(method = "boxfill").configurationDiagnostics().method)
        assertEquals(InpaintRuntimeMethod.AOT, InpainterConfig(method = "aot").configurationDiagnostics().method)
        assertEquals(InpaintRuntimeMethod.OTHER, InpainterConfig(method = "AOT").configurationDiagnostics().method)
        assertEquals(RenderRuntimeColorMode.AUTO, RenderConfig(colorMode = "auto").configurationDiagnostics().colorMode)
        assertEquals(RenderRuntimeColorMode.MONO, RenderConfig(colorMode = "mono").configurationDiagnostics().colorMode)
        assertEquals(RenderRuntimeColorMode.OTHER, RenderConfig(colorMode = "MONO").configurationDiagnostics().colorMode)
    }

    @Test fun unsupportedEngineAndRecognizerDoNoInferenceWarmupOrCloseDuringInspection() {
        var calls = 0
        val engine = object : TranslationEngine {
            override suspend fun translatePage(page: Bitmap): PageResult = error("not requested")
            override fun warmUp() { calls++ }
            override fun close() { calls++ }
        }
        val recognizer = object : OcrRecognizer {
            override suspend fun recognize(page: Bitmap, lines: List<TextLine>): Set<TextLine> = error("not requested")
            override fun warmUp() { calls++ }
            override fun close() { calls++ }
        }
        assertNull(engine.runtimeDiagnostics())
        assertNull(recognizer.runtimeDiagnosticsIfSupported())
        assertEquals(0, calls)
    }

    @Test fun supportedRecognizerUsesItsOwnSnapshotOnceWithoutDeclaredConfigurationSubstitution() {
        var inspected = 0
        val actual = OcrRuntimeSnapshot(
            OcrConfig(minProb = 0.625f, concurrency = 2).configurationDiagnostics(),
            OcrRuntimeVariant.BASE,
            requestedThreads = 4,
            alphabet = RuntimeAlphabetDigest.snapshot(listOf("", "a")),
            net = RuntimeNetSnapshot(RuntimeNetState.CLOSED, null),
        )
        val recognizer = object : OcrRecognizer, RuntimeInspectableOcr {
            override suspend fun recognize(page: Bitmap, lines: List<TextLine>): Set<TextLine> = error("not requested")
            override fun warmUp() = error("not requested")
            override fun close() = error("not requested")
            override fun runtimeDiagnostics(): OcrRuntimeSnapshot { inspected++; return actual }
        }
        assertSame(actual, recognizer.runtimeDiagnosticsIfSupported())
        assertEquals(1, inspected)
        assertNotEquals(OcrConfig().configurationDiagnostics(), actual.configuration)
    }

    @Test fun alphabetDigestMatchesIndependentStrictUtf8CanonicalBytesAndRetainsBlankEntries() {
        val dictionary = listOf("", "A", "\u0000", "あ", "한", "\uD83D\uDE03", "e\u0301")
        val result = RuntimeAlphabetDigest.snapshot(dictionary)
        assertEquals(OcrAlphabetState.AVAILABLE, result.state)
        assertEquals(dictionary.size, result.entryCount)
        assertEquals(dictionary.sumOf { it.toByteArray(Charsets.UTF_8).size }, result.utf8Bytes)
        assertEquals(canonicalHash(dictionary), result.sha256)
        assertFalse(result.toString().contains("あ"))
        assertTrue(result.sha256!!.matches(Regex("[0-9a-f]{64}")))
        assertEquals(canonicalHash(emptyList()), RuntimeAlphabetDigest.snapshot(emptyList()).sha256)
    }

    @Test fun alphabetCanonicalBoundariesDistinguishOrderSplitsAndEmptyEntries() {
        val values = listOf(listOf("ab", "c"), listOf("a", "bc"), listOf("c", "ab"), listOf("", "ab", "c"))
        assertEquals(values.size, values.map { RuntimeAlphabetDigest.snapshot(it).sha256 }.toSet().size)
    }

    @Test fun alphabetUtf8EncoderWorksAcrossChunkBoundariesIncludingSupplementaryCharacters() {
        val dictionary = listOf("x".repeat(4095) + "한\uD83D\uDE03", "あ".repeat(2700), "", "Z")
        assertEquals(canonicalHash(dictionary), RuntimeAlphabetDigest.snapshot(dictionary).sha256)
    }

    @Test fun alphabetEntryLimitIsCheckedBeforeReadingAnyEntry() {
        val dictionary = object : AbstractList<String>() {
            override val size = RuntimeAlphabetDigest.MAX_ENTRIES + 1
            override fun get(index: Int): String = error("Overflow input must never be read")
        }
        val overflow = RuntimeAlphabetDigest.snapshot(dictionary)
        assertEquals(OcrAlphabetState.LIMIT_EXCEEDED, overflow.state)
        assertNull(overflow.sha256)
        assertNull(overflow.utf8Bytes)
        val boundary = RuntimeAlphabetDigest.snapshot(List(RuntimeAlphabetDigest.MAX_ENTRIES) { "" })
        assertEquals(OcrAlphabetState.AVAILABLE, boundary.state)
        assertEquals(0, boundary.utf8Bytes)
    }

    @Test fun alphabetUtf8BudgetAcceptsTheBoundaryAndRejectsActualMultibyteOverflow() {
        val boundary = RuntimeAlphabetDigest.snapshot(listOf("a".repeat(RuntimeAlphabetDigest.MAX_UTF8_BYTES)))
        assertEquals(OcrAlphabetState.AVAILABLE, boundary.state)
        assertEquals(RuntimeAlphabetDigest.MAX_UTF8_BYTES, boundary.utf8Bytes)
        val overflow = RuntimeAlphabetDigest.snapshot(listOf("a".repeat(RuntimeAlphabetDigest.MAX_UTF8_BYTES - 1), "한"))
        assertEquals(OcrAlphabetState.LIMIT_EXCEEDED, overflow.state)
        assertNull(overflow.sha256)
        assertNull(overflow.utf8Bytes)
    }

    @Test fun malformedUtf16CannotBeReportedAsAValidUtf8DictionaryIdentity() {
        for (bad in listOf("\uD800", "\uDC00", "a\uD800x", "\uD83D\uDE03\uDC00")) {
            val result = RuntimeAlphabetDigest.snapshot(listOf("a", bad))
            assertEquals(OcrAlphabetState.INVALID_UNICODE, result.state)
            assertNull(result.sha256)
            assertNull(result.utf8Bytes)
        }
    }

    @Test fun alphabetDescriptorsRejectRawStringsAndUnavailableDigestClaims() {
        assertThrows(IllegalArgumentException::class.java) {
            OcrAlphabetSnapshot(OcrAlphabetState.AVAILABLE, 1, 5, "private-not-a-digest")
        }
        assertThrows(IllegalArgumentException::class.java) {
            OcrAlphabetSnapshot(OcrAlphabetState.LIMIT_EXCEEDED, 1, 0, "0".repeat(64))
        }
        assertThrows(IllegalArgumentException::class.java) {
            OcrAlphabetSnapshot(OcrAlphabetState.AVAILABLE, 1, RuntimeAlphabetDigest.MAX_UTF8_BYTES + 1, "0".repeat(64))
        }
    }

    private fun canonicalHash(dictionary: List<String>): String {
        val bytes = ByteArrayOutputStream()
        DataOutputStream(bytes).use { out ->
            out.writeInt(dictionary.size)
            dictionary.forEach {
                val utf8 = it.toByteArray(Charsets.UTF_8)
                out.writeInt(utf8.size)
                out.write(utf8)
            }
        }
        return MessageDigest.getInstance("SHA-256").digest(bytes.toByteArray())
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
    }

    private fun fields(type: Class<*>): Map<String, Class<*>> = type.declaredFields
        .filterNot { Modifier.isStatic(it.modifiers) || it.isSynthetic }
        .associate { it.name to it.type }

    private fun assertConfigurationFields(config: Class<*>, snapshot: Class<*>) {
        val expected = fields(config).map { (name, type) ->
            if (type == Float::class.javaPrimitiveType) name + "Bits" else name
        }.toSet()
        assertEquals(config.simpleName, expected, fields(snapshot).keys)
    }
}
