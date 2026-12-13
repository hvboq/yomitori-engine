package li.joye.yakuyomi.engine

import java.security.MessageDigest

/** No load-boundary file observation was performed by this API. */
enum class ModelFileIdentity { NOT_RECORDED }
enum class OcrRuntimeVariant { BASE, MIXED }
enum class InpaintRuntimeMethod { BOXFILL, AOT, OTHER }
enum class RenderRuntimeColorMode { AUTO, MONO, OTHER }
enum class OcrAlphabetState { AVAILABLE, LIMIT_EXCEEDED, INVALID_UNICODE }

data class OcrAlphabetSnapshot(
    val state: OcrAlphabetState,
    val entryCount: Int,
    /** Sum of strict UTF-8 entry bytes, excluding the canonical count/length prefixes. */
    val utf8Bytes: Int?,
    val sha256: String?,
) {
    init {
        require(entryCount >= 0) { "Invalid alphabet entry count" }
        if (state == OcrAlphabetState.AVAILABLE) {
            require(entryCount <= RuntimeAlphabetDigest.MAX_ENTRIES) { "Alphabet entry count exceeds bound" }
            require(utf8Bytes != null && utf8Bytes in 0..RuntimeAlphabetDigest.MAX_UTF8_BYTES) {
                "Invalid alphabet byte count"
            }
            require(sha256 != null && sha256.matches(Regex("[0-9a-f]{64}"))) { "Invalid alphabet digest" }
        } else {
            require(utf8Bytes == null && sha256 == null) { "Unavailable alphabet cannot claim a digest" }
        }
    }
}

data class OcrConfigurationSnapshot(
    val textHeight: Int,
    val minTextLength: Int,
    val ignoreBubble: Int,
    val minProbBits: Int,
    val stripPad: Int,
    val concurrent: Boolean,
    val concurrency: Int,
    val useBicubic: Boolean,
    val ocrUnsharp: Boolean,
    val ncnnFp16Storage: Boolean,
    val ncnnFp16Arith: Boolean,
    val ncnnMixed: Boolean,
    val horizontalContextPolicy: HorizontalOcrContextPolicy,
    val horizontalCropPolicy: HorizontalOcrCropPolicy,
)

data class InpainterConfigurationSnapshot(
    val method: InpaintRuntimeMethod,
    val tileSize: Int,
    val maskDilateBits: Int,
    val bboxPad: Int,
)

data class RenderConfigurationSnapshot(
    val orientation: TextOrientation,
    val fontBorder: Boolean,
    val artStrokeRatioBits: Int,
    val fontSizeMax: Int,
    val fontSizeMin: Int,
    val expandWBits: Int,
    val expandHBits: Int,
    val colTrim: Int,
    val rowTrim: Int,
    val fontScaleBits: Int,
    val colorMode: RenderRuntimeColorMode,
    val bgDark: Int,
    val tateChuYoko: Boolean,
)

data class EngineConfigurationSnapshot(
    val detector: DetectorConfigurationSnapshot,
    val ocr: OcrConfigurationSnapshot,
    val inpainter: InpainterConfigurationSnapshot,
    val render: RenderConfigurationSnapshot,
)

data class OcrRuntimeSnapshot(
    val configuration: OcrConfigurationSnapshot,
    val variant: OcrRuntimeVariant,
    val requestedThreads: Int,
    val alphabet: OcrAlphabetSnapshot,
    val net: RuntimeNetSnapshot,
)

data class InpainterRuntimeSnapshot(
    val configuration: InpainterConfigurationSnapshot,
    val requestedThreads: Int,
    val net: RuntimeNetSnapshot,
)

/** Current component observations, never a reconstruction of a past page's settings/model bytes. */
data class EngineRuntimeSnapshot(
    val detector: DetectorRuntimeSnapshot,
    /** Null is an unsupported replacement OcrRecognizer, never assumed to match Pipeline.cfg.ocr. */
    val ocr: OcrRuntimeSnapshot?,
    val inpainter: InpainterRuntimeSnapshot,
    val render: RenderConfigurationSnapshot,
    val translatorPresent: Boolean,
    val modelFileIdentity: ModelFileIdentity = ModelFileIdentity.NOT_RECORDED,
)

/** Optional inspection capability. Arbitrary OcrRecognizer implementations remain UNKNOWN. */
interface RuntimeInspectableOcr {
    @EngineRuntimeDiagnosticsApi
    fun runtimeDiagnostics(): OcrRuntimeSnapshot
}

@EngineRuntimeDiagnosticsApi
internal fun OcrRecognizer.runtimeDiagnosticsIfSupported(): OcrRuntimeSnapshot? =
    (this as? RuntimeInspectableOcr)?.runtimeDiagnostics()

/** Declared configuration only; a manually assembled Pipeline may own differently configured components. */
@EngineRuntimeDiagnosticsApi
fun EngineConfig.configurationDiagnostics(): EngineConfigurationSnapshot = EngineConfigurationSnapshot(
    detector.configurationDiagnostics(),
    ocr.configurationDiagnostics(),
    inpainter.configurationDiagnostics(),
    render.configurationDiagnostics(),
)

@EngineRuntimeDiagnosticsApi
fun OcrConfig.configurationDiagnostics(): OcrConfigurationSnapshot = OcrConfigurationSnapshot(
    textHeight = textHeight,
    minTextLength = minTextLength,
    ignoreBubble = ignoreBubble,
    minProbBits = minProb.toRawBits(),
    stripPad = stripPad,
    concurrent = concurrent,
    concurrency = concurrency,
    useBicubic = useBicubic,
    ocrUnsharp = ocrUnsharp,
    ncnnFp16Storage = ncnnFp16Storage,
    ncnnFp16Arith = ncnnFp16Arith,
    ncnnMixed = ncnnMixed,
    horizontalContextPolicy = horizontalContextPolicy,
    horizontalCropPolicy = horizontalCropPolicy,
)

@EngineRuntimeDiagnosticsApi
fun InpainterConfig.configurationDiagnostics(): InpainterConfigurationSnapshot = InpainterConfigurationSnapshot(
    method = when (method) {
        "boxfill" -> InpaintRuntimeMethod.BOXFILL
        "aot" -> InpaintRuntimeMethod.AOT
        else -> InpaintRuntimeMethod.OTHER
    },
    tileSize = tileSize,
    maskDilateBits = maskDilate.toRawBits(),
    bboxPad = bboxPad,
)

@EngineRuntimeDiagnosticsApi
fun RenderConfig.configurationDiagnostics(): RenderConfigurationSnapshot = RenderConfigurationSnapshot(
    orientation = orientation,
    fontBorder = fontBorder,
    artStrokeRatioBits = artStrokeRatio.toRawBits(),
    fontSizeMax = fontSizeMax,
    fontSizeMin = fontSizeMin,
    expandWBits = expandW.toRawBits(),
    expandHBits = expandH.toRawBits(),
    colTrim = colTrim,
    rowTrim = rowTrim,
    fontScaleBits = fontScale.toRawBits(),
    colorMode = when (colorMode) {
        "auto" -> RenderRuntimeColorMode.AUTO
        "mono" -> RenderRuntimeColorMode.MONO
        else -> RenderRuntimeColorMode.OTHER
    },
    bgDark = bgDark,
    tateChuYoko = tateChuYoko,
)

/**
 * Bounded snapshot of the actual CTC dictionary. Canonical bytes are BE32 entryCount, then each
 * BE32 strict UTF-8 byte length followed by those UTF-8 bytes. Order and empty entries are retained.
 * This is not the encoded dictionary file hash. No body, raw Unicode entry or path is returned.
 */
internal object RuntimeAlphabetDigest {
    const val MAX_ENTRIES = 100_000
    const val MAX_UTF8_BYTES = 8 * 1024 * 1024

    fun snapshot(dictionary: List<String>): OcrAlphabetSnapshot {
        val count = dictionary.size
        if (count !in 0..MAX_ENTRIES) return unavailable(OcrAlphabetState.LIMIT_EXCEEDED, count)
        // The engine owner must exclude mutation/inference while capturing. String values are immutable.
        val entries = ArrayList<String>(count)
        repeat(count) { entries.add(dictionary[it]) }
        val lengths = IntArray(count)
        var total = 0
        for (index in entries.indices) {
            val length = strictUtf8Length(entries[index], MAX_UTF8_BYTES - total)
            if (length == INVALID_UNICODE) return unavailable(OcrAlphabetState.INVALID_UNICODE, count)
            if (length < 0) return unavailable(OcrAlphabetState.LIMIT_EXCEEDED, count)
            lengths[index] = length
            total += length
        }
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(4096)
        val prefix = ByteArray(4)
        try {
            fun number(value: Int) {
                prefix[0] = (value ushr 24).toByte()
                prefix[1] = (value ushr 16).toByte()
                prefix[2] = (value ushr 8).toByte()
                prefix[3] = value.toByte()
                digest.update(prefix)
            }
            number(count)
            for (index in entries.indices) {
                number(lengths[index])
                var used = 0
                fun byte(value: Int) {
                    buffer[used++] = value.toByte()
                    if (used == buffer.size) {
                        digest.update(buffer)
                        used = 0
                    }
                }
                val entry = entries[index]
                var offset = 0
                while (offset < entry.length) {
                    val char = entry[offset++].code
                    when {
                        char < 0x80 -> byte(char)
                        char < 0x800 -> {
                            byte(0xc0 or (char ushr 6))
                            byte(0x80 or (char and 0x3f))
                        }
                        char in 0xd800..0xdbff -> {
                            val low = entry[offset++].code
                            val codePoint = 0x10000 + ((char - 0xd800) shl 10) + (low - 0xdc00)
                            byte(0xf0 or (codePoint ushr 18))
                            byte(0x80 or ((codePoint ushr 12) and 0x3f))
                            byte(0x80 or ((codePoint ushr 6) and 0x3f))
                            byte(0x80 or (codePoint and 0x3f))
                        }
                        else -> {
                            byte(0xe0 or (char ushr 12))
                            byte(0x80 or ((char ushr 6) and 0x3f))
                            byte(0x80 or (char and 0x3f))
                        }
                    }
                }
                if (used > 0) digest.update(buffer, 0, used)
            }
            val hash = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
            return OcrAlphabetSnapshot(OcrAlphabetState.AVAILABLE, count, total, hash)
        } finally {
            buffer.fill(0)
            prefix.fill(0)
        }
    }

    private fun unavailable(state: OcrAlphabetState, count: Int) = OcrAlphabetSnapshot(state, count, null, null)

    private fun strictUtf8Length(value: String, remaining: Int): Int {
        // Every valid UTF-16 code unit contributes at least one UTF-8 byte (a pair contributes four).
        if (value.length > remaining) return TOO_LARGE
        var total = 0
        var offset = 0
        while (offset < value.length) {
            val char = value[offset++].code
            val bytes = when {
                char < 0x80 -> 1
                char < 0x800 -> 2
                char in 0xd800..0xdbff -> {
                    if (offset >= value.length || value[offset++].code !in 0xdc00..0xdfff) return INVALID_UNICODE
                    4
                }
                char in 0xdc00..0xdfff -> return INVALID_UNICODE
                else -> 3
            }
            if (bytes > remaining - total) return TOO_LARGE
            total += bytes
        }
        return total
    }

    private const val TOO_LARGE = -1
    private const val INVALID_UNICODE = -2
}
