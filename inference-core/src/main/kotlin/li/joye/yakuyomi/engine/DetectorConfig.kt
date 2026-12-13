package li.joye.yakuyomi.engine

/**
 * 偵測參數（DBNet）。`EngineConfig.detector`（:engine）與夜讀（:nightread-android 的 NightReadRenderer 經 [Detector]）共用，
 * 所以放在推論核心；其餘翻譯參數（OCR／翻譯／去字／排版）在 :engine 的 Config.kt。
 */
data class DetectorConfig(
    val minSide: Float = 3f,
    // seg 文字筆畫遮罩二值門檻（去字備援／夜讀遮罩用）。
    val segThreshold: Float = 0.12f,
    // ── Aidoku V2 PP-OCRv6-Manga-Det（manga_det_v03，stride-32 動態畫布，預設上限 1120px）──
    val dbnetInputSize: Int = 1120,
    val detectUnsharp: Boolean = false,
    val dbBinThreshold: Float = 0.85f,
    val dbBoxThreshold: Float = 0.25f,
    val dbUnclipRatio: Float = 1.4f,
)
