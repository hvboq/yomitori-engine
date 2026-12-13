package li.joye.yakuyomi.engine

import java.util.Locale

/**
 * Local file paths for Yomitori's 5 Aidoku V2 NCNN translation models (all required for translation),
 * plus optional `manga_ngram_v03.bin` character language model and optional NightRead segmentation models:
 *
 * 1. [layoutNcnn]: S1 Koharu RF-DETR 648 (`koharu_rfdetr_648.ncnn.{param,bin}`)
 * 2. [detectorNcnn]: S2 PP-OCRv6-Manga text detector (`manga_det_v03.ncnn.{param,bin}`)
 * 3. [ocr]: S3 PP-OCRv6-Manga text recognizer (`manga_rec_v03.ncnn.param` / `manga_rec_v03_mixed.ncnn.param` + `.bin`)
 * 4. [maskUnetNcnn]: S6 6-channel glyph removal mask U-Net (`mask_unet_s6.ncnn.{param,bin}`)
 * 5. [aotInpainterNcnn]: S7 AOT-GAN 1024 whole-page inpainter (`aot_1024.ncnn.{param,bin}`)
 * - [ngramBin]: Optional S3 visually-gated 3-gram character LM (`manga_ngram_v03.bin`)
 * - [charSegYoloNcnn] / [charSegCsegNcnn]: Optional NightRead character segmentation models
 */
data class ModelSet(
    val ocr: String,
    val detectorNcnn: String? = null,
    val aotInpainterNcnn: String? = null,
    val layoutNcnn: String? = null,
    val maskUnetNcnn: String? = null,
    val ngramBin: String? = null,
    val charSegYoloNcnn: String? = null,
    val charSegCsegNcnn: String? = null,
) {
    companion object {
        /**
         * Resolves all 5 required Aidoku V2 NCNN `.param` models (and optional `manga_ngram_v03.bin` + NightRead
         * segmentation models) from `(fileName, localPath)` pairs. Returns `null` if any of the 5 translation
         * models (`layoutNcnn`, `detectorNcnn`, `ocr`, `maskUnetNcnn`, `aotInpainterNcnn`) is missing.
         */
        fun resolve(files: List<Pair<String, String>>): ModelSet? {
            fun matchesParam(name: String, vararg keys: String): Boolean {
                val n = name.lowercase(Locale.ROOT)
                return !n.startsWith(".") && n.endsWith(".param") && keys.any { n.contains(it) }
            }
            fun findParam(vararg keys: String): String? =
                files.firstOrNull { (name, _) -> matchesParam(name, *keys) }?.second

            val layoutNcnn = findParam("rfdetr", "layout") ?: return null
            val detNcnn = findParam("manga_det") ?: return null
            val ocrParams = files.filter { (name, _) -> matchesParam(name, "manga_rec") }
            val ocr = (
                ocrParams.firstOrNull { !it.first.lowercase(Locale.ROOT).contains("mixed") }
                    ?: ocrParams.firstOrNull()
                )?.second ?: return null
            val maskUnetNcnn = findParam("mask_unet") ?: return null
            val aotNcnn = files.firstOrNull { (name, _) ->
                val n = name.lowercase(Locale.ROOT)
                !n.startsWith(".") && n.endsWith(".param") &&
                    (n.contains("aot_1024") || (n.contains("aot") && !n.contains("mit_aot")))
            }?.second ?: return null

            val ngramBin = files.firstOrNull { (name, _) ->
                val n = name.lowercase(Locale.ROOT)
                !n.startsWith(".") && n.endsWith(".bin") && !n.endsWith(".ncnn.bin") && n.contains("ngram")
            }?.second

            return ModelSet(
                ocr = ocr,
                detectorNcnn = detNcnn,
                aotInpainterNcnn = aotNcnn,
                layoutNcnn = layoutNcnn,
                maskUnetNcnn = maskUnetNcnn,
                ngramBin = ngramBin,
                charSegYoloNcnn = findParam("manga_seg"),
                charSegCsegNcnn = findParam("cartoonseg"),
            )
        }
    }
}
