package li.joye.yakuyomi.engine

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.file.Files

/** ModelSet.resolve: verifies all 5 required Aidoku V2 NCNN translation models + optional ngram & NightRead charseg. */
class ModelSetTest {

    private fun fullAidokuV2Files(
        ocrEntries: List<Pair<String, String>> = listOf(
            "manga_rec_v03.ncnn.param" to "/m/rec.param",
            "manga_rec_v03.ncnn.bin" to "/m/rec.bin",
        ),
    ): List<Pair<String, String>> = listOf(
        "koharu_rfdetr_648.ncnn.param" to "/m/layout.param",
        "koharu_rfdetr_648.ncnn.bin" to "/m/layout.bin",
        "manga_det_v03.ncnn.param" to "/m/det.param",
        "manga_det_v03.ncnn.bin" to "/m/det.bin",
        "mask_unet_s6.ncnn.param" to "/m/mask.param",
        "mask_unet_s6.ncnn.bin" to "/m/mask.bin",
        "aot_1024.ncnn.param" to "/m/aot.param",
        "aot_1024.ncnn.bin" to "/m/aot.bin",
        "manga_ngram_v03.bin" to "/m/manga_ngram_v03.bin",
    ) + ocrEntries

    @Test fun resolvesAllFiveAidokuV2ModelsAndOptionalNgram() {
        val m = ModelSet.resolve(fullAidokuV2Files())!!
        assertEquals("/m/layout.param", m.layoutNcnn)
        assertEquals("/m/det.param", m.detectorNcnn)
        assertEquals("/m/rec.param", m.ocr)
        assertEquals("/m/mask.param", m.maskUnetNcnn)
        assertEquals("/m/aot.param", m.aotInpainterNcnn)
        assertEquals("/m/manga_ngram_v03.bin", m.ngramBin)
    }

    @Test fun prefersBaseOverMixedForMangaRec() {
        val m = ModelSet.resolve(
            fullAidokuV2Files(
                ocrEntries = listOf(
                    "manga_rec_v03_mixed.ncnn.param" to "/m/rec_mixed.param",
                    "manga_rec_v03.ncnn.param" to "/m/rec.param",
                    "manga_rec_v03.ncnn.bin" to "/m/rec.bin",
                ),
            ),
        )!!
        assertEquals("/m/rec.param", m.ocr)
    }

    @Test fun acceptsMixedOnlyForMangaRec() {
        val m = ModelSet.resolve(
            fullAidokuV2Files(
                ocrEntries = listOf(
                    "manga_rec_v03_mixed.ncnn.param" to "/m/rec_mixed.param",
                ),
            ),
        )!!
        assertEquals("/m/rec_mixed.param", m.ocr)
    }

    @Test fun rejectsLegacyV5ThreeModelSetUntilUpdatedToFiveModels() {
        assertNull(
            ModelSet.resolve(
                listOf(
                    "dbnet_detect.ncnn.param" to "/m/det.param",
                    "ocr_48px_ctc.ncnn.param" to "/m/ocr.param",
                    "mit_aot_fixed512.ncnn.param" to "/m/aot.param",
                ),
            ),
        )
    }

    @Test fun interruptedBinPublicationLeavesNoSelectableOcrVariant() = runBlocking {
        val root = Files.createTempDirectory("resolve-ocr-family").toFile()
        try {
            val base = "manga_rec_v03.ncnn.param"
            val bin = "manga_rec_v03.ncnn.bin"
            val stage = root.resolve(".yakuyomi-update-$base").apply { mkdir() }
            val models = listOf(base, "manga_rec_v03_mixed.ncnn.param", bin).map { name ->
                root.resolve(name).writeText("A")
                val next = stage.resolve(name).apply { writeText("B") }
                RemoteModel("ocr", name, "https://models.example/$name", next.length(), ModelDownloader.sha256(next))
            }
            root.resolve("koharu_rfdetr_648.ncnn.param").createNewFile()
            root.resolve("manga_det_v03.ncnn.param").createNewFile()
            root.resolve("mask_unet_s6.ncnn.param").createNewFile()
            root.resolve("aot_1024.ncnn.param").createNewFile()
            fun resolve() = ModelSet.resolve(root.listFiles()!!.filter { it.isFile }.map { it.name to it.path })
            assertEquals(root.resolve(base).path, resolve()?.ocr)
            val stop = IllegalStateException("bin published")
            try {
                ModelDownloader.ensure(models, root, { if (it.name == bin) throw stop }, {})
                org.junit.Assert.fail("Expected interruption")
            } catch (actual: IllegalStateException) {
                org.junit.Assert.assertTrue(generateSequence<Throwable>(actual) { it.cause }.any { it === stop })
            }
            assertEquals("B", root.resolve(bin).readText())
            assertNull(resolve())
            ModelDownloader.ensure(models, root)
            assertEquals(root.resolve(base).path, resolve()?.ocr)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test fun caseInsensitive() {
        val m = ModelSet.resolve(
            listOf(
                "KOHARU_RFDETR_648.NCNN.PARAM" to "l",
                "MANGA_DET_V03.NCNN.PARAM" to "d",
                "MANGA_REC_V03.NCNN.Param" to "o",
                "MASK_UNET_S6.NCNN.param" to "m",
                "AOT_1024.NCNN.param" to "a",
            ),
        )!!
        assertEquals("l", m.layoutNcnn)
        assertEquals("d", m.detectorNcnn)
        assertEquals("o", m.ocr)
        assertEquals("m", m.maskUnetNcnn)
        assertEquals("a", m.aotInpainterNcnn)
    }

    @Test fun nullWhenAnyOfTheFiveRequiredModelsIsMissing() {
        val five = listOf(
            "koharu_rfdetr_648.ncnn.param" to "l",
            "manga_det_v03.ncnn.param" to "d",
            "manga_rec_v03.ncnn.param" to "o",
            "mask_unet_s6.ncnn.param" to "m",
            "aot_1024.ncnn.param" to "a",
        )
        for (dropIdx in five.indices) {
            val incomplete = five.filterIndexed { idx, _ -> idx != dropIdx }
            assertNull("Expected null when dropping index $dropIdx", ModelSet.resolve(incomplete))
        }
        assertNull(ModelSet.resolve(emptyList()))
    }

    @Test fun onnxOrBinOnlyNotAccepted() {
        val four = listOf(
            "koharu_rfdetr_648.ncnn.param" to "l",
            "manga_det_v03.ncnn.param" to "d",
            "mask_unet_s6.ncnn.param" to "m",
            "aot_1024.ncnn.param" to "a",
        )
        assertNull(ModelSet.resolve(four + ("manga_rec_v03.onnx" to "o")))
        assertNull(ModelSet.resolve(four + ("manga_rec_v03.ncnn.bin" to "o")))
    }

    @Test fun resolvesOptionalCharSegWithoutAffectingReadiness() {
        val base = listOf(
            "koharu_rfdetr_648.ncnn.param" to "/m/layout.param",
            "manga_det_v03.ncnn.param" to "/m/det.param",
            "manga_rec_v03.ncnn.param" to "/m/rec.param",
            "mask_unet_s6.ncnn.param" to "/m/mask.param",
            "aot_1024.ncnn.param" to "/m/aot.param",
        )
        val none = ModelSet.resolve(base)!!
        assertNull(none.charSegYoloNcnn)
        assertNull(none.charSegCsegNcnn)
        assertNull(none.ngramBin)

        val both = ModelSet.resolve(
            base + listOf(
                "manga_seg_s.ncnn.param" to "/m/yolo.param",
                "manga_seg_s.ncnn.bin" to "/m/yolo.bin",
                "cartoonseg.ncnn.param" to "/m/cseg.param",
                "cartoonseg.ncnn.bin" to "/m/cseg.bin",
            ),
        )!!
        assertEquals("/m/yolo.param", both.charSegYoloNcnn)
        assertEquals("/m/cseg.param", both.charSegCsegNcnn)
    }

    @Test fun charSegKeysDoNotCollideWithFiveTranslationRoles() {
        assertNull(ModelSet.resolve(listOf("manga_seg_s.ncnn.param" to "y", "cartoonseg.ncnn.param" to "c")))
        val m = ModelSet.resolve(
            listOf(
                "koharu_rfdetr_648.ncnn.param" to "l",
                "manga_det_v03.ncnn.param" to "d",
                "manga_rec_v03_mixed.ncnn.param" to "o",
                "mask_unet_s6.ncnn.param" to "m",
                "aot_1024.ncnn.param" to "a",
            ),
        )!!
        assertNull(m.charSegYoloNcnn)
        assertNull(m.charSegCsegNcnn)
    }

    @Test fun ignoresHiddenDotfiles() {
        val m = ModelSet.resolve(
            listOf(
                "._koharu_rfdetr_648.ncnn.param" to "/m/._layout.param",
                "._manga_det_v03.ncnn.param" to "/m/._det.param",
                "._manga_rec_v03.ncnn.param" to "/m/._rec.param",
                "._mask_unet_s6.ncnn.param" to "/m/._mask.param",
                "._aot_1024.ncnn.param" to "/m/._aot.param",
                "._manga_ngram_v03.bin" to "/m/._ngram.bin",
                "koharu_rfdetr_648.ncnn.param" to "/m/layout.param",
                "manga_det_v03.ncnn.param" to "/m/det.param",
                "manga_rec_v03.ncnn.param" to "/m/rec.param",
                "mask_unet_s6.ncnn.param" to "/m/mask.param",
                "aot_1024.ncnn.param" to "/m/aot.param",
            ),
        )!!
        assertEquals("/m/layout.param", m.layoutNcnn)
        assertEquals("/m/det.param", m.detectorNcnn)
        assertEquals("/m/rec.param", m.ocr)
        assertEquals("/m/mask.param", m.maskUnetNcnn)
        assertEquals("/m/aot.param", m.aotInpainterNcnn)
        assertNull(m.ngramBin)
    }
}
