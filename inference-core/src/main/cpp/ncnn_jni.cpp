// Yakuyomi 引擎的 NCNN 推論橋（去字 + 偵測 + 人物分割 + OCR）。handle-based：模型 createNet 載一次、
// pipeline 每頁復用同一 ncnn::Net（不像 sandbox benchmark 每次重載）。
#include <jni.h>
#include <android/log.h>
#include <cmath>
#include <cstring>
#include <limits>
#include "allocator.h"
#include "net.h"
#include "cpu.h"
#include "layer.h"
#include "layer_type.h"

#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "yakuyomi_ncnn", __VA_ARGS__)

// Net's default local pools retain the high-water marks of every page/strip until model teardown.
// Reuse allocations within one forward, then release them. Each concurrent OCR call owns its pools.
// Declare this BEFORE every Mat/Extractor so their references die before the allocators.
struct ForwardPools {
    ncnn::PoolAllocator blobs;
    ncnn::PoolAllocator workspace;
    ForwardPools() {
        blobs.set_size_compare_ratio(0.f);
        workspace.set_size_compare_ratio(0.f);
    }
    void configure(ncnn::Extractor& extractor) {
        extractor.set_blob_allocator(&blobs);
        extractor.set_workspace_allocator(&workspace);
    }
};

// 載 .param/.bin 進 net；失敗 delete 並回 0。
static jlong loadNet(JNIEnv* env, ncnn::Net* net, jstring paramPath, jstring binPath) {
    const char* pp = env->GetStringUTFChars(paramPath, nullptr);
    const char* bp = env->GetStringUTFChars(binPath, nullptr);
    int r1 = net->load_param(pp);
    int r2 = net->load_model(bp);
    env->ReleaseStringUTFChars(paramPath, pp);
    env->ReleaseStringUTFChars(binPath, bp);
    if (r1 != 0 || r2 != 0) {
        LOGW("ncnn load fail param=%d model=%d", r1, r2);
        delete net;
        return 0;
    }
    return (jlong) net;
}

// 載入 pnnx 轉出的 .param/.bin，回 native handle（ncnn::Net*，純 CPU、ncnn 預設選項）；0=失敗。
// （GPU/Vulkan 已移除：NCNN Vulkan 實測算不對 AOT-GAN，見 memory ncnn-vulkan-fp16。）
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath) {
    ncnn::Net* net = new ncnn::Net();
    net->opt.use_local_pool_allocator = false;
    return loadNet(env, net, paramPath, binPath);
}

// createNet 加選項：numThreads（>0 才設；OCR 逐條並發時設 1——SimpleOMP 對 num_threads==1 的 parallel region 走 inline、
// 不碰共用 task queue，多條 strip 才能同時 forward 而不必進 Kotlin 端的 ncnnLock）；fp16Storage／fp16Arith 分開關：
// storage 關＝權重載入時轉 fp32、中間值 fp32；arith 關＝不用 fp16 指令算（ncnn 的 fp16s 路徑：存半精度、算單精度）。
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetExNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath, jint numThreads, jboolean fp16Storage, jboolean fp16Arith) {
    ncnn::Net* net = new ncnn::Net();
    net->opt.use_local_pool_allocator = false;
    if (numThreads > 0) net->opt.num_threads = numThreads;
    if (!fp16Storage) {
        net->opt.use_fp16_packed = false;
        net->opt.use_fp16_storage = false;
        net->opt.use_bf16_storage = false;
    }
    if (!fp16Arith) net->opt.use_fp16_arithmetic = false;
    return loadNet(env, net, paramPath, binPath);
}

// 建 SimpleOMP 常駐 worker 池：對一個 2 緒 ReLU 做一次 forward_inplace（arm 的 ReLU 迴圈帶 `omp parallel for
// num_threads(opt.num_threads)` → 一定進 __kmpc_fork_call → pthread_once 建池）。worker 繼承呼叫端執行緒的 nice／cgroup／名字，
// 所以 Kotlin 端只在一條剛設成 nice 0 的專用執行緒上呼叫（見 NcnnBackend.threadPoolReady）。回 0=OK。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_initThreadPoolNative(JNIEnv*, jobject) {
    ncnn::Layer* relu = ncnn::create_layer_cpu(ncnn::LayerType::ReLU);
    if (!relu) return -1;
    ncnn::Option opt;
    opt.num_threads = 2;
    ncnn::ParamDict pd;
    relu->load_param(pd);
    int rc = relu->create_pipeline(opt);
    if (rc == 0) {
        ncnn::Mat m(8, 8, 4);   // fp32、4 channel：走一般 fp32 路徑的 channel 迴圈
        m.fill(-1.f);
        rc = relu->forward_inplace(m, opt);
        relu->destroy_pipeline(opt);
    }
    delete relu;
    return rc;
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_releaseNet(JNIEnv*, jobject, jlong handle) {
    if (handle) delete (ncnn::Net*) handle;
}

// 這顆 CPU 有沒有 fp16 storage/arithmetic（arm82 asimdhp）。ncnn 的 fp16 路徑（convert_layout、各 arm 層的
// support_fp16_storage）全看這個；OCR 的混合精度 param 裡的 Cast 層宣告「進來的是 fp16」，沒 asimdhp 的機器 blob 是 fp32、
// Cast 會靜默吐垃圾 → Kotlin 端據此退回原 param。
extern "C" JNIEXPORT jboolean JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_cpuSupportsFp16Native(JNIEnv*, jobject) {
#if __aarch64__
    return ncnn::cpu_support_arm_asimdhp() ? JNI_TRUE : JNI_FALSE;
#else
    return JNI_FALSE;
#endif
}

// DBNet 偵測（m-i-t default 偵測器）：in0[3,s,s] → out0=db[2,s,s]（raw logits，全解析度）+ out1=mask[1,s/2,s/2]（已 sigmoid，半解析度）。
// ★ out1 半/全解析度平台不定（x86 半、arm64 全）→ 動態讀 mat 的 .w/.h/.c 決定複製量，絕不寫死 s*s（否則越界）。
// 填 dbOut[2*s*s]（逐 channel db.w*db.h）+ maskOut[(s/2)*(s/2)]。回傳 mask.h（>0=OK，Kotlin 據此驗半解析度假設）。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_detectDbnetNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint inW, jint inH, jfloatArray dbOut, jfloatArray maskOut) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;

    ForwardPools pools;

    size_t area = (size_t) inW * inH;
    jfloat* in = env->GetFloatArrayElements(chw, nullptr);
    ncnn::Mat inMat(inW, inH, 3);   // 矩形（resize_aspect pad256）：繞開正方形 832-992 crash 帶
    for (int c = 0; c < 3; c++) {
        memcpy(inMat.channel(c), in + (size_t) c * area, sizeof(float) * area);
    }
    env->ReleaseFloatArrayElements(chw, in, JNI_ABORT);

    ncnn::Mat db, mask;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    ex.input("in0", inMat);
    ex.extract("out0", db);
    ex.extract("out1", mask);

    // ★ 防越界：db 緩衝＝2*inW*inH、mask 緩衝＝inW*inH（全解析上限，因 mask 半/全解析平台不定）。超出回負碼（變 exception 不 crash）。
    if ((size_t) db.c * db.w * db.h > 2 * area || (size_t) mask.w * mask.h > area) {
        return -(db.w * 1000 + mask.w);
    }
    // 空輸出（forward 出問題或 blob 名不符）也回報。
    if (db.w == 0 || mask.w == 0) return -1;

    // db：全解析度、2 channel（ch0=logits、ch1 threshold-map 不用；仍複製兩通道與緩衝對齊）。逐 channel 用 mat 實際 w*h。
    jfloat* od = env->GetFloatArrayElements(dbOut, nullptr);
    for (int c = 0; c < db.c && c < 2; c++) {
        memcpy(od + (size_t) c * db.w * db.h, db.channel(c), sizeof(float) * db.w * db.h);
    }
    env->ReleaseFloatArrayElements(dbOut, od, 0);

    // mask：半解析度、1 channel。用 mat 實際尺寸複製（絕不假設 s*s，否則越界）。
    jfloat* om = env->GetFloatArrayElements(maskOut, nullptr);
    memcpy(om, mask.channel(0), sizeof(float) * mask.w * mask.h);
    env->ReleaseFloatArrayElements(maskOut, om, 0);

    return mask.w * 10000 + mask.h; // 回實際 mask 尺寸（半/全解析平台不定，Kotlin 解 mw=rc/10000 mh=rc%10000）
}

// 去字 AOT：in0=img[3,s,s]（[-1,1] holes-zeroed）+ in1=mask[1,s,s] → out0[3,s,s]（[-1,1]）。填 outArr[3*s*s]。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_inpaintAotNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray img, jfloatArray mask, jint s, jfloatArray outArr) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    if (s <= 0) return -2;
    const size_t area = (size_t) s * s;
    if (area > (size_t) std::numeric_limits<jsize>::max() / 3 ||
        (size_t) env->GetArrayLength(img) != 3 * area ||
        (size_t) env->GetArrayLength(mask) != area ||
        (size_t) env->GetArrayLength(outArr) != 3 * area) return -2;

    ForwardPools pools;
    ncnn::Mat imgMat(s, s, 3);
    ncnn::Mat maskMat(s, s, 1);
    if (imgMat.empty() || maskMat.empty()) return -100;
    // Copy directly to the native tensors: GetFloatArrayElements may allocate another full copy.
    for (int c = 0; c < 3; c++) {
        env->GetFloatArrayRegion(img, (jsize) (c * area), (jsize) area, imgMat.channel(c));
        if (env->ExceptionCheck()) return -100;
    }
    env->GetFloatArrayRegion(mask, 0, (jsize) area, maskMat.channel(0));
    if (env->ExceptionCheck()) return -100;

    ncnn::Mat out;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    if (ex.input("in0", imgMat) != 0 || ex.input("in1", maskMat) != 0 || ex.extract("out0", out) != 0) return -3;
    if (out.dims != 3 || out.w != s || out.h != s || out.c != 3 || out.elempack != 1 || out.elemsize != 4) return -4;

    for (int c = 0; c < 3; c++) {
        env->SetFloatArrayRegion(outArr, (jsize) (c * area), (jsize) area, out.channel(c));
        if (env->ExceptionCheck()) return -100;
    }
    return 0;
}

// 通用抽取（人物分割等「後處理在 Kotlin」的模型）：in0=[c,h,w] → 依 outNames 逐一 extract，
// 各 blob 逐 channel 複製進 outs[i]（Java 陣列大小必須 == w*h*c，否則回 -2；extract 失敗回 -3）。
// ★ ncnn::Mat 每個 channel 有對齊 padding（cstep），不能整塊 memcpy，要 m.channel(c) 逐 channel 搬。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_extractNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint inW, jint inH, jint inC,
        jobjectArray outNames, jobjectArray outs) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    ForwardPools pools;

    size_t area = (size_t) inW * inH;
    jfloat* in = env->GetFloatArrayElements(chw, nullptr);
    ncnn::Mat inMat(inW, inH, inC);
    for (int c = 0; c < inC; c++) {
        memcpy(inMat.channel(c), in + (size_t) c * area, sizeof(float) * area);
    }
    env->ReleaseFloatArrayElements(chw, in, JNI_ABORT);

    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    ex.input("in0", inMat);
    int n = env->GetArrayLength(outNames);
    for (int i = 0; i < n; i++) {
        jstring jname = (jstring) env->GetObjectArrayElement(outNames, i);
        const char* name = env->GetStringUTFChars(jname, nullptr);
        ncnn::Mat m;
        int rc = ex.extract(name, m);
        if (rc != 0) {
            LOGW("extract %s fail rc=%d", name, rc);
            env->ReleaseStringUTFChars(jname, name);
            return -3;
        }
        jfloatArray arr = (jfloatArray) env->GetObjectArrayElement(outs, i);
        size_t need = (size_t) m.w * m.h * m.c;
        if ((size_t) env->GetArrayLength(arr) != need) {
            LOGW("extract %s size mismatch: blob %dx%dx%d=%zu java=%d", name, m.w, m.h, m.c, need, env->GetArrayLength(arr));
            env->ReleaseStringUTFChars(jname, name);
            return -2;
        }
        env->ReleaseStringUTFChars(jname, name);
        jfloat* out = env->GetFloatArrayElements(arr, nullptr);
        size_t plane = (size_t) m.w * m.h;
        for (int c = 0; c < m.c; c++) {
            memcpy(out + (size_t) c * plane, m.channel(c), sizeof(float) * plane);
        }
        env->ReleaseFloatArrayElements(arr, out, 0);
        env->DeleteLocalRef(arr);
        env->DeleteLocalRef(jname);
    }
    return 0;
}

// 48px CTC OCR（parity/export_ocr_ncnn.py 的 blob 契約）：in0=[3,48,W]（(x−127.5)/127.5、右側白邊由 Kotlin 補）+
// in1=PE[T,320]（T=floor(W/4)−1；正弦表由 Kotlin 算好整張傳進來、這裡只讀前 T 列）→ out0=char_logits[T,D]。
// D=19264 一列列搬回 JVM 太重，這裡逐時步算 argmax 與 top-1 log_softmax（= v_max − log Σ exp(v − v_max)，同 Kotlin
// ORT 路徑的 ctcDecodeArr），只填 idx[T]、logp[T]；收合重複／查字表在 Kotlin。回 T（>0）；-1 無 handle、
// -2 idx/logp 緩衝小於 T、-3 抽取失敗、-4 輸出形狀不是 [T,D]（T 與 Kotlin 算的不合＝t_of_w 假設破了）。
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrCtcNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t,
        jintArray idxOut, jfloatArray logpOut) {
    if (!handle) return -1;
    ncnn::Net* net = (ncnn::Net*) handle;
    ForwardPools pools;
    if (env->GetArrayLength(idxOut) < t || env->GetArrayLength(logpOut) < t) return -2;

    size_t area = (size_t) w * h;
    jfloat* in = env->GetFloatArrayElements(chw, nullptr);
    ncnn::Mat inMat(w, h, 3);
    for (int c = 0; c < 3; c++) {
        memcpy(inMat.channel(c), in + (size_t) c * area, sizeof(float) * area);
    }
    env->ReleaseFloatArrayElements(chw, in, JNI_ABORT);

    const int D_MODEL = 320;
    jfloat* pp = env->GetFloatArrayElements(pe, nullptr);
    ncnn::Mat peMat(D_MODEL, t);                       // 2-D：w=320、h=T（c=1 無 cstep 問題、可整塊搬）
    memcpy(peMat.data, pp, sizeof(float) * D_MODEL * t);
    env->ReleaseFloatArrayElements(pe, pp, JNI_ABORT);

    ncnn::Mat out;
    ncnn::Extractor ex = net->create_extractor();
    pools.configure(ex);
    ex.input("in0", inMat);
    ex.input("in1", peMat);
    if (ex.extract("out0", out) != 0) return -3;
    // out0 應為 2-D [T,D]（pnnx 去掉 batch）；容忍 c=1 的 3-D。elemsize 必須是 4（fp32）——extract 預設會 cast 回 fp32，
    // 但若日後 mask 範圍變動讓 char_pred 吐 fp16、這裡當 float 讀就是垃圾，先擋。
    if (!((out.dims == 2) || (out.dims == 3 && out.c == 1)) || out.h != t || out.w <= 0 || out.elemsize != 4) {
        LOGW("ocr out0 shape mismatch: dims=%d w=%d h=%d c=%d elemsize=%zu expect h=%d fp32", out.dims, out.w, out.h, out.c, out.elemsize, t);
        return -4;
    }
    const int D = out.w;
    const float* base = (const float*) out.data;       // dims 2／3(c=1) 皆為 w*h 連續
    jint* oi = env->GetIntArrayElements(idxOut, nullptr);
    jfloat* ol = env->GetFloatArrayElements(logpOut, nullptr);
    for (int ti = 0; ti < t; ti++) {
        const float* row = base + (size_t) ti * D;
        int best = 0;
        float bestV = row[0];
        for (int c = 1; c < D; c++) {
            if (row[c] > bestV) { bestV = row[c]; best = c; }
        }
        double sum = 0.0;
        for (int c = 0; c < D; c++) sum += exp((double) (row[c] - bestV));
        oi[ti] = best;
        ol[ti] = (jfloat) (-log(sum));
    }
    env->ReleaseIntArrayElements(idxOut, oi, 0);
    env->ReleaseFloatArrayElements(logpOut, ol, 0);
    return t;
}

// Diagnostic addition only: existing ocrCtcNative and every production forward stay byte-identical.
// Additional headers required by this independent diagnostic entry:
#include <array>
#include <cstdint>
#include <memory>
#include <new>

static jint ocrTopKDiagnosticException(JNIEnv* env, const char* className, const char* message) {
    if (!env->ExceptionCheck()) {
        jclass klass = env->FindClass(className);
        if (klass != nullptr) {
            env->ThrowNew(klass, message);
            env->DeleteLocalRef(klass);
        }
    }
    return -100;
}

// K=8, T<=2048, D<=65536. Output metadata is [T,D,K]. No T*D buffer crosses JNI.
// -1 invalid handle; -2 bad input/output lengths/capacity; -3 forward/input failed;
// -4 unsupported output shape/vocabulary; -5 non-finite/invalid CTC numerics;
// -6 actual net thread-count mismatch; -100 pending Java exception (including allocation).
extern "C" JNIEXPORT jint JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_ocrCtcTopKDiagnosticNative(
        JNIEnv* env, jobject, jlong handle,
        jfloatArray chw, jint w, jint h, jfloatArray pe, jint t, jint numThreads,
        jintArray idsOut, jfloatArray logpOut, jfloatArray blankLogpOut,
        jintArray greedyIdsOut, jfloatArray greedyLogpOut, jintArray shapeOut) {
    constexpr int K = 8;
    constexpr int PE_WIDTH = 320;
    constexpr int MAX_T = 2048;
    constexpr int MAX_W = 8199;
    constexpr int MAX_D = 65536;
    if (env->ExceptionCheck()) return -100;
    if (!handle) return -1;
    if (!chw || !pe || !idsOut || !logpOut || !blankLogpOut ||
        !greedyIdsOut || !greedyLogpOut || !shapeOut) return -2;
    if (h != 48 || w < 8 || w > MAX_W || t < 1 || t > MAX_T || w / 4 - 1 != t || numThreads < 1) return -2;
    const uint64_t area64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t chw64 = area64 * 3;
    const uint64_t pe64 = static_cast<uint64_t>(t) * PE_WIDTH;
    const uint64_t ranked64 = static_cast<uint64_t>(t) * K;
    const uint64_t maxJsize = static_cast<uint64_t>(std::numeric_limits<jsize>::max());
    const uint64_t maxFloats = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float));
    if (chw64 > maxJsize || pe64 > maxJsize || ranked64 > maxJsize ||
        chw64 > maxFloats || pe64 > maxFloats || ranked64 > maxFloats) return -2;
    if (static_cast<uint64_t>(env->GetArrayLength(chw)) != chw64 ||
        static_cast<uint64_t>(env->GetArrayLength(pe)) < pe64 ||
        static_cast<uint64_t>(env->GetArrayLength(idsOut)) != ranked64 ||
        static_cast<uint64_t>(env->GetArrayLength(logpOut)) != ranked64 ||
        env->GetArrayLength(blankLogpOut) != t || env->GetArrayLength(greedyIdsOut) != t ||
        env->GetArrayLength(greedyLogpOut) != t || env->GetArrayLength(shapeOut) != 3) return -2;
    if (env->ExceptionCheck()) return -100;
    ncnn::Net* net = reinterpret_cast<ncnn::Net*>(handle);
    if (net->opt.num_threads != numThreads) return -6;

    // This target inherits -fno-exceptions from NCNN. New allocations use nothrow;
    // do not add try/catch or change the shared production target's compiler flags.
    {
        // Allocators precede ALL Mats/Extractor, so they are destroyed after every reference.
        ForwardPools pools;
        ncnn::Mat inMat(w, h, 3);
        ncnn::Mat peMat(PE_WIDTH, t);
        if (inMat.empty() || peMat.empty()) {
            return ocrTopKDiagnosticException(env, "java/lang/OutOfMemoryError", "OCR diagnostic tensor allocation failed");
        }
        const size_t area = static_cast<size_t>(area64);
        for (int channel = 0; channel < 3; channel++) {
            env->GetFloatArrayRegion(
                    chw, static_cast<jsize>(channel * area), static_cast<jsize>(area), inMat.channel(channel));
            if (env->ExceptionCheck()) return -100;
        }
        env->GetFloatArrayRegion(pe, 0, static_cast<jsize>(pe64), reinterpret_cast<float*>(peMat.data));
        if (env->ExceptionCheck()) return -100;
        ncnn::Mat out;
        ncnn::Extractor ex = net->create_extractor();
        pools.configure(ex);
        if (ex.input("in0", inMat) != 0 || ex.input("in1", peMat) != 0 || ex.extract("out0", out) != 0) return -3;
        if (out.empty() || !((out.dims == 2) || (out.dims == 3 && out.c == 1)) ||
            out.h != t || out.w < K || out.w > MAX_D || out.elemsize != 4 || out.elempack != 1) return -4;
        const int D = out.w;
        const uint64_t logits64 = static_cast<uint64_t>(t) * static_cast<uint64_t>(D);
        if (logits64 > maxFloats || out.total() < logits64) return -4;
        const float* base = reinterpret_cast<const float*>(out.data);

        // Stage only bounded T*K and T values. Java output arrays are not published until all
        // rows have passed validation; JNI copy exceptions propagate and no result is returned.
        const size_t count = static_cast<size_t>(ranked64);
        std::unique_ptr<jint[]> ids(new (std::nothrow) jint[count]);
        std::unique_ptr<jfloat[]> logp(new (std::nothrow) jfloat[count]);
        std::unique_ptr<jfloat[]> blankLogp(new (std::nothrow) jfloat[static_cast<size_t>(t)]);
        std::unique_ptr<jint[]> greedyIds(new (std::nothrow) jint[static_cast<size_t>(t)]);
        std::unique_ptr<jfloat[]> greedyLogp(new (std::nothrow) jfloat[static_cast<size_t>(t)]);
        if (!ids || !logp || !blankLogp || !greedyIds || !greedyLogp) {
            return ocrTopKDiagnosticException(env, "java/lang/OutOfMemoryError", "OCR diagnostic allocation failed");
        }
        for (int step = 0; step < t; step++) {
            const float* row = base + static_cast<size_t>(step) * static_cast<size_t>(D);
            std::array<int, K> topIds{};
            std::array<float, K> topValues{};
            int filled = 0;
            int best = 0;
            float bestV = row[0];
            for (int c = 0; c < D; c++) {
                const float value = row[c];
                if (!std::isfinite(value)) return -5;
                // Identical ascending-ID/strict-'>' legacy argmax; stable insertion below is
                // independent and preserves ID ascending for exactly equal raw float logits.
                if (c > 0 && row[c] > bestV) { bestV = row[c]; best = c; }
                int position = 0;
                while (position < filled && !(value > topValues[position])) position++;
                if (position < K) {
                    const int last = filled < K ? filled : K - 1;
                    for (int rank = last; rank > position; rank--) {
                        topIds[rank] = topIds[rank - 1];
                        topValues[rank] = topValues[rank - 1];
                    }
                    topIds[position] = c;
                    topValues[position] = value;
                    if (filled < K) filled++;
                }
            }
            if (filled != K || topIds[0] != best) return -5;
            double sum = 0.0;
            // Preserve BOTH the D iteration order and float subtraction BEFORE double cast.
            for (int c = 0; c < D; c++) {
                const float shifted = row[c] - bestV;
                if (!std::isfinite(shifted)) return -5;
                sum += exp(static_cast<double>(shifted));
            }
            if (!std::isfinite(sum) || sum < 1.0) return -5;
            const double logSum = log(sum);
            // Keep the legacy expression verbatim: -log(1) is -0.0, while 0-log(1)
            // would be +0.0 and fail the required Float.toRawBits greedy parity.
            const jfloat legacy = static_cast<jfloat>(-log(sum));
            if (!std::isfinite(legacy)) return -5;
            greedyIds[step] = best;
            greedyLogp[step] = legacy;
            const size_t offset = static_cast<size_t>(step) * K;
            for (int rank = 0; rank < K; rank++) {
                ids[offset + rank] = topIds[rank];
                const jfloat score = rank == 0 ? legacy : static_cast<jfloat>(
                        static_cast<double>(row[topIds[rank]] - bestV) - logSum);
                if (!std::isfinite(score)) return -5;
                logp[offset + rank] = score;
            }
            blankLogp[step] = best == 0 ? legacy : static_cast<jfloat>(
                    static_cast<double>(row[0] - bestV) - logSum);
            if (!std::isfinite(blankLogp[step])) return -5;
        }
        env->SetIntArrayRegion(idsOut, 0, static_cast<jsize>(ranked64), ids.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(logpOut, 0, static_cast<jsize>(ranked64), logp.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(blankLogpOut, 0, t, blankLogp.get());
        if (env->ExceptionCheck()) return -100;
        env->SetIntArrayRegion(greedyIdsOut, 0, t, greedyIds.get());
        if (env->ExceptionCheck()) return -100;
        env->SetFloatArrayRegion(greedyLogpOut, 0, t, greedyLogp.get());
        if (env->ExceptionCheck()) return -100;
        const jint shape[3] = {t, D, K};
        env->SetIntArrayRegion(shapeOut, 0, 3, shape);
        if (env->ExceptionCheck()) return -100;
        return t;
    }
}

// Independent opt-in load observations. No production create/release body calls these helpers.
#include <malloc.h>
#include <time.h>
#include "c_api.h"

namespace {
constexpr size_t LOAD_DIAG_OPTIONS = 22;
constexpr size_t LOAD_DIAG_SAMPLE = 8 + LOAD_DIAG_OPTIONS;
constexpr size_t LOAD_DIAG_HEADER = 10;
constexpr size_t LOAD_DIAG_LONGS = LOAD_DIAG_HEADER + 6 * LOAD_DIAG_SAMPLE;
constexpr size_t RELEASE_DIAG_HEADER = 5;
constexpr size_t RELEASE_DIAG_LONGS = RELEASE_DIAG_HEADER + 2 * LOAD_DIAG_SAMPLE;
constexpr size_t OPTIONS_DIAG_HEADER = 3;
constexpr size_t OPTIONS_DIAG_LONGS = OPTIONS_DIAG_HEADER + LOAD_DIAG_OPTIONS;

void loadDiagnosticException(JNIEnv* env, const char* type, const char* message) {
    if (env->ExceptionCheck()) return;
    jclass klass = env->FindClass(type);
    if (klass != nullptr) {
        env->ThrowNew(klass, message);
        env->DeleteLocalRef(klass);
    }
}

bool loadDiagnosticOutput(JNIEnv* env, jlongArray output, size_t expected) {
    if (output != nullptr && env->GetArrayLength(output) == static_cast<jsize>(expected)) return true;
    loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid native load diagnostic output");
    return false;
}

class LoadDiagnosticUtf {
public:
    LoadDiagnosticUtf(JNIEnv* env, jstring source) : env_(env), source_(source), chars_(nullptr) {
        if (source == nullptr || env->GetStringLength(source) > 4096) {
            loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid diagnostic model path");
            return;
        }
        chars_ = env->GetStringUTFChars(source, nullptr);
    }
    ~LoadDiagnosticUtf() {
        if (chars_ != nullptr) env_->ReleaseStringUTFChars(source_, chars_);
    }
    LoadDiagnosticUtf(const LoadDiagnosticUtf&) = delete;
    LoadDiagnosticUtf& operator=(const LoadDiagnosticUtf&) = delete;
    const char* get() const { return chars_; }
private:
    JNIEnv* env_;
    jstring source_;
    const char* chars_;
};

jlong loadDiagnosticClock() {
    timespec value{};
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0;
    return static_cast<jlong>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

void loadDiagnosticOptions(jlong* out, const ncnn::Option& opt) {
    out[0] = opt.num_threads;
    out[1] = opt.openmp_blocktime;
    out[2] = opt.lightmode;
    out[3] = opt.use_winograd_convolution;
    out[4] = opt.use_winograd23_convolution;
    out[5] = opt.use_winograd43_convolution;
    out[6] = opt.use_winograd63_convolution;
    out[7] = opt.use_sgemm_convolution;
    out[8] = opt.use_packing_layout;
    out[9] = opt.use_fp16_packed;
    out[10] = opt.use_fp16_storage;
    out[11] = opt.use_fp16_arithmetic;
    out[12] = opt.use_bf16_storage;
    out[13] = opt.use_bf16_packed;
    out[14] = opt.use_int8_inference;
    out[15] = opt.use_int8_packed;
    out[16] = opt.use_int8_storage;
    out[17] = opt.use_int8_arithmetic;
    out[18] = opt.use_local_pool_allocator;
    out[19] = opt.use_mapped_model_loading;
    out[20] = opt.use_a53_a55_optimized_kernel;
    out[21] = opt.use_vulkan_compute;
}

void loadDiagnosticSample(jlong* out, jint stage, const ncnn::Net* net) {
    out[0] = stage;
    out[1] = loadDiagnosticClock();
    const struct mallinfo heap = mallinfo();
    out[3] = static_cast<jlong>(heap.uordblks);
    out[4] = static_cast<jlong>(heap.arena);
    out[5] = static_cast<jlong>(heap.hblkhd);
    out[6] = static_cast<jlong>(heap.fordblks);
    out[7] = net != nullptr ? 1 : 0;
    if (net != nullptr) loadDiagnosticOptions(out + 8, net->opt);
    out[2] = loadDiagnosticClock();
}

void loadDiagnosticVersions(jlong* out) {
    out[0] = 1;
    out[1] = NCNN_VERSION_NUMBER;
    out[2] = ncnn_version_number();
}
} // namespace

// Reports a direct backend construction with the same option rules. Existing production entry
// points stay separate so they perform no diagnostic allocation, branch, clock or heap sampling.
extern "C" JNIEXPORT jlong JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_createNetLoadDiagnosticNative(
        JNIEnv* env, jobject, jstring paramPath, jstring binPath, jint numThreads,
        jboolean fp16Storage, jboolean fp16Arith, jboolean useEx,
        jboolean disableWinograd, jlongArray output) {
    if (!loadDiagnosticOutput(env, output, LOAD_DIAG_LONGS)) return 0;
    if (numThreads < 0 || numThreads > 4096) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Invalid diagnostic thread count");
        return 0;
    }
    LoadDiagnosticUtf param(env, paramPath);
    if (param.get() == nullptr || env->ExceptionCheck()) return 0;
    LoadDiagnosticUtf bin(env, binPath);
    if (bin.get() == nullptr || env->ExceptionCheck()) return 0;
    std::array<jlong, LOAD_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER, 1, nullptr);
    std::unique_ptr<ncnn::Net> net(new (std::nothrow) ncnn::Net());
    if (!net) {
        loadDiagnosticException(env, "java/lang/OutOfMemoryError", "Cannot allocate diagnostic Net");
        return 0;
    }
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + LOAD_DIAG_SAMPLE, 2, net.get());
    net->opt.use_local_pool_allocator = false;
    if (useEx) {
        if (numThreads > 0) net->opt.num_threads = numThreads;
        if (!fp16Storage) {
            net->opt.use_fp16_packed = false;
            net->opt.use_fp16_storage = false;
            net->opt.use_bf16_storage = false;
        }
        if (!fp16Arith) net->opt.use_fp16_arithmetic = false;
    }
    if (disableWinograd) net->opt.use_winograd_convolution = false;
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 2 * LOAD_DIAG_SAMPLE, 3, net.get());
    const int paramResult = net->load_param(param.get());
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 3 * LOAD_DIAG_SAMPLE, 4, net.get());
    // Match the existing loader, which calls load_model even after a load_param error.
    const int modelResult = net->load_model(bin.get());
    loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 4 * LOAD_DIAG_SAMPLE, 5, net.get());
    const bool loaded = paramResult == 0 && modelResult == 0;
    data[3] = paramResult;
    data[4] = modelResult;
    data[5] = loaded ? 5 : 6;
    data[6] = loaded ? 1 : 0;
    data[7] = useEx ? 1 : 0;
    data[8] = disableWinograd ? 1 : 0;
    if (!loaded) {
        net.reset();
        loadDiagnosticSample(data.data() + LOAD_DIAG_HEADER + 5 * LOAD_DIAG_SAMPLE, 6, nullptr);
    }
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
    // On a failed Java copy the Net remains owned here; no inaccessible pointer leaks.
    if (env->ExceptionCheck() || !loaded) return 0;
    return reinterpret_cast<jlong>(net.release());
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_readNetOptionsDiagnosticNative(
        JNIEnv* env, jobject, jlong handle, jlongArray output) {
    if (!loadDiagnosticOutput(env, output, OPTIONS_DIAG_LONGS)) return;
    if (handle == 0) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Cannot inspect a null Net");
        return;
    }
    std::array<jlong, OPTIONS_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    loadDiagnosticOptions(data.data() + OPTIONS_DIAG_HEADER, reinterpret_cast<ncnn::Net*>(handle)->opt);
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
}

extern "C" JNIEXPORT void JNICALL
Java_li_joye_yakuyomi_engine_NcnnBackend_releaseNetLoadDiagnosticNative(
        JNIEnv* env, jobject, jlong handle, jlongArray output) {
    // Ownership is accepted immediately: even malformed output or Java exceptions delete once.
    std::unique_ptr<ncnn::Net> net(reinterpret_cast<ncnn::Net*>(handle));
    if (!loadDiagnosticOutput(env, output, RELEASE_DIAG_LONGS)) return;
    if (!net) {
        loadDiagnosticException(env, "java/lang/IllegalArgumentException", "Cannot release a null diagnostic Net");
        return;
    }
    std::array<jlong, RELEASE_DIAG_LONGS> data{};
    loadDiagnosticVersions(data.data());
    data[3] = 2;
    loadDiagnosticSample(data.data() + RELEASE_DIAG_HEADER, 7, net.get());
    net.reset();
    loadDiagnosticSample(data.data() + RELEASE_DIAG_HEADER + LOAD_DIAG_SAMPLE, 8, nullptr);
    env->SetLongArrayRegion(output, 0, static_cast<jsize>(data.size()), data.data());
}
