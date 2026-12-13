# `:inference-core` — shared on-device inference

English ｜ [中文](README_zh.md)

The part of Yakuyomi that both translation and night reading need. It holds the NCNN native layer, text detection, line grouping and the model downloader. Two modules sit on top of it and do not depend on each other:

```
li.joye.yakuyomi:nightread   (pure-Kotlin night-read library, nested includeBuild)
        ▲ api
:nightread-android ──api──▶ :inference-core ◀──api── :engine
   (night reading)            (libyakuyomi_ncnn.so)      (translation)
```

You normally do not depend on this module directly. Depend on [`:engine`](../engine/README.md) for translation or [`:nightread-android`](../nightread-android/README.md) for night reading; both pull this module in through `api`.

Group: `li.joye.yakuyomi:inference-core`. Min SDK 26. arm64-v8a only.

## What is in it

| File | What |
|---|---|
| `NcnnBackend.kt` + `src/main/cpp/ncnn_jni.cpp` | JNI to NCNN: loading and releasing nets, the global inference lock, the low-priority gate night reading uses, and the model-specific forwards. Builds `libyakuyomi_ncnn.so`. |
| `src/main/cpp/ncnn/` | Prebuilt NCNN (headers, `libncnn.a`, CMake config): arm64, SimpleOMP, no Vulkan. |
| `Detector.kt` | DBNet text detection: text-line quads plus a per-pixel stroke mask (`Detection`). |
| `DetectorConfig.kt` | Detection parameters. `EngineConfig.detector` in `:engine` uses it, and so does night reading. |
| `TextLine.kt`, `Grouping.kt` | Detected lines and m-i-t's two-stage grouping into regions (`TextRegion`). |
| `Geometry.kt`, `ImageOps.kt` | `Pt`, `RotRect` and the geometry/preprocessing helpers. |
| `ModelDownloader.kt` | Manifest-driven model download with sha256 checks. |
| `EngineTrace.kt` | Diagnostic trace hook around native calls. |

All Kotlin code here keeps the package `li.joye.yakuyomi.engine`. The JNI symbol names are derived from it (`Java_li_joye_yakuyomi_engine_NcnnBackend_*`), and the reader app imports the classes by that package, so the split into modules did not rename anything.

## One native library

`libyakuyomi_ncnn.so` is built here and nowhere else. NCNN is a static library; if a second module built its own `.so`, each would carry its own copy of NCNN, and so its own SimpleOMP worker pool and its own `pthread_once`. `NcnnBackend` creates the pool from a dedicated thread at normal priority and serializes multi-threaded forwards behind one lock; both rules would then only cover one of the two copies.

So every native entry point stays in this module, even the ones only one side uses:

| JNI entry (`NcnnBackend_…`) | Kotlin wrapper | Used by |
|---|---|---|
| `createNetNative`, `createNetExNative` | `createNet`, `createNetEx` | every model |
| `createNetLoadDiagnosticNative`, `releaseNetLoadDiagnosticNative` | explicit `@NcnnLoadDiagnosticApi` functions | private diagnostic fixtures only |
| `readNetOptionsDiagnosticNative` | explicit diagnostic option readers | private fixtures and opt-in inspection of an idle, already-owned engine |
| `initThreadPoolNative` | private `ensureThreadPool` | `NcnnBackend` itself |
| `releaseNet` | `releaseNet` | every model |
| `detectDbnetNative` | `detectDbnet` | `Detector` (translation and night reading) |
| `cpuSupportsFp16Native` | `cpuSupportsFp16` | OCR param choice (`:engine`) |
| `ocrCtcNative` | `ocrCtc` | `Ocr` (`:engine`) |
| `ocrCtcTopKDiagnosticNative` | `ocrCtcTopKDiagnostic` | explicitly selected diagnostic fixtures only |
| `inpaintAotNative` | `inpaintAot` | `Inpainter` (`:engine`) |
| `extractNative` | `extract` | character segmentation (`:nightread-android`) |

Night reading on its own therefore carries the small OCR and inpaint functions it never calls. NCNN's layer code is linked in full either way.

`consumer-rules.pro` keeps the native method names through R8; it travels with this module to every app that uses it.

## Building

- NDK `28.2.13676358` and CMake `3.22.1` (`externalNativeBuild`). The reader app pins the same NDK so it can strip the library.
- Only `arm64-v8a` is built; the prebuilt NCNN is arm64 only.
- When an app pulls this repo in with `includeBuild`, the engine build and the night-read library build nested in it each look for the Android SDK on their own; the app's `local.properties` is not read there. Set `ANDROID_HOME`, or put a `local.properties` with `sdk.dir=...` in both `yakuyomi-engine/` and `yakuyomi-engine/yakuyomi-nightread/`.
- If you replace the prebuilt NCNN, build it with SimpleOMP (`NCNN_SIMPLEOMP=ON`) and without Vulkan, and make sure `ncnn.cmake` does not link a bare `pthread` (the NDK has no `libpthread`; `Threads::Threads` is fine).

## `@InternalEngineApi`

`NcnnBackend` and `Geometry` were `internal` before the split. Kotlin's `internal` does not cross Gradle modules, and `:engine` and `:nightread-android` both need them, so they are now public but marked `@InternalEngineApi`, an opt-in annotation at error level. The three engine modules opt in for the whole module. Outside code should not opt in: these are not a public API and can change at any time. `ImageOps` is still `internal`.

## Raw OCR diagnostics

`ocrCtcTopKDiagnostic` also requires `@OcrCtcDiagnosticApi`. It returns all CTC time steps with fixed K=8, full-vocabulary log probabilities, and a separate blank (ID 0) log probability even when blank is outside the top eight. IDs are ordered by raw logit descending, then ID ascending for exact ties. Returned arrays belong to the caller. This is an observation API, not the production decoder or a candidate-selection policy.

Rank zero is checked against an independent legacy greedy reduction of the same forward output, including each ID and float's raw bits. Preserve signed zero and raw float bits when exporting scores. A separate call to the old `ocrCtc` entry tests cross-forward parity; neither comparison substitutes for checking public `Ocr.recognize`, which can apply context fallback, correction and recovery.

The diagnostic accepts height 48, width 8..8199, T=`width/4-1` in 1..2048, vocabulary size 8..65536, exact CHW length `3*width*height`, and positional encoding of at least `320*T` values. Shape, overflow, finite-score and allocation failures propagate. Pass the owning OCR net's actual thread count: native code verifies it, and the wrapper uses the existing forward gate and multi-thread inference lock. Keep the owner alive, use its single executor, and finish every synchronous call before close/release; the forward lock does not protect handle lifetime. Diagnostic staging uses bounded nothrow allocations without changing the existing `-fno-exceptions` build option or the single-library layout.

## Current runtime observations

`@EngineRuntimeDiagnosticsApi` allows an explicit inspection of already-owned
components. Hold the owner's lifetime lease and exclude inference and close for
the entire call. The reader neither creates nor forwards a Net. Ordinary creation,
forward and release paths do not collect these snapshots.

The snapshots contain numeric configuration, enum selections and actual Net
options. The engine module also exposes the current OCR variant and a bounded
canonical digest of its ordered dictionary. Configuration floats retain raw bits.
A custom OCR implementation without the inspection capability is unknown. Paths,
recognized text, translator credentials and configuration signatures are excluded.
Current options do not identify selected kernels or the bytes consumed at load:
`modelFileIdentity` remains `NOT_RECORDED`. Hashing a current disk candidate later
does not establish that an already-warm Net consumed those bytes.

## Native load diagnostics

`NcnnBackend.createNetLoadDiagnostic` requires `@NcnnLoadDiagnosticApi` as well as the
internal engine opt-in. It creates a separate direct-backend Net using the ordinary
creation rules, and can experimentally disable Winograd for that Net. It does not
instrument `Detector`, `Ocr`, `Inpainter` or the public factory, and does not change
their default options or ordinary native entry points.

Each report contains the header and linked NCNN version, actual Net options, and
fixed snapshots around Net construction, option setup, `load_param`, `load_model`
and deletion. `CLOCK_MONOTONIC` brackets each small `mallinfo` sample. The values are
process allocator observations, not RSS/PSS, process peaks or exclusive model
ownership. SimpleOMP initialization precedes the sampled JNI interval. No Java
callback, file IO, smaps scan or string/path payload is used inside the samples.
Ordinary creation/forward/release calls do not allocate diagnostic payloads or
perform this sampling.

Keep the returned `NcnnDiagnosticNet` on a private single executor. Loan its handle
only inside `withHandle`, finish every synchronous forward before closing, and do
not store or release the borrowed handle. `closeWithReport` transfers ownership
after allocating its fixed output array; `close` is the ordinary-release fallback
without a report allocation. JNI owns the Net until output transfer succeeds on
creation, and deletes it before reporting release. Kotlin decoding failures must
never leave a returned creation handle unowned or delete a released handle twice.
An unresolved diagnostic release symbol uses the existing release entry once and
preserves the linkage error; if both entries are unavailable, cleanup cannot be
guaranteed. These entry points do not replace matching Kotlin/native packaging or
caller lifetime discipline.

`detachHandle()` explicitly transfers exclusive ownership out of the diagnostic
owner without releasing the Net. The old owner becomes closed and cannot lend or
transfer it again; detaching during a loan is rejected. The caller must immediately
adopt the handle into an empty model wrapper, releasing it through ordinary native
release if adoption fails. After adoption, only that wrapper releases it after all
of its work has finished. This transfer is separate from `withHandle`: never store
a borrowed handle in a model field or let two objects believe they own the Net.

Read options from the actual live Net: a `true` precision argument preserves NCNN's
default rather than forcing it on, and the A53/A55 optimization flag can depend on
the CPU running the constructor. Global options alone do not identify every
per-layer kernel or precision choice. Memory-only loads and a tiny parity model do
not establish real-model quality, speed or a safe new production default.

## Downloading models

`ModelDownloader` reads a manifest (default: [`models.json`](../models.json) on this repo's `main`) and makes sure the files are in a folder you pick, checking each sha256. Files already present with the right size and hash are skipped.

```kotlin
val remote = ModelDownloader.fetchManifest()
val dir = File(context.filesDir, "models")
ModelDownloader.ensure(remote.filter { it.role == "detector" }, dir) { progress -> /* ModelProgress */ }
```

`fetchManifest` and `ensure` are `suspend` functions (they switch to `Dispatchers.IO` themselves), so call them from a coroutine. This module uses kotlinx-coroutines and OkHttp as `implementation` dependencies: they end up in your APK at runtime whether or not you download anything, but they are not on your compile classpath, so an app that calls these functions declares kotlinx-coroutines itself.

The role is a plain string from the manifest (today `detector`, `ocr`, `inpainter`, `charseg`); filter by it to fetch only what you need. `ensure` returns a role → file map, but a role with several files (a `.param` and a `.bin`) keeps only the last one in that map, so look the files up by name in the folder instead. The app needs the `INTERNET` permission; this module declares none.

Load models from a local path. Do not read weights into the JVM heap with `readBytes()`: the heap is capped around 512 MB regardless of device RAM.

## `EngineTrace`

`EngineTrace.sink` is `null` by default, which costs nothing. Set it to receive trace lines. In this module they surround the detection and text-removal forwards (`ncnn.detectDbnet.*`, `ncnn.inpaint.*`: enter / call / exit), the generic forward used by character segmentation (`ncnn.extract.*`: enter / exit) and the thread-pool creation; net creation, OCR forwards and net release are not traced. `:engine` adds engine creation, warm-up, OCR model loading and each pipeline stage (`create.*`, `warmup.*`, `ocr.load`, `pipe.*`). If the process dies inside native code, the last line points at the call. The reader app writes these lines to its diagnostic log.
