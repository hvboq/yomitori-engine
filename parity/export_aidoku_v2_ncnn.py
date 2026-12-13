#!/usr/bin/env python3
"""
Convert and numerically verify all 5 Aidoku V2 translation models to NCNN, and extract
lightweight Aidoku V2 JSON heuristic tables & PP-OCRv6 dictionary.

Models produced in --out-dir (default: artifacts/aidoku-v2-models-20261213/out):
  1. koharu_rfdetr_648.ncnn.{param,bin}  (S1: mayocream/koharu-layout-highres @ 648x648, boxes+logits)
  2. manga_det_v03.ncnn.{param,bin}      (S2: Kellenok/PP-OCRv6_manga v0.3 det, dynamic stride-32)
  3. manga_rec_v03.ncnn.{param,bin}      (S3: Kellenok/PP-OCRv6_manga v0.3 rec, dynamic width 32..2400)
  4. mask_unet_s6.ncnn.{param,bin}       (S6: Aidoku PipelineMaskUNet 6ch -> 1ch glyph probability)
  5. aot_1024.ncnn.{param,bin}           (S7: mayocream/aot-inpainting @ 1024x1024)
  +  manga_ngram_v03.bin                 (S3: visually-gated 3-gram backoff LM)

Static non-binary resources written to engine module (--extract-resources):
  - engine/src/main/assets/models/ppocrv6-manga-v03-dict.txt (19,054 tokens)
  - engine/src/main/resources/aidoku_v2/Pipeline{LineJoin,LineKeep,LineBoxes,LineEnds,LineEndsForest,Grouping}.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import types
import zlib

import coremltools as ct
from huggingface_hub import hf_hub_download
import ncnn
import numpy as np
import onnx
from onnx import helper
import onnx2torch
import onnxruntime as ort
from PIL import Image
import pnnx
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF

HERE = Path(__file__).resolve().parent
ENGINE_ROOT = HERE.parent
WORKSPACE_ROOT = ENGINE_ROOT.parents[1]
DEFAULT_ART = WORKSPACE_ROOT / "artifacts/aidoku-v2-models-20261213"

PPOCR_REPO = "Kellenok/PP-OCRv6_manga"
PPOCR_REV = "6dabccae4be17cbe362028eed1572546a0a987f2"
DET_SHA256 = "97c434ae8deaad83513fb132b605d5085a3af8ffac2cb15e2aa096815c206172"
REC_SHA256 = "5288bd221a9a047c6b7d1ff56bb98de8c875fb613df98ebe8754946448bda540"

KOHARU_REPO = "mayocream/koharu-layout-highres"
KOHARU_REV = "53fef6f1301f4cbd8324ddc24f554b3767fc9e45"
KOHARU_SHA256 = "03de2f77281974f5084cdd8652ace2b55dc15ac0378aed66654e62537cdda255"

AOT_REPO = "mayocream/aot-inpainting"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def diff_metrics(ref: np.ndarray, got: np.ndarray) -> dict:
    ref64 = np.asarray(ref, dtype=np.float64)
    got64 = np.asarray(got, dtype=np.float64)
    if ref64.shape != got64.shape:
        raise ValueError(f"Shape mismatch: ref {ref64.shape} vs got {got64.shape}")
    if not np.isfinite(got64).all():
        raise ValueError("Non-finite values in NCNN output")
    d = np.abs(ref64 - got64)
    return {
        "shape": list(ref64.shape),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "rmse": float(np.sqrt(np.mean(d * d))),
    }


def ensure_upstream(art_dir: Path, repo: str, filename: str, rev: str | None = None, expected_sha256: str | None = None) -> Path:
    up_dir = art_dir / "upstream" / repo.replace("/", "_")
    up_dir.mkdir(parents=True, exist_ok=True)
    local = up_dir / filename
    if not local.exists():
        local = Path(hf_hub_download(repo_id=repo, filename=filename, revision=rev, local_dir=str(up_dir)))
    got = sha256_file(local)
    if expected_sha256 and got != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {local}: {got} != {expected_sha256}")
    return local


def audit_ncnn_param(param_path: Path):
    param_text = param_path.read_text(encoding="utf-8")
    for lineno, line in enumerate(param_text.splitlines()[2:], 3):
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith(("pnnx.", "torch.", "F.", "Tensor.")):
            raise ValueError(f"Unlowered op {parts[0]} in {param_path.name}:{lineno}: {line}")
        for tok in parts[2:]:
            if "=" in tok:
                val = tok.split("=", 1)[1]
                if "inf" in val.lower() or "nan" in val.lower():
                    raise ValueError(f"Non-finite ParamDict value in {param_path.name}:{lineno}: {tok}")


def clean_pnnx_intermediates(work_dir: Path, stem: str, out_dir: Path) -> tuple[Path, Path]:
    param_src = work_dir / f"{stem}.ncnn.param"
    bin_src = work_dir / f"{stem}.ncnn.bin"
    if not param_src.exists() or not bin_src.exists():
        raise FileNotFoundError(f"pnnx did not emit {param_src} / {bin_src}")
    audit_ncnn_param(param_src)
    out_dir.mkdir(parents=True, exist_ok=True)
    param_dst = out_dir / f"{stem}.ncnn.param"
    bin_dst = out_dir / f"{stem}.ncnn.bin"
    if param_src.resolve() != param_dst.resolve():
        shutil.copy2(param_src, param_dst)
    if bin_src.resolve() != bin_dst.resolve():
        shutil.copy2(bin_src, bin_dst)
    return param_dst, bin_dst


# ---------------------------------------------------------------------------
# 0. Extract lightweight resources (dict + JSON trees + lineEnds forest JSON)
# ---------------------------------------------------------------------------
def parse_aidoku_dict(deflate_path: Path) -> list[str]:
    raw = zlib.decompress(deflate_path.read_bytes(), -zlib.MAX_WBITS)
    text = raw.decode("utf-8")
    if text.startswith("\ufeff"):
        text = text[1:]
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    tokens = [json.loads(line) for line in lines]
    if len(tokens) != 19054:
        raise ValueError(f"Expected 19054 tokens, got {len(tokens)}")
    return tokens


def extract_line_ends_forest(weights_bin: Path) -> dict:
    data = weights_bin.read_bytes()
    offset = 0

    def read_arr(fmt_char: str, elem_size: int):
        nonlocal offset
        (count,) = struct.unpack_from("<I", data, offset)
        offset += 4
        end = offset + count * elem_size
        if end > len(data):
            raise ValueError("PipelineWeights.bin truncated")
        vals = list(struct.unpack_from(f"<{count}{fmt_char}", data, offset))
        offset = end
        return vals

    def read_forest() -> dict:
        scalars = read_arr("d", 8)
        return {
            "base": scalars[0],
            "rate": scalars[1],
            "roots": read_arr("i", 4),
            "feature": read_arr("h", 2),
            "threshold": read_arr("d", 8),
            "left": read_arr("i", 4),
            "right": read_arr("i", 4),
            "value": read_arr("d", 8),
        }

    _ = read_arr("f", 4)
    _ = read_arr("f", 4)
    _fill1 = read_forest()
    _fill2 = read_forest()
    _outline = read_forest()
    if offset < len(data):
        _old_peaks = read_forest()
    line_ends = read_forest() if offset < len(data) else None
    if offset != len(data) or line_ends is None:
        raise ValueError(f"PipelineWeights.bin parse mismatch: offset={offset} len={len(data)}")
    return line_ends


def extract_resources(aidoku_res: Path, out_dir: Path) -> dict:
    tokens = parse_aidoku_dict(aidoku_res / "ppocrv6_manga_rec_character_dict.deflate")
    if any("\n" in t or "\r" in t for t in tokens):
        raise ValueError("Unexpected newline inside dictionary token")

    assets_models = ENGINE_ROOT / "engine/src/main/assets/models"
    assets_models.mkdir(parents=True, exist_ok=True)
    dict_path = assets_models / "ppocrv6-manga-v03-dict.txt"
    dict_path.write_text("\n".join(tokens) + "\n", encoding="utf-8")

    res_dir = ENGINE_ROOT / "engine/src/main/resources/aidoku_v2"
    res_dir.mkdir(parents=True, exist_ok=True)
    # Also write JSON-lines dictionary into classpath resources so JVM unit tests & engine fallback work without AssetManager
    (res_dir / "ppocrv6-manga-v03-dict.txt").write_text("\n".join(tokens) + "\n", encoding="utf-8")

    json_names = [
        "PipelineLineJoin.json",
        "PipelineLineKeep.json",
        "PipelineLineBoxes.json",
        "PipelineLineEnds.json",
        "PipelineGrouping.json",
    ]
    for name in json_names:
        shutil.copy2(aidoku_res / name, res_dir / name)

    line_ends_forest = extract_line_ends_forest(aidoku_res / "PipelineWeights.bin")
    (res_dir / "PipelineLineEndsForest.json").write_text(
        json.dumps(line_ends_forest, separators=(",", ":")),
        encoding="utf-8",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    ngram_dst = out_dir / "manga_ngram_v03.bin"
    shutil.copy2(aidoku_res / "manga_ngram_v03.bin", ngram_dst)
    raw_ng = ngram_dst.read_bytes()
    assert raw_ng[:8] == b"MNG3DATA", "Invalid manga_ngram_v03.bin header"
    ver, order, v, g, c = struct.unpack_from("<5I", raw_ng, 8)
    assert (ver, order) == (1, 3) and len(raw_ng) == 28 + 4 * v + 10 * g + 10 * c

    return {
        "dictionary_tokens": len(tokens),
        "dictionary_sha256": sha256_file(dict_path),
        "line_ends_trees": len(line_ends_forest["roots"]),
        "ngram_vocab": v,
        "ngram_grams": g,
        "ngram_contexts": c,
        "ngram_size": ngram_dst.stat().st_size,
        "ngram_sha256": sha256_file(ngram_dst),
    }


# ---------------------------------------------------------------------------
# 1. S6: PipelineMaskUNet-FP16 -> mask_unet_s6.ncnn.{param,bin}
# ---------------------------------------------------------------------------
class FoldedConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=True)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=True)

    def forward(self, x):
        return F.relu(self.c2(F.relu(self.c1(x))))


class FoldedMaskUNet(nn.Module):
    def __init__(self, cin: int = 6, chans=(8, 16, 32)):
        super().__init__()
        self.down0 = FoldedConvBlock(cin, chans[0])
        self.down1 = FoldedConvBlock(chans[0], chans[1])
        self.down2 = FoldedConvBlock(chans[1], chans[2])
        self.up0 = FoldedConvBlock(chans[2] + chans[1], chans[1])
        self.up1 = FoldedConvBlock(chans[1] + chans[0], chans[0])
        self.head = nn.Conv2d(chans[0], 1, 1, bias=True)

    def forward(self, x):
        s0 = self.down0(x)
        s1 = self.down1(F.max_pool2d(s0, 2))
        b = self.down2(F.max_pool2d(s1, 2))
        u0 = self.up0(torch.cat([F.interpolate(b, scale_factor=2.0, mode="nearest"), s1], dim=1))
        u1 = self.up1(torch.cat([F.interpolate(u0, scale_factor=2.0, mode="nearest"), s0], dim=1))
        return torch.sigmoid(self.head(u1))


def load_mask_unet_from_mlpackage(pkg_path: Path) -> FoldedMaskUNet:
    spec = ct.utils.load_spec(str(pkg_path))
    weight_bin = (pkg_path / "Data/com.apple.CoreML/weights/weight.bin").read_bytes()
    fn = spec.mlProgram.functions["main"]
    ops = fn.block_specializations[fn.opset].operations

    consts = {}
    for op in ops:
        if op.type == "const":
            name = op.outputs[0].name
            val = op.attributes["val"]
            tt = val.immediateValue.tensor
            dims = list(op.outputs[0].type.tensorType.dimensions)
            shape = [d.constant.size for d in dims]
            dt = op.outputs[0].type.tensorType.dataType
            # MIL dataType: FLOAT16 = 10, FLOAT32 = 11, INT32 = 23
            if val.HasField("blobFileValue"):
                off = val.blobFileValue.offset
                magic, _bdt, size_bytes, data_off = struct.unpack_from("<IIQQ", weight_bin, off)
                assert magic == 0xDEADBEEF, f"Unexpected CoreML blob magic: {hex(magic)}"
                dtype = np.float16 if dt == 10 else np.float32
                payload = weight_bin[data_off : data_off + size_bytes]
                arr = np.frombuffer(payload, dtype=dtype).astype(np.float32).reshape(shape).copy()
                consts[name] = arr
            elif tt.bytes.values:
                dtype = np.float16 if dt == 10 else np.float32
                arr = np.frombuffer(tt.bytes.values, dtype=dtype).astype(np.float32).reshape(shape).copy()
                consts[name] = arr
            elif tt.floats.values:
                arr = np.array(tt.floats.values, dtype=np.float32).reshape(shape)
                consts[name] = arr

    conv_params = []
    for op in ops:
        if op.type == "conv":
            w_name = op.inputs["weight"].arguments[0].name
            b_name = op.inputs["bias"].arguments[0].name
            conv_params.append((consts[w_name], consts[b_name]))

    if len(conv_params) != 11:
        raise ValueError(f"Expected 11 conv layers in MaskUNet, got {len(conv_params)}")

    net = FoldedMaskUNet()
    convs = [
        net.down0.c1, net.down0.c2,
        net.down1.c1, net.down1.c2,
        net.down2.c1, net.down2.c2,
        net.up0.c1, net.up0.c2,
        net.up1.c1, net.up1.c2,
        net.head,
    ]
    with torch.no_grad():
        for layer, (w, b) in zip(convs, conv_params):
            if list(layer.weight.shape) != list(w.shape) or list(layer.bias.shape) != list(b.shape):
                raise ValueError(f"MaskUNet layer shape mismatch: {layer.weight.shape} vs {w.shape}")
            layer.weight.copy_(torch.from_numpy(w))
            layer.bias.copy_(torch.from_numpy(b))
    return net.eval()


def export_mask_unet(aidoku_res: Path, work_dir: Path, out_dir: Path) -> dict:
    print("\n=== [1/5] Exporting S6 PipelineMaskUNet -> mask_unet_s6 ===")
    pkg_path = aidoku_res / "PipelineMaskUNet-FP16.mlpackage"
    model = load_mask_unet_from_mlpackage(pkg_path)
    mlmodel = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.CPU_ONLY)

    rng = np.random.default_rng(20261213)
    test_shapes = [(1, 6, 64, 96), (1, 6, 120, 200), (1, 6, 256, 128), (1, 6, 48, 320)]
    coreml_parity = []
    with torch.inference_mode():
        for s in test_shapes:
            x = rng.uniform(0.0, 1.0, size=s).astype(np.float32)
            ref_cm = mlmodel.predict({"input": x})["prob"]
            got_pt = model(torch.from_numpy(x)).numpy()
            m = diff_metrics(ref_cm, got_pt)
            assert m["max_abs"] < 2.5e-2 and m["mean_abs"] < 5e-3, f"MaskUNet PyTorch vs CoreML diff too high: {m}"
            coreml_parity.append(m)

    wdir = work_dir / "mask_unet"
    wdir.mkdir(parents=True, exist_ok=True)
    stem = "mask_unet_s6"
    pt_path = wdir / f"{stem}.pt"
    x0 = torch.rand(1, 6, 64, 96)
    x1 = torch.rand(1, 6, 256, 384)
    with torch.inference_mode():
        traced = torch.jit.trace(model, x0)
        traced.save(str(pt_path))
    pnnx.convert(str(pt_path), inputs=[x0], inputs2=[x1], fp16=True, optlevel=2, device="cpu")
    param, binf = clean_pnnx_intermediates(wdir, stem, out_dir)

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.load_param(str(param))
    net.load_model(str(binf))

    ncnn_parity = []
    with torch.inference_mode():
        for s in test_shapes:
            x = np.ascontiguousarray(rng.uniform(0.0, 1.0, size=s).astype(np.float32))
            ref = model(torch.from_numpy(x)).numpy()[0]
            x_in = np.ascontiguousarray(x[0])
            ex = net.create_extractor()
            ex.input("in0", ncnn.Mat(x_in))
            rc, out = ex.extract("out0")
            assert rc == 0, f"MaskUNet ncnn extract failed rc={rc}"
            got = np.array(out).reshape(1, s[2], s[3]).copy()
            del ex
            m = diff_metrics(ref, got)
            assert m["max_abs"] < 1e-3, f"MaskUNet NCNN parity failed: {m}"
            ncnn_parity.append(m)
    net.clear()
    print(f"  ✓ mask_unet_s6 OK ({param.stat().st_size:,} B + {binf.stat().st_size:,} B) max_abs={max(m['max_abs'] for m in ncnn_parity):.4e}")
    return {
        "param": param.name, "param_size": param.stat().st_size, "param_sha256": sha256_file(param),
        "bin": binf.name, "bin_size": binf.stat().st_size, "bin_sha256": sha256_file(binf),
        "coreml_vs_torch": coreml_parity,
        "torch_vs_ncnn": ncnn_parity,
    }


# ---------------------------------------------------------------------------
# 2. S7: AOT-1024-FP16 -> aot_1024.ncnn.{param,bin}
# ---------------------------------------------------------------------------
def _aot_relu_nf(x):
    return F.relu(x) * 1.7139588594436646


def _aot_layer_norm_pnnx(feat):
    mean = feat.mean((2, 3), keepdim=True)
    d = feat - mean
    var = (d * d).mean((2, 3), keepdim=True)
    # CRITICAL: Compute n/(n-1) as a single float (~1.000015) so pnnx emits one Mul(1.000015)
    # instead of Mul(65536) -> Div(65535): 65536 exceeds FP16 max (65504) and turns into Inf/NaN!
    bessel = 65536.0 / 65535.0
    std = torch.sqrt(var * bessel) + 1e-5
    return 5.0 * (2.0 * d / std - 1.0)


class _LambdaLayer(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


class _ScaledWSConv2d(nn.Conv2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=True, eps=1e-4):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.gain = nn.Parameter(torch.ones(self.out_channels, 1, 1, 1))
        self.eps = eps

    def get_weight(self):
        fan_in = int(np.prod(self.weight.shape[1:]))
        var, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdim=True)
        scale = torch.rsqrt(torch.clamp(var * fan_in, min=self.eps)) * self.gain.view_as(var)
        return self.weight * scale - mean * scale

    def forward(self, x):
        return F.conv2d(x, self.get_weight(), self.bias, self.stride, self.padding, self.dilation, self.groups)


class _ScaledWSTransposeConv2d(nn.ConvTranspose2d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, groups=1, bias=True, dilation=1, eps=1e-4):
        super().__init__(in_channels, out_channels, kernel_size, stride, padding, output_padding, groups, bias, dilation)
        self.gain = nn.Parameter(torch.ones(self.in_channels, 1, 1, 1))
        self.eps = eps

    def get_weight(self):
        fan_in = int(np.prod(self.weight.shape[1:]))
        var, mean = torch.var_mean(self.weight, dim=(1, 2, 3), keepdim=True)
        scale = torch.rsqrt(torch.clamp(var * fan_in, min=self.eps)) * self.gain.view_as(var)
        return self.weight * scale - mean * scale

    def forward(self, x):
        return F.conv_transpose2d(x, self.get_weight(), self.bias, self.stride, self.padding, self.output_padding, self.groups, self.dilation)


class _GatedWSConvPadded(nn.Module):
    def __init__(self, in_ch, out_ch, ks, stride=1, dilation=1):
        super().__init__()
        self.padding = nn.ReflectionPad2d(((ks - 1) * dilation) // 2)
        self.conv = _ScaledWSConv2d(in_ch, out_ch, kernel_size=ks, stride=stride, dilation=dilation)
        self.conv_gate = _ScaledWSConv2d(in_ch, out_ch, kernel_size=ks, stride=stride, dilation=dilation)

    def forward(self, x):
        x = self.padding(x)
        return self.conv(x) * torch.sigmoid(self.conv_gate(x)) * 1.8


class _GatedWSTransposeConvPadded(nn.Module):
    def __init__(self, in_ch, out_ch, ks, stride=1):
        super().__init__()
        self.conv = _ScaledWSTransposeConv2d(in_ch, out_ch, kernel_size=ks, stride=stride, padding=(ks - 1) // 2)
        self.conv_gate = _ScaledWSTransposeConv2d(in_ch, out_ch, kernel_size=ks, stride=stride, padding=(ks - 1) // 2)

    def forward(self, x):
        return self.conv(x) * torch.sigmoid(self.conv_gate(x)) * 1.8


class _AOTBlock(nn.Module):
    def __init__(self, dim, rates=(2, 4, 8, 16)):
        super().__init__()
        self.rates = rates
        for i, rate in enumerate(rates):
            setattr(self, f"block{i:02d}", nn.Sequential(
                nn.ReflectionPad2d(rate),
                nn.Conv2d(dim, dim // 4, 3, padding=0, dilation=rate),
                nn.ReLU(True),
            ))
        self.fuse = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, dilation=1))
        self.gate = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0, dilation=1))

    def forward(self, x):
        out = torch.cat([getattr(self, f"block{i:02d}")(x) for i in range(len(self.rates))], dim=1)
        out = self.fuse(out)
        mask = torch.sigmoid(_aot_layer_norm_pnnx(self.gate(x)))
        return x * (1.0 - mask) + out * mask


class AOTGenerator(nn.Module):
    def __init__(self, in_ch=4, out_ch=3, ch=32):
        super().__init__()
        self.head = nn.Sequential(
            _GatedWSConvPadded(in_ch, ch, 3, stride=1),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSConvPadded(ch, ch * 2, 4, stride=2),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSConvPadded(ch * 2, ch * 4, 4, stride=2),
        )
        self.body_conv = nn.Sequential(*[_AOTBlock(ch * 4) for _ in range(10)])
        self.tail = nn.Sequential(
            _GatedWSConvPadded(ch * 4, ch * 4, 3, 1),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSConvPadded(ch * 4, ch * 4, 3, 1),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSTransposeConvPadded(ch * 4, ch * 2, 4, 2),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSTransposeConvPadded(ch * 2, ch, 4, 2),
            _LambdaLayer(_aot_relu_nf),
            _GatedWSConvPadded(ch, out_ch, 3, stride=1),
        )

    def forward(self, img, mask):
        x = torch.cat([mask, img], dim=1)
        x = self.tail(self.body_conv(self.head(x)))
        return torch.clamp(x, -1.0, 1.0)


def _sample_aot_inputs(side: int) -> tuple[torch.Tensor, torch.Tensor]:
    demo = ENGINE_ROOT / "app-sandbox/src/main/assets/test/demo03.png"
    if demo.exists():
        pil = Image.open(demo).convert("RGB").resize((side, side), Image.BILINEAR)
        arr = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1.0
        page = torch.from_numpy(arr.copy())
    else:
        g = torch.linspace(-1.0, 1.0, side)
        page = (g[None, :] * g[:, None]).expand(1, 3, side, side).clone()
    mask = torch.zeros(1, 1, side, side)
    mask[:, :, side // 5 : side // 3, side // 6 : side // 2] = 1.0
    return page * (1.0 - mask), mask


def export_aot_1024(art_dir: Path, aidoku_res: Path, work_dir: Path, out_dir: Path) -> dict:
    print("\n=== [2/5] Exporting S7 AOT-1024 -> aot_1024 ===")
    sf_path = ensure_upstream(art_dir, AOT_REPO, "model.safetensors")
    model = AOTGenerator().eval()
    model.load_state_dict(load_file(str(sf_path)), strict=True)

    img1024, mask1024 = _sample_aot_inputs(1024)
    with torch.inference_mode():
        ref1024 = model(img1024, mask1024).numpy()

    cm_pkg = aidoku_res / "AOT-1024-FP16.mlpackage"
    coreml_metrics = None
    if cm_pkg.exists():
        cm = ct.models.MLModel(str(cm_pkg), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        cm_out = cm.predict({"masked_image": img1024.numpy(), "mask": mask1024.numpy()})["raw_rgb"]
        coreml_metrics = diff_metrics(ref1024, cm_out)
        assert coreml_metrics["mean_abs"] < 2e-2, f"AOT PyTorch vs CoreML mismatch: {coreml_metrics}"

    wdir = work_dir / "aot_1024"
    wdir.mkdir(parents=True, exist_ok=True)
    stem = "aot_1024"
    pt_path = wdir / f"{stem}.pt"
    # AOTGenerator is 100% fully-convolutional (with constant Bessel 65536/65535 above);
    # tracing at 512 produces the identical graph 4x faster and runs at 1024/768/512 cleanly.
    img_trace, mask_trace = _sample_aot_inputs(512)
    with torch.inference_mode():
        traced = torch.jit.trace(model, (img_trace, mask_trace))
        traced.save(str(pt_path))
    pnnx.convert(str(pt_path), inputs=[img_trace, mask_trace], fp16=True, optlevel=2, device="cpu")
    param, binf = clean_pnnx_intermediates(wdir, stem, out_dir)

    # Verify JNI blob contract (in0=img, in1=mask, out0=output)
    lines = [l.split() for l in param.read_text().splitlines()[2:] if l.strip()]
    inputs = [l[1] for l in lines if l[0] == "Input"]
    out0_layers = [l[1] for l in lines if "out0" in l]
    assert inputs == ["in0", "in1"] and len(out0_layers) == 1, f"Bad AOT blob contract: {inputs} / {out0_layers}"

    ncnn_parity = {}
    for s in (1024, 768):
        img_s, mask_s = _sample_aot_inputs(s)
        with torch.inference_mode():
            ref_s = model(img_s, mask_s)[0].numpy()
        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        net.load_param(str(param))
        net.load_model(str(binf))
        im_np = np.ascontiguousarray(img_s[0].numpy())
        mk_np = np.ascontiguousarray(mask_s[0].numpy())
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(im_np))
        ex.input("in1", ncnn.Mat(mk_np))
        rc, out = ex.extract("out0")
        assert rc == 0, f"AOT ncnn extract failed at s={s} rc={rc}"
        got_s = np.array(out).reshape(3, s, s).copy()
        del ex
        net.clear()
        m = diff_metrics(ref_s, got_s)
        assert m["mean_abs"] < 2e-2, f"AOT NCNN parity failed at s={s}: {m}"
        ncnn_parity[str(s)] = m

    print(f"  ✓ aot_1024 OK ({param.stat().st_size:,} B + {binf.stat().st_size:,} B) 1024 mean_abs={ncnn_parity['1024']['mean_abs']:.5f}")
    return {
        "source_safetensors_sha256": sha256_file(sf_path),
        "param": param.name, "param_size": param.stat().st_size, "param_sha256": sha256_file(param),
        "bin": binf.name, "bin_size": binf.stat().st_size, "bin_sha256": sha256_file(binf),
        "coreml_vs_torch_1024": coreml_metrics,
        "torch_vs_ncnn": ncnn_parity,
    }


# ---------------------------------------------------------------------------
# 3 & 4. S2 & S3: PP-OCRv6-Manga v0.3 Det & Rec -> manga_det_v03, manga_rec_v03
# ---------------------------------------------------------------------------
def prepare_ppocr_onnx(onnx_path: Path) -> onnx.ModelProto:
    model = onnx.load(str(onnx_path))
    initializers = {v.name for v in model.graph.initializer}
    outputs = {v.name for v in model.graph.output}
    aliases = {}
    retained = []
    for node in model.graph.node:
        for i, name in enumerate(node.input):
            node.input[i] = aliases.get(name, name)
        if node.op_type == "Identity" and node.input[0] in initializers and node.output[0] not in outputs:
            aliases[node.output[0]] = node.input[0]
            continue
        # Rewrite 2x2 stride-1 SAME_UPPER Conv/MaxPool to explicit constant pads [0, 0, 1, 1].
        # Note: MaxPool.0 follows ReLU (>=0), so standard zero-padded MaxPool2d is exact and avoids CPU -inf NaNs.
        auto_pad = None
        kshape = None
        strides = None
        new_attrs = []
        for a in node.attribute:
            if a.name == "auto_pad":
                auto_pad = a.s
            else:
                if a.name == "kernel_shape":
                    kshape = list(a.ints)
                elif a.name == "strides":
                    strides = list(a.ints)
                new_attrs.append(a)
        if auto_pad == b"SAME_UPPER":
            if kshape != [2, 2] or strides != [1, 1]:
                raise ValueError(f"Unexpected SAME_UPPER on {node.op_type} {node.name}: k={kshape} s={strides}")
            new_attrs.append(helper.make_attribute("pads", [0, 0, 1, 1]))
            del node.attribute[:]
            node.attribute.extend(new_attrs)
        retained.append(node)
    del model.graph.node[:]
    model.graph.node.extend(retained)
    return _rewrite_ppocr_rec_rank4(model)


def _rewrite_ppocr_rec_rank4(model: onnx.ModelProto) -> onnx.ModelProto:
    """
    PP-OCRv6-Manga-Rec SVTRv2 neck exports QKV attention via 5D `[1, T, 3, 8, 15] -> permute(2,0,3,1,4) -> Slice -> Squeeze(0)`
    (which puts dim0=3 != batch 1 and dynamic-axes Squeeze that pnnx leaves as `pnnx.Expression` + `torch.squeeze`),
    plus a 4D tail `Reshape([1,1,T,120]) -> Transpose(0,3,1,2) -> Add(swish) -> Squeeze(2) -> Transpose(0,2,1)`.
    Rewrite both into mathematically identical <=4D batch-first ops with zero Squeeze nodes.
    """
    node_names = {n.name for n in model.graph.node}
    if "Transpose.1" not in node_names or "Squeeze.7" not in node_names:
        return model

    from onnx import TensorProto, numpy_helper

    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([1, -1, 8, 15], dtype=np.int64), name="_yomitori_shape_1_t_8_15"),
        numpy_helper.from_array(np.array([1, 120, -1], dtype=np.int64), name="_yomitori_shape_1_120_t"),
        numpy_helper.from_array(np.array([0.25819888710975647], dtype=np.float32), name="_yomitori_q_scale"),
    ])

    def qkv_rank4_nodes(tag: str, x_in: str, q_scaled_out: str, kt_out: str, v_out: str) -> list[onnx.NodeProto]:
        q3, k3, v3 = f"_{tag}_q3", f"_{tag}_k3", f"_{tag}_v3"
        q4, k4, v4 = f"_{tag}_q4", f"_{tag}_k4", f"_{tag}_v4"
        qt = f"_{tag}_qt"
        return [
            helper.make_node("Split", [x_in], [q3, k3, v3], name=f"_{tag}_split", axis=2),
            helper.make_node("Reshape", [q3, "_yomitori_shape_1_t_8_15"], [q4], name=f"_{tag}_rq"),
            helper.make_node("Transpose", [q4], [qt], name=f"_{tag}_tq", perm=[0, 2, 1, 3]),
            helper.make_node("Mul", [qt, "_yomitori_q_scale"], [q_scaled_out], name=f"_{tag}_sq"),
            helper.make_node("Reshape", [k3, "_yomitori_shape_1_t_8_15"], [k4], name=f"_{tag}_rk"),
            helper.make_node("Transpose", [k4], [kt_out], name=f"_{tag}_tk", perm=[0, 2, 3, 1]),
            helper.make_node("Reshape", [v3, "_yomitori_shape_1_t_8_15"], [v4], name=f"_{tag}_rv"),
            helper.make_node("Transpose", [v4], [v_out], name=f"_{tag}_tv", perm=[0, 2, 1, 3]),
        ]

    drop_qkv0 = {
        "Reshape.57", "Transpose.1", "Slice.4", "Squeeze.1", "Identity.155", "Mul.54", "Add.164", "Identity.157",
        "Slice.6", "Squeeze.2", "Slice.8", "Squeeze.3", "Transpose.2",
    }
    drop_qkv1 = {
        "Reshape.63", "Transpose.4", "Slice.12", "Squeeze.4", "Identity.178", "Mul.61", "Add.186", "Identity.180",
        "Slice.14", "Squeeze.5", "Slice.16", "Squeeze.6", "Transpose.5",
    }
    drop_tail = {"Reshape.73", "Transpose.7", "Add.206", "Identity.209", "Squeeze.7", "Transpose.8"}

    new_nodes = []
    for n in model.graph.node:
        if n.name == "Reshape.57":
            new_nodes.extend(qkv_rank4_nodes("attn0", "p2o.pd_op.add.66.0", "p2o.pd_op.scale.0.0", "p2o.pd_op.transpose.2.0", "p2o.pd_op.slice.3.0"))
        elif n.name in drop_qkv0:
            continue
        elif n.name == "Reshape.63":
            new_nodes.extend(qkv_rank4_nodes("attn1", "p2o.pd_op.add.72.0", "p2o.pd_op.scale.1.0", "p2o.pd_op.transpose.5.0", "p2o.pd_op.slice.6.0"))
        elif n.name in drop_qkv1:
            continue
        elif n.name == "Reshape.73":
            new_nodes.extend([
                helper.make_node("Reshape", ["p2o.pd_op.swish.0.0", "_yomitori_shape_1_120_t"], ["_tail_swish_3d"], name="_tail_r"),
                helper.make_node("Transpose", ["_tail_swish_3d"], ["_tail_swish_t_120"], name="_tail_t", perm=[0, 2, 1]),
                helper.make_node("Add", ["p2o.pd_op.layer_norm.4.0", "_tail_swish_t_120"], ["p2o.pd_op.transpose.8.0"], name="_tail_add"),
            ])
        elif n.name in drop_tail:
            continue
        else:
            new_nodes.append(n)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model


class _DynamicShape(nn.Module):
    def __init__(self, start=0, end=None):
        super().__init__()
        self.start = start
        self.end = end

    def forward(self, x):
        return torch._shape_as_tensor(x)[self.start : self.end]


def _preserve_dynamic_shape(core: nn.Module):
    from onnx2torch.node_converters.pad import OnnxPadStatic
    from onnx2torch.node_converters.shape import OnnxShape

    for name, module in list(core.named_modules()):
        if isinstance(module, OnnxShape):
            parent_name, _, leaf = name.rpartition(".")
            parent = core.get_submodule(parent_name) if parent_name else core
            setattr(parent, leaf, _DynamicShape(module._start, module._end))
        elif isinstance(module, OnnxPadStatic) and not np.isfinite(float(module.constant_value)):
            # onnx2torch pads asymmetric MaxPool with -inf, which pnnx serializes as `5=-inf`
            # (rejected by NCNN ParamDict). -65000.0 is finite in both FP16 (max 65504) and FP32.
            module.constant_value = -65000.0


def export_manga_det(art_dir: Path, work_dir: Path, out_dir: Path) -> dict:
    print("\n=== [3/5] Exporting S2 PP-OCRv6-Manga-Det -> manga_det_v03 ===")
    onnx_path = ensure_upstream(art_dir, PPOCR_REPO, "det/manga_det_v0.3.onnx", PPOCR_REV, DET_SHA256)
    core = onnx2torch.convert(prepare_ppocr_onnx(onnx_path)).eval()
    _preserve_dynamic_shape(core)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261213)
    test_shapes = [(1, 3, 64, 96), (1, 3, 256, 384), (1, 3, 768, 1120), (1, 3, 512, 512)]

    with torch.inference_mode():
        for s in test_shapes:
            x = rng.normal(0.0, 0.5, size=s).astype(np.float32)
            ref = sess.run(None, {"x": x})[0]
            got = core(torch.from_numpy(x)).numpy()
            m = diff_metrics(ref, got)
            assert m["max_abs"] < 5e-4, f"Det ORT vs Torch mismatch at {s}: {m}"

    wdir = work_dir / "manga_det_v03"
    wdir.mkdir(parents=True, exist_ok=True)
    stem = "manga_det_v03"
    pt_path = wdir / f"{stem}.pt"
    x0 = torch.randn(1, 3, 128, 192)
    x1 = torch.randn(1, 3, 768, 1120)
    with torch.inference_mode():
        traced = torch.jit.trace(core, x0, check_trace=False)
        traced.save(str(pt_path))
    pnnx.convert(str(pt_path), inputs=[x0], inputs2=[x1], fp16=True, optlevel=2, device="cpu")
    param, binf = clean_pnnx_intermediates(wdir, stem, out_dir)

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.load_param(str(param))
    net.load_model(str(binf))

    ncnn_parity = []
    for s in test_shapes:
        x = np.ascontiguousarray(rng.normal(0.0, 0.5, size=s).astype(np.float32))
        ref = sess.run(None, {"x": x})[0][0]  # [1, H, W]
        x_in = np.ascontiguousarray(x[0])
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x_in))
        rc, out = ex.extract("out0")
        assert rc == 0, f"Det ncnn extract failed at {s} rc={rc}"
        got = np.array(out).reshape(1, s[2], s[3]).copy()
        del ex
        m = diff_metrics(ref, got)
        assert m["max_abs"] < 3e-2 and m["mean_abs"] < 3e-3, f"Det NCNN parity failed at {s}: {m}"
        ncnn_parity.append(m)
    net.clear()
    print(f"  ✓ manga_det_v03 OK ({param.stat().st_size:,} B + {binf.stat().st_size:,} B) max_abs={max(m['max_abs'] for m in ncnn_parity):.4e}")
    return {
        "source_onnx_sha256": DET_SHA256,
        "param": param.name, "param_size": param.stat().st_size, "param_sha256": sha256_file(param),
        "bin": binf.name, "bin_size": binf.stat().st_size, "bin_sha256": sha256_file(binf),
        "ort_vs_ncnn": ncnn_parity,
    }


def write_rec_mixed_param(src_param: Path, dst_param: Path) -> Path:
    """
    Create mixed-precision param for ARMv8.2 asimdhp (CNN stem in FP16, SVTR transformer + head in FP32 `31=7`).
    CRITICAL INVARIANT (see export_ocr_ncnn.py): every input blob of every `31=7`-masked layer MUST come from
    either another `31=7`-masked layer or an unmasked `Cast 0=2 1=1` (fp16 -> fp32) layer, including skip-connections
    from the CNN stem (e.g. SVTRv2 shortcut `v_325 * v_326` feeding into the tail Reshape/Add).
    Shares the exact same `.ncnn.bin`.
    """
    lines = src_param.read_text(encoding="utf-8").splitlines()
    n_layer, n_blob = (int(v) for v in lines[1].split())
    parsed = []
    after_cnn = False
    for line in lines[2:]:
        f = line.split()
        if not f:
            continue
        typ, name, n_in, n_out = f[0], f[1], int(f[2]), int(f[3])
        ins = f[4 : 4 + n_in]
        outs = f[4 + n_in : 4 + n_in + n_out]
        attrs = f[4 + n_in + n_out :]
        if not after_cnn and typ in ("Squeeze", "Reshape", "Permute", "LayerNorm"):
            after_cnn = True
        mask = after_cnn and typ != "Input"
        parsed.append([typ, name, ins, outs, attrs, mask])

    # Propagate: if an unmasked Split feeds any masked consumer AND any unmasked consumer, keep Split unmasked
    # and cast only the branch going into masked consumers. Track fp32_blobs produced by masked layers or Cast.
    fp32_blobs: set[str] = set()
    cast_map: dict[str, str] = {}
    out_lines: list[str] = []
    masked_count = 0

    for typ, name, ins, outs, attrs, mask in parsed:
        if mask:
            new_ins = []
            for b in ins:
                if b in fp32_blobs:
                    new_ins.append(b)
                else:
                    if b not in cast_map:
                        cast_blob = f"{b}_fp32"
                        out_lines.append(f"Cast                     cast_{b}_fp32            1 1 {b} {cast_blob} 0=2 1=1")
                        cast_map[b] = cast_blob
                        fp32_blobs.add(cast_blob)
                        n_layer += 1
                        n_blob += 1
                    new_ins.append(cast_map[b])
            ins = new_ins
            attrs = attrs + ["31=7"]
            masked_count += 1
            fp32_blobs.update(outs)
        attr_str = (" " + " ".join(attrs)) if attrs else ""
        io_str = " ".join(ins + outs)
        out_lines.append(f"{typ:<24} {name:<24} {len(ins)} {len(outs)} {io_str}{attr_str}")

    # Audit invariant on emitted text
    verified_fp32: set[str] = set()
    for line in out_lines:
        f = line.split()
        typ, n_in, n_out = f[0], int(f[2]), int(f[3])
        ins = f[4 : 4 + n_in]
        outs = f[4 + n_in : 4 + n_in + n_out]
        attrs = set(f[4 + n_in + n_out :])
        if typ == "Cast" and "0=2" in attrs and "1=1" in attrs and "31=7" not in attrs:
            verified_fp32.update(outs)
        elif "31=7" in attrs:
            for b in ins:
                if b not in verified_fp32:
                    raise ValueError(f"Mixed-param safety violation on {f[1]}: input {b} is not FP32-cast")
            verified_fp32.update(outs)

    dst_param.write_text("\n".join([lines[0], f"{n_layer} {n_blob}"] + out_lines) + "\n", encoding="utf-8")
    print(f"  ✓ {dst_param.name} ({masked_count} sequence layers marked 31=7, {len(cast_map)} Cast guards verified)")
    return dst_param


def export_manga_rec(art_dir: Path, work_dir: Path, out_dir: Path) -> dict:
    print("\n=== [4/5] Exporting S3 PP-OCRv6-Manga-Rec -> manga_rec_v03 ===")
    onnx_path = ensure_upstream(art_dir, PPOCR_REPO, "rec/manga_rec_v0.3.onnx", PPOCR_REV, REC_SHA256)
    core = onnx2torch.convert(prepare_ppocr_onnx(onnx_path)).eval()
    _preserve_dynamic_shape(core)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(20261213)
    test_widths = [32, 64, 127, 160, 320, 333, 640, 641, 1200, 2400]

    with torch.inference_mode():
        for w in [32, 127, 320, 641]:
            x = rng.uniform(-1.0, 1.0, size=(1, 3, 48, w)).astype(np.float32)
            ref = sess.run(None, {"x": x})[0]
            got = core(torch.from_numpy(x)).numpy()
            expect_t = (w + 3) // 8
            assert ref.shape == (1, expect_t, 19055), f"Unexpected T at W={w}: {ref.shape} != {(1, expect_t, 19055)}"
            m = diff_metrics(ref, got)
            assert m["max_abs"] < 5e-4, f"Rec ORT vs Torch mismatch at W={w}: {m}"

    wdir = work_dir / "manga_rec_v03"
    wdir.mkdir(parents=True, exist_ok=True)
    stem = "manga_rec_v03"
    pt_path = wdir / f"{stem}.pt"
    x0 = torch.randn(1, 3, 48, 160)
    x1 = torch.randn(1, 3, 48, 640)
    with torch.inference_mode():
        traced = torch.jit.trace(core, x0, check_trace=False)
        traced.save(str(pt_path))
    pnnx.convert(str(pt_path), inputs=[x0], inputs2=[x1], fp16=True, optlevel=2, device="cpu")
    param, binf = clean_pnnx_intermediates(wdir, stem, out_dir)
    mixed_param = write_rec_mixed_param(param, out_dir / f"{stem}_mixed.ncnn.param")

    net = ncnn.Net()
    net.opt.use_vulkan_compute = False
    net.opt.use_fp16_packed = False
    net.opt.use_fp16_storage = False
    net.opt.use_fp16_arithmetic = False
    net.load_param(str(param))
    net.load_model(str(binf))

    ncnn_parity = []
    for w in test_widths:
        x = np.ascontiguousarray(rng.uniform(-1.0, 1.0, size=(1, 3, 48, w)).astype(np.float32))
        ref = sess.run(None, {"x": x})[0][0]  # [T, 19055]
        expect_t = (w + 3) // 8
        x_in = np.ascontiguousarray(x[0])
        ex = net.create_extractor()
        ex.input("in0", ncnn.Mat(x_in))
        rc, out = ex.extract("out0")
        assert rc == 0, f"Rec ncnn extract failed at W={w} rc={rc}"
        got = np.array(out).reshape(expect_t, 19055).copy()
        del ex
        m = diff_metrics(ref, got)
        argmax_agree = float((ref.argmax(axis=1) == got.argmax(axis=1)).mean())
        m["width"] = w
        m["time_steps"] = expect_t
        m["argmax_agreement"] = argmax_agree
        assert m["max_abs"] < 2e-2 and argmax_agree >= 0.98, f"Rec NCNN parity failed at W={w}: {m}"
        ncnn_parity.append(m)
    net.clear()
    print(f"  ✓ manga_rec_v03 OK ({param.stat().st_size:,} B + {binf.stat().st_size:,} B) widths={test_widths} min_argmax_agree={min(m['argmax_agreement'] for m in ncnn_parity):.4f}")
    return {
        "source_onnx_sha256": REC_SHA256,
        "param": param.name, "param_size": param.stat().st_size, "param_sha256": sha256_file(param),
        "mixed_param": mixed_param.name, "mixed_param_size": mixed_param.stat().st_size, "mixed_param_sha256": sha256_file(mixed_param),
        "bin": binf.name, "bin_size": binf.stat().st_size, "bin_sha256": sha256_file(binf),
        "ort_vs_ncnn": ncnn_parity,
    }


# ---------------------------------------------------------------------------
# 5. S1: KoharuHighres648FP16 -> koharu_rfdetr_648.ncnn.{param,bin}
# ---------------------------------------------------------------------------
class _Rank4Batch1DinoBackbone(nn.Module):
    """
    Strictly <=4D, batch=1 equivalent of WindowedDinov2WithRegistersBackbone at fixed 648x648 (54x54 patches, 2x2 windows).
    Eliminates 5D permutes, batch=num_windows^2>1 reshaping, and PyTorch 2.15 SDPA pass_level1 crashes.
    """

    def __init__(self, orig: nn.Module, height: int, width: int):
        super().__init__()
        c = orig.config
        self.patch_size = c.patch_size
        self.nw = c.num_windows
        self.nw_sq = self.nw * self.nw
        self.num_reg = c.num_register_tokens
        self.hp = height // self.patch_size
        self.wp = width // self.patch_size
        self.hp_w = self.hp // self.nw
        self.wp_w = self.wp // self.nw
        self.tpix_w = self.hp_w * self.wp_w
        self.twin = 1 + self.num_reg + self.tpix_w
        self.hidden_size = c.hidden_size
        self.num_heads = c.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.window_set = set(c.window_block_indexes)
        self.stage_names = list(orig.stage_names)
        self.out_features = set(orig.out_features)
        self.patch_conv = orig.embeddings.patch_embeddings.projection

        with torch.no_grad():
            dummy = torch.zeros(1, 1 + self.hp * self.wp, self.hidden_size)
            pos = orig.embeddings.interpolate_pos_encoding(dummy, height, width)
            cls_pos = orig.embeddings.cls_token + pos[:, :1, :]
            pix_pos = pos[:, 1:, :].view(1, self.hp, self.wp, self.hidden_size)
            wins = [
                w.reshape(1, self.tpix_w, self.hidden_size)
                for r in pix_pos.split(self.hp_w, dim=1)
                for w in r.split(self.wp_w, dim=2)
            ]
            self.register_buffer("win_pix_pos", torch.cat(wins, dim=1))
            prefix = (
                torch.cat([cls_pos, orig.embeddings.register_tokens], dim=1)
                if self.num_reg > 0 and orig.embeddings.register_tokens is not None
                else cls_pos
            )
            self.register_buffer(
                "win_prefix",
                prefix.repeat(1, self.nw_sq, 1).view(1, self.nw_sq, 1 + self.num_reg, self.hidden_size),
            )
        self.layers = orig.encoder.layer
        self.layernorm = orig.layernorm

    def _attn(self, attn_mod: nn.Module, x: torch.Tensor, windowed: bool) -> torch.Tensor:
        sa = attn_mod.attention
        q, k, v = sa.query(x), sa.key(x), sa.value(x)
        C, H, D = self.hidden_size, self.num_heads, self.head_dim
        if windowed:
            kt = k.view(1, self.nw_sq, self.twin, C).permute(0, 1, 3, 2).reshape(1, self.nw_sq * H, D, self.twin)
            q4 = (
                (q * self.scale)
                .view(1, self.nw_sq, self.twin, C)
                .permute(0, 1, 3, 2)
                .reshape(1, self.nw_sq * H, D, self.twin)
                .permute(0, 1, 3, 2)
            )
            v4 = (
                v.view(1, self.nw_sq, self.twin, C)
                .permute(0, 1, 3, 2)
                .reshape(1, self.nw_sq * H, D, self.twin)
                .permute(0, 1, 3, 2)
            )
            ctx = torch.matmul(torch.softmax(torch.matmul(q4, kt), dim=-1), v4)
            ctx = (
                ctx.permute(0, 1, 3, 2)
                .reshape(1, self.nw_sq, C, self.twin)
                .permute(0, 1, 3, 2)
                .reshape(1, self.nw_sq * self.twin, C)
            )
        else:
            S = self.nw_sq * self.twin
            q4 = (q * self.scale).view(1, S, H, D).permute(0, 2, 1, 3)
            kt = k.view(1, S, H, D).permute(0, 2, 3, 1)
            v4 = v.view(1, S, H, D).permute(0, 2, 1, 3)
            ctx = torch.matmul(torch.softmax(torch.matmul(q4, kt), dim=-1), v4).permute(0, 2, 1, 3).reshape(1, S, C)
        return attn_mod.output.dense(ctx)

    def forward(self, img: torch.Tensor) -> list[torch.Tensor]:
        p = self.patch_conv(img).permute(0, 2, 3, 1)
        wins = [
            w.reshape(1, self.tpix_w, self.hidden_size)
            for r in p.split(self.hp_w, dim=1)
            for w in r.split(self.wp_w, dim=2)
        ]
        pix = (torch.cat(wins, dim=1) + self.win_pix_pos).view(1, self.nw_sq, self.tpix_w, self.hidden_size)
        h = torch.cat([self.win_prefix, pix], dim=2).reshape(1, self.nw_sq * self.twin, self.hidden_size)

        states = [h]
        for i, lyr in enumerate(self.layers):
            h = h + lyr.layer_scale1(self._attn(lyr.attention, lyr.norm1(h), windowed=(i in self.window_set)))
            h = h + lyr.layer_scale2(lyr.mlp(lyr.norm2(h)))
            states.append(h)

        feats = []
        for sname, st in zip(self.stage_names, states):
            if sname in self.out_features:
                y = self.layernorm(st).view(1, self.nw_sq, self.twin, self.hidden_size)[:, :, 1 + self.num_reg :, :]
                wchunks = y.split(1, dim=1)
                rows = [
                    torch.cat(
                        [wchunks[wy * self.nw + wx].reshape(1, self.hp_w, self.wp_w, self.hidden_size) for wx in range(self.nw)],
                        dim=2,
                    )
                    for wy in range(self.nw)
                ]
                feats.append(torch.cat(rows, dim=1).permute(0, 3, 1, 2).contiguous())
        return feats


class _EagerSelfAttn(nn.Module):
    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        d = mha.embed_dim
        self.num_heads = mha.num_heads
        self.head_dim = d // mha.num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = mha.out_proj
        with torch.no_grad():
            self.q_proj.weight.copy_(mha.in_proj_weight[:d])
            self.k_proj.weight.copy_(mha.in_proj_weight[d : 2 * d])
            self.v_proj.weight.copy_(mha.in_proj_weight[2 * d :])
            self.q_proj.bias.copy_(mha.in_proj_bias[:d])
            self.k_proj.bias.copy_(mha.in_proj_bias[d : 2 * d])
            self.v_proj.bias.copy_(mha.in_proj_bias[2 * d :])

    def forward(self, qk: torch.Tensor, v_in: torch.Tensor) -> torch.Tensor:
        _, n, c = qk.shape
        q = (self.q_proj(qk) * self.scale).view(1, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kt = self.k_proj(qk).view(1, n, self.num_heads, self.head_dim).permute(0, 2, 3, 1)
        v = self.v_proj(v_in).view(1, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        out = torch.matmul(torch.softmax(torch.matmul(q, kt), dim=-1), v).permute(0, 2, 1, 3).reshape(1, n, c)
        return self.out_proj(out)


def _rfdetr_proposals_54() -> tuple[np.ndarray, np.ndarray]:
    """Exact 54x54 single-level proposal grid & validity mask for RFDETRSeg2XLarge @ 648x648 (bbox_reparam=True)."""
    props = np.zeros((54 * 54, 4), dtype=np.float32)
    valid = np.zeros((54 * 54, 1), dtype=np.float32)
    for y in range(54):
        gy = (y + 0.5) / 54.0
        for x in range(54):
            gx = (x + 0.5) / 54.0
            idx = y * 54 + x
            if 0.01 < gx < 0.99 and 0.01 < gy < 0.99:
                props[idx] = (gx, gy, 0.05, 0.05)
                valid[idx, 0] = 1.0
    return props, valid


class _Rfdetr648StageA(nn.Module):
    """Encoder + MultiScaleProjector + Two-Stage Proposal Scorer (`in0 -> enc_mem, enc_prenorm, enc_scores`)."""

    def __init__(self, model: nn.Module, side: int = 648):
        super().__init__()
        self.dino = _Rank4Batch1DinoBackbone(model.backbone[0].encoder.encoder, side, side)
        self.projector = model.backbone[0].projector
        self.enc_output = model.transformer.enc_output[0]
        self.enc_output_norm = model.transformer.enc_output_norm[0]
        self.enc_out_class_embed = model.transformer.enc_out_class_embed[0]
        _, valid = _rfdetr_proposals_54()
        self.register_buffer("valid_mask", torch.from_numpy(valid)[None])  # [1, 2916, 1]

    def forward(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src = self.projector(self.dino(img))[0]  # [1, 256, 54, 54]
        enc_mem = src.flatten(2).transpose(1, 2).contiguous()  # [1, 2916, 256]
        out_mem = enc_mem * self.valid_mask
        enc_prenorm = self.enc_output(out_mem)  # [1, 2916, 256]
        enc_logits = self.enc_out_class_embed(self.enc_output_norm(enc_prenorm))  # [1, 2916, 5]
        enc_scores = enc_logits.max(dim=-1)[0]  # [1, 2916]
        return enc_mem, enc_prenorm, enc_scores


class _Rfdetr648StageB(nn.Module):
    """6-Layer Decoder + Detection Heads (`dec_mem, dec_prenorm, dec_prop -> out0=boxes, out1=logits`)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        tr = model.transformer
        dec = tr.decoder
        nq = model.num_queries
        assert nq == 300 and tr.d_model == 256 and model.lite_refpoint_refine and model.bbox_reparam
        self.nq = nq
        self.d_model = tr.d_model
        self.enc_output_norm = tr.enc_output_norm[0]
        self.enc_out_bbox_embed = tr.enc_out_bbox_embed[0]
        self.ref_point_head = dec.ref_point_head
        self.dec_norm = dec.norm
        self.bbox_embed = model.bbox_embed
        self.class_embed = model.class_embed

        with torch.no_grad():
            self.register_buffer("query_feat_init", model.query_feat.weight[:nq].unsqueeze(0).clone())
            self.register_buffer("ref_init_xy", model.refpoint_embed.weight[:nq, :2].unsqueeze(0).clone())
            self.register_buffer("ref_init_wh_exp", model.refpoint_embed.weight[:nq, 2:].exp().unsqueeze(0).clone())
            dim_half = tr.d_model // 2  # 128
            freqs = 10000.0 ** (2.0 * torch.arange(dim_half // 2, dtype=torch.float32) / float(dim_half))
            inv_freq = (2.0 * math.pi) / freqs
            self.register_buffer("inv_freq", inv_freq.view(1, 1, dim_half // 2))

        self.self_attns = nn.ModuleList([_EagerSelfAttn(lyr.self_attn) for lyr in dec.layers])
        self.norm1s = nn.ModuleList([lyr.norm1 for lyr in dec.layers])
        self.cross_attns = nn.ModuleList([lyr.cross_attn for lyr in dec.layers])
        self.norm2s = nn.ModuleList([lyr.norm2 for lyr in dec.layers])
        self.linear1s = nn.ModuleList([lyr.linear1 for lyr in dec.layers])
        self.linear2s = nn.ModuleList([lyr.linear2 for lyr in dec.layers])
        self.norm3s = nn.ModuleList([lyr.norm3 for lyr in dec.layers])

    def _sine128(self, coord: torch.Tensor) -> torch.Tensor:
        ang = coord * self.inv_freq  # [1, 300, 64]
        return torch.cat([torch.sin(ang).unsqueeze(-1), torch.cos(ang).unsqueeze(-1)], dim=-1).reshape(1, self.nq, 128)

    def _deform_attn_1lvl(self, ca: nn.Module, q: torch.Tensor, center4: torch.Tensor, hsize4: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        # Strictly <=4D with dim0 == 1 everywhere (n_levels=1, n_heads=16, head_dim=16, n_points=2, H=W=54)
        n_heads = ca.n_heads
        head_dim = self.d_model // n_heads
        n_pts = ca.n_points
        val_all = ca.value_proj(mem).transpose(1, 2).reshape(1, self.d_model, 54, 54)
        val_heads = val_all.split(head_dim, dim=1)
        off_heads = ca.sampling_offsets(q).split(n_pts * 2, dim=2)
        w_heads = torch.softmax(ca.attention_weights(q).view(1, self.nq, n_heads, n_pts), dim=-1).permute(0, 2, 1, 3).split(1, dim=1)
        outs = []
        for vh, oh, wh in zip(val_heads, off_heads, w_heads):
            grid = (center4 + oh.view(1, self.nq, n_pts, 2) * hsize4) * 2.0 - 1.0  # [1, 300, 2, 2]
            samp = F.grid_sample(vh, grid, mode="bilinear", padding_mode="zeros", align_corners=False)  # [1, 16, 300, 2]
            outs.append((samp * wh).sum(dim=-1))  # [1, 16, 300]
        merged = torch.cat(outs, dim=1).transpose(1, 2).contiguous()  # [1, 300, 256]
        return ca.output_proj(merged)

    def forward(self, enc_mem: torch.Tensor, sel_prenorm: torch.Tensor, sel_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tgt_ts = self.enc_output_norm(sel_prenorm)
        d_xy, d_wh = self.enc_out_bbox_embed(tgt_ts).split(2, dim=-1)
        p_xy, p_wh = sel_prop.split(2, dim=-1)
        ts_xy = d_xy * p_wh + p_xy
        ts_wh = torch.exp(d_wh) * p_wh

        ref_xy = self.ref_init_xy * ts_wh + ts_xy
        ref_wh = self.ref_init_wh_exp * ts_wh
        cx, cy = ref_xy.split(1, dim=-1)
        cw, ch = ref_wh.split(1, dim=-1)
        # Note RF-DETR sine embedding order is (y, x, w, h)!
        sine = torch.cat([self._sine128(cy), self._sine128(cx), self._sine128(cw), self._sine128(ch)], dim=-1)
        query_pos = self.ref_point_head(sine)

        center4 = ref_xy.view(1, self.nq, 1, 2)
        hsize4 = (ref_wh * 0.25).view(1, self.nq, 1, 2)  # 0.5 / n_points (n_points == 2)

        tgt = self.query_feat_init
        for sa, n1, ca, n2, l1, l2, n3 in zip(
            self.self_attns, self.norm1s, self.cross_attns, self.norm2s, self.linear1s, self.linear2s, self.norm3s
        ):
            tgt = n1(tgt + sa(tgt + query_pos, tgt))
            tgt = n2(tgt + self._deform_attn_1lvl(ca, tgt + query_pos, center4, hsize4, enc_mem))
            tgt = n3(tgt + l2(F.relu(l1(tgt))))

        hs = self.dec_norm(tgt)
        bd_xy, bd_wh = self.bbox_embed(hs).split(2, dim=-1)
        pred_boxes = torch.cat([bd_xy * ref_wh + ref_xy, torch.exp(bd_wh) * ref_wh], dim=-1)
        pred_logits = self.class_embed(hs)
        return pred_boxes, pred_logits


def _merge_ncnn_subgraphs(
    param_a: Path,
    bin_a: Path,
    map_a: dict[str, str],
    param_b: Path,
    bin_b: Path,
    map_b: dict[str, str],
    dst_param: Path,
    dst_bin: Path,
):
    """Merge two self-contained NCNN subgraphs into a single `.ncnn.param` + `.ncnn.bin` loadable by one `ncnn::Net`."""
    raw_a = bin_a.read_bytes()
    raw_b = bin_b.read_bytes()
    if len(raw_a) % 4 != 0:
        raise ValueError(f"Expected 4-byte aligned Stage A bin, got {len(raw_a)} bytes")

    def rewrite_lines(src: Path, prefix: str, io_map: dict[str, str]) -> tuple[int, int, list[str]]:
        lines = [l for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
        nl, nb = (int(v) for v in lines[1].split())
        out = []
        for line in lines[2:]:
            f = line.split()
            typ, name, n_in, n_out = f[0], f[1], int(f[2]), int(f[3])
            ins = [io_map.get(b, f"{prefix}_{b}") for b in f[4 : 4 + n_in]]
            outs = [io_map.get(b, f"{prefix}_{b}") for b in f[4 + n_in : 4 + n_in + n_out]]
            attrs = f[4 + n_in + n_out :]
            new_name = io_map.get(name, f"{prefix}_{name}") if typ == "Input" else f"{prefix}_{name}"
            attr_s = (" " + " ".join(attrs)) if attrs else ""
            io_s = " ".join(ins + outs)
            out.append(f"{typ:<24} {new_name:<24} {n_in} {n_out} {io_s}{attr_s}")
        return nl, nb, out

    la, ba, lines_a = rewrite_lines(param_a, "a", map_a)
    lb, bb, lines_b = rewrite_lines(param_b, "b", map_b)
    dst_param.write_text("\n".join(["7767517", f"{la + lb} {ba + bb}"] + lines_a + lines_b) + "\n", encoding="utf-8")
    dst_bin.write_bytes(raw_a + raw_b)
    audit_ncnn_param(dst_param)


def _select_top300_proposals(scores_1d: np.ndarray, prenorm_2d: np.ndarray, props_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Exact tie-breaking match with torch.topk(..., sorted=True): score descending, index ascending
    order = np.lexsort((np.arange(scores_1d.shape[0]), -scores_1d))[:300]
    return np.ascontiguousarray(prenorm_2d[order]), np.ascontiguousarray(props_2d[order])


def _decode_rfdetr_regions(boxes_1_300_4: np.ndarray, logits_1_300_5: np.ndarray) -> list[tuple[int, float, np.ndarray]]:
    """Exact Aidoku S1 top-160 (query, class) decoder with class floors [text=0.25, sfx=0.20, weak_balloon=0.05, frame=0.50]."""
    boxes = boxes_1_300_4[0]
    probs = 1.0 / (1.0 + np.exp(-logits_1_300_5[0, :, :4].astype(np.float64)))
    flat = probs.reshape(-1)
    top160 = np.argsort(-flat, kind="stable")[:160]
    floors = (0.25, 0.20, 0.05, 0.50)
    out = []
    for idx in top160:
        q, c = divmod(int(idx), 4)
        sc = float(probs[q, c])
        if sc >= floors[c]:
            cx, cy, w, h = (float(v) for v in boxes[q])
            xyxy = np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)
            out.append((c, sc, xyxy))
    return out


def _region_set_parity(ref_regs: list[tuple[int, float, np.ndarray]], got_regs: list[tuple[int, float, np.ndarray]]) -> dict:
    """Order-invariant DETR detection parity (since tied -12 logit background proposals can permute raw query slot IDs)."""
    used = set()
    ious = []
    score_diffs = []
    for rc, rs, rbox in ref_regs:
        best_j = -1
        best_iou = -1.0
        for j, (gc, gs, gbox) in enumerate(got_regs):
            if j in used or gc != rc:
                continue
            ix0, iy0 = max(rbox[0], gbox[0]), max(rbox[1], gbox[1])
            ix1, iy1 = min(rbox[2], gbox[2]), min(rbox[3], gbox[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            area_r = max(0.0, rbox[2] - rbox[0]) * max(0.0, rbox[3] - rbox[1])
            area_g = max(0.0, gbox[2] - gbox[0]) * max(0.0, gbox[3] - gbox[1])
            iou = inter / max(1e-9, area_r + area_g - inter)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= 0.90:
            used.add(best_j)
            ious.append(best_iou)
            score_diffs.append(abs(rs - got_regs[best_j][1]))
    matched = len(ious)
    return {
        "ref_count": len(ref_regs),
        "got_count": len(got_regs),
        "matched": matched,
        "recall": float(matched / max(1, len(ref_regs))),
        "precision": float(matched / max(1, len(got_regs))),
        "mean_iou": float(np.mean(ious)) if ious else 1.0,
        "min_iou": float(np.min(ious)) if ious else 1.0,
        "mean_score_abs": float(np.mean(score_diffs)) if score_diffs else 0.0,
        "max_score_abs": float(np.max(score_diffs)) if score_diffs else 0.0,
    }


def export_koharu_rfdetr(art_dir: Path, aidoku_res: Path, work_dir: Path, out_dir: Path) -> dict:
    print("\n=== [5/5] Exporting S1 Koharu RF-DETR 648 -> koharu_rfdetr_648 ===")
    from rfdetr import RFDETRSeg2XLarge

    weights = ensure_upstream(art_dir, KOHARU_REPO, "model.safetensors", KOHARU_REV, KOHARU_SHA256)
    side = 648

    detector = RFDETRSeg2XLarge(
        pretrain_weights=None,
        resolution=1920,
        positional_encoding_size=160,
        num_select=160,
        num_classes=4,
        device="cpu",
    )
    model = detector.model.model.cpu().eval()
    load_res = model.load_state_dict(load_file(str(weights), device="cpu"), strict=False)
    if (set(load_res.missing_keys) - {"_kp_active_mask"}) or load_res.unexpected_keys:
        raise ValueError(
            f"Unexpected RF-DETR state_dict mismatch: missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}"
        )
    pos_shape = list(model.backbone[0].encoder.encoder.embeddings.position_embeddings.shape)
    assert pos_shape == [1, 25601, 384], f"Unexpected position_embeddings shape: {pos_shape}"
    model.backbone[0].encoder.shape = (side, side)
    detector.model.resolution = side
    detector.model_config.resolution = side
    model.segmentation_head = None

    demo = ENGINE_ROOT / "app-sandbox/src/main/assets/test/demo03.png"
    pil = Image.open(demo).convert("RGB")
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    x = TF.normalize(TF.resize(TF.to_tensor(pil), [side, side], antialias=True), mean, std)[None]

    with torch.inference_mode():
        stock_out = model(x)
        stock_boxes = stock_out["pred_boxes"].numpy()
        stock_logits = stock_out["pred_logits"].numpy()
        del stock_out
    stock_regs = _decode_rfdetr_regions(stock_boxes, stock_logits)

    stage_a = _Rfdetr648StageA(model, side).eval()
    stage_b = _Rfdetr648StageB(model).eval()
    props_54, _ = _rfdetr_proposals_54()

    with torch.inference_mode():
        mem_t, pre_t, sc_t = stage_a(x)
        sel_pre_np, sel_prop_np = _select_top300_proposals(sc_t[0].numpy(), pre_t[0].numpy(), props_54)
        sel_pre_t = torch.from_numpy(sel_pre_np)[None]
        sel_prop_t = torch.from_numpy(sel_prop_np)[None]
        exp_boxes, exp_logits = stage_b(mem_t, sel_pre_t, sel_prop_t)
        pt_reg_parity = _region_set_parity(stock_regs, _decode_rfdetr_regions(exp_boxes.numpy(), exp_logits.numpy()))
        assert pt_reg_parity["recall"] == 1.0 and pt_reg_parity["precision"] == 1.0 and pt_reg_parity["mean_iou"] > 0.995 and pt_reg_parity["min_iou"] > 0.98, (
            f"Two-stage rank-4 rewrite altered decoded regions: {pt_reg_parity}"
        )
        print(
            f"  Two-stage rank-4 PyTorch vs stock PyTorch: {pt_reg_parity['matched']}/{pt_reg_parity['ref_count']} regions "
            f"min_iou={pt_reg_parity['min_iou']:.5f} max_score_abs={pt_reg_parity['max_score_abs']:.5f}"
        )

        wdir_a = work_dir / "koharu_rfdetr_648_a"
        wdir_b = work_dir / "koharu_rfdetr_648_b"
        wdir_a.mkdir(parents=True, exist_ok=True)
        wdir_b.mkdir(parents=True, exist_ok=True)
        pt_a = wdir_a / "stage_a.pt"
        pt_b = wdir_b / "stage_b.pt"
        torch.jit.trace(stage_a, x, check_trace=False).save(str(pt_a))
        torch.jit.trace(stage_b, (mem_t, sel_pre_t, sel_prop_t), check_trace=False).save(str(pt_b))

    del detector, model, stage_a, stage_b
    pnnx.convert(str(pt_a), inputs=[x], fp16=True, optlevel=2, device="cpu")
    pnnx.convert(str(pt_b), inputs=[mem_t, sel_pre_t, sel_prop_t], fp16=True, optlevel=2, device="cpu")
    pa, ba = clean_pnnx_intermediates(wdir_a, "stage_a", wdir_a)
    pb, bb = clean_pnnx_intermediates(wdir_b, "stage_b", wdir_b)

    stem = "koharu_rfdetr_648"
    param = out_dir / f"{stem}.ncnn.param"
    binf = out_dir / f"{stem}.ncnn.bin"
    _merge_ncnn_subgraphs(
        pa, ba, {"in0": "in0", "out0": "enc_mem", "out1": "enc_prenorm", "out2": "enc_scores"},
        pb, bb, {"in0": "dec_mem", "in1": "dec_prenorm", "in2": "dec_prop", "out0": "out0", "out1": "out1"},
        param, binf,
    )
    shutil.rmtree(wdir_a, ignore_errors=True)
    shutil.rmtree(wdir_b, ignore_errors=True)

    cm_pkg = aidoku_res / "KoharuHighres648FP16.mlpackage"
    coreml_parity = None
    if cm_pkg.exists():
        cm = ct.models.MLModel(str(cm_pkg), compute_units=ct.ComputeUnit.CPU_AND_GPU)
        cm_out = cm.predict({"image": x.numpy()})
        coreml_parity = _region_set_parity(stock_regs, _decode_rfdetr_regions(cm_out["boxes"], cm_out["logits"]))

    # Test single merged NCNN net across precision modes
    ncnn_parity = {}
    for mode, (fp16_store, fp16_arith) in [
        ("fp32_full", (False, False)),
        ("fp16s_fp32a", (True, False)),
        ("fp16_full", (True, True)),
    ]:
        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        if not fp16_store:
            net.opt.use_fp16_packed = False
            net.opt.use_fp16_storage = False
        if not fp16_arith:
            net.opt.use_fp16_arithmetic = False
        net.load_param(str(param))
        net.load_model(str(binf))

        x_in = np.ascontiguousarray(x[0].numpy())
        ex1 = net.create_extractor()
        ex1.input("in0", ncnn.Mat(x_in))
        rc_m, m_mem = ex1.extract("enc_mem")
        rc_p, m_pre = ex1.extract("enc_prenorm")
        rc_s, m_sc = ex1.extract("enc_scores")
        assert rc_m == 0 and rc_p == 0 and rc_s == 0, f"RF-DETR stage A failed ({mode}): {rc_m}/{rc_p}/{rc_s}"
        mem_np = np.array(m_mem).reshape(2916, 256).copy()
        pre_np = np.array(m_pre).reshape(2916, 256).copy()
        sc_np = np.array(m_sc).reshape(2916).copy()
        del ex1

        sel_pre, sel_prop = _select_top300_proposals(sc_np, pre_np, props_54)
        m_dec_mem = ncnn.Mat(mem_np).clone()
        m_dec_pre = ncnn.Mat(sel_pre).clone()
        m_dec_prop = ncnn.Mat(sel_prop).clone()
        ex2 = net.create_extractor()
        ex2.input("dec_mem", m_dec_mem)
        ex2.input("dec_prenorm", m_dec_pre)
        ex2.input("dec_prop", m_dec_prop)
        rc0, out_b = ex2.extract("out0")
        rc1, out_l = ex2.extract("out1")
        assert rc0 == 0 and rc1 == 0, f"RF-DETR stage B failed ({mode}): rc0={rc0} rc1={rc1}"
        got_b = np.array(out_b).reshape(1, 300, 4).copy()
        got_l = np.array(out_l).reshape(1, 300, 5).copy()
        del ex2
        net.clear()

        reg_p = _region_set_parity(stock_regs, _decode_rfdetr_regions(got_b, got_l))
        reg_p["enc_shapes"] = [[m_mem.dims, m_mem.w, m_mem.h, m_mem.c], [m_pre.dims, m_pre.w, m_pre.h, m_pre.c], [m_sc.dims, m_sc.w, m_sc.h, m_sc.c]]
        reg_p["dec_shapes"] = [[out_b.dims, out_b.w, out_b.h, out_b.c], [out_l.dims, out_l.w, out_l.h, out_l.c]]
        ncnn_parity[mode] = reg_p
        print(
            f"  NCNN ({mode}): matched={reg_p['matched']}/{reg_p['ref_count']} (got {reg_p['got_count']}) "
            f"mean_iou={reg_p['mean_iou']:.5f} min_iou={reg_p['min_iou']:.5f} mean_score_abs={reg_p['mean_score_abs']:.5f}"
        )

    assert ncnn_parity["fp32_full"]["recall"] >= 0.95 and ncnn_parity["fp32_full"]["mean_iou"] >= 0.98, (
        f"RF-DETR NCNN parity out of tolerance: {ncnn_parity['fp32_full']}"
    )
    print(f"  ✓ koharu_rfdetr_648 OK ({param.stat().st_size:,} B + {binf.stat().st_size:,} B)")
    return {
        "source_safetensors_sha256": KOHARU_SHA256,
        "param": param.name, "param_size": param.stat().st_size, "param_sha256": sha256_file(param),
        "bin": binf.name, "bin_size": binf.stat().st_size, "bin_sha256": sha256_file(binf),
        "pytorch_rewrite_region_parity": pt_reg_parity,
        "coreml_vs_torch_region_parity": coreml_parity,
        "torch_vs_ncnn_region_parity": ncnn_parity,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--art-dir", type=Path, default=DEFAULT_ART)
    parser.add_argument("--aidoku-res", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--components",
        nargs="+",
        default=["resources", "mask_unet", "aot_1024", "manga_det", "manga_rec", "koharu_rfdetr"],
        choices=["resources", "mask_unet", "aot_1024", "manga_det", "manga_rec", "koharu_rfdetr"],
    )
    args = parser.parse_args()
    art_dir = args.art_dir.resolve()
    aidoku_res = (args.aidoku_res or (art_dir / "aidoku-ref/Aidoku/Resources/Translation")).resolve()
    out_dir = (args.out_dir or (art_dir / "out")).resolve()
    work_dir = art_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    report_path = out_dir / "conversion_parity_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}

    if "resources" in args.components:
        report["resources"] = extract_resources(aidoku_res, out_dir)
        report_path.write_text(json.dumps(report, indent=2))
    if "mask_unet" in args.components:
        report["mask_unet_s6"] = export_mask_unet(aidoku_res, work_dir, out_dir)
        report_path.write_text(json.dumps(report, indent=2))
    if "aot_1024" in args.components:
        report["aot_1024"] = export_aot_1024(art_dir, aidoku_res, work_dir, out_dir)
        report_path.write_text(json.dumps(report, indent=2))
    if "manga_det" in args.components:
        report["manga_det_v03"] = export_manga_det(art_dir, work_dir, out_dir)
        report_path.write_text(json.dumps(report, indent=2))
    if "manga_rec" in args.components:
        report["manga_rec_v03"] = export_manga_rec(art_dir, work_dir, out_dir)
        report_path.write_text(json.dumps(report, indent=2))
    if "koharu_rfdetr" in args.components:
        report["koharu_rfdetr_648"] = export_koharu_rfdetr(art_dir, aidoku_res, work_dir, out_dir)
        report_path.write_text(json.dumps(report, indent=2))

    print(f"\n✅ Requested components completed! Report saved to {report_path}")


if __name__ == "__main__":
    main()
