from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from datasets import load_category, load_mask_binary, sample_disjoint_fewshot
from features import IMAGENET_MEAN, IMAGENET_STD, WaveletPatchExtractor
from metrics import evaluate_predictions, precompute_connected_components
from methods import RoSpecSubAD

class ExportableWaveletPatchExtractor(nn.Module):

    def __init__(self, grid_size: int = 32) -> None:
        super().__init__()
        self.grid_size = grid_size
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]])
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]])
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        kernels = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
        self.register_buffer("haar_kernels", kernels)

    def _dwt2(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x_flat = x.reshape(b * c, 1, h, w)
        out = F.conv2d(x_flat, self.haar_kernels, stride=2, padding=0)
        out = out.reshape(b, c, 4, h // 2, w // 2)
        return out[:, :, 0], out[:, :, 1], out[:, :, 2], out[:, :, 3]

    def _pool_stats_level1(self, band: torch.Tensor) -> torch.Tensor:
        abs_b = band.abs()
        mean_abs = F.avg_pool2d(abs_b, kernel_size=7, stride=7)
        max_abs = F.max_pool2d(abs_b, kernel_size=7, stride=7)
        rms = torch.sqrt(F.avg_pool2d(band * band, kernel_size=7, stride=7) + 1e-8)
        return torch.cat([mean_abs, max_abs, rms], dim=1)

    def _pool_stats_level2(self, band: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(band, scale_factor=2.0, mode="nearest")
        return self._pool_stats_level1(up)

    def forward(self, img_01: torch.Tensor) -> torch.Tensor:
        luma = 0.299 * img_01[:, 0:1] + 0.587 * img_01[:, 1:2] + 0.114 * img_01[:, 2:3]
        x = torch.cat([luma, img_01], dim=1)

        ll1, lh1, hl1, hh1 = self._dwt2(x)
        env1 = torch.sqrt(F.avg_pool2d(ll1 * ll1, kernel_size=5, stride=1, padding=2) + 1e-3)
        lh1_n, hl1_n, hh1_n = lh1 / env1, hl1 / env1, hh1 / env1

        ll2, lh2, hl2, hh2 = self._dwt2(ll1)
        env2 = torch.sqrt(F.avg_pool2d(ll2 * ll2, kernel_size=5, stride=1, padding=2) + 1e-3)
        lh2_n, hl2_n, hh2_n = lh2 / env2, hl2 / env2, hh2 / env2

        feats = [
            self._pool_stats_level1(lh1_n),
            self._pool_stats_level1(hl1_n),
            self._pool_stats_level1(hh1_n),
            self._pool_stats_level2(lh2_n),
            self._pool_stats_level2(hl2_n),
            self._pool_stats_level2(hh2_n),
        ]
        feat_map = torch.cat(feats, dim=1)
        b, d, g1, g2 = feat_map.shape
        tokens = feat_map.permute(0, 2, 3, 1).reshape(b, g1 * g2, d)
        return F.normalize(tokens, p=2, dim=-1)

class ExportableRoSpecFrontend(nn.Module):

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14_reg",
        image_size: int = 448,
        use_fused_attn: bool = False,
        fp16_vit: bool = False,
    ) -> None:
        super().__init__()
        import timm
        from timm.layers import set_fused_attn

        set_fused_attn(use_fused_attn)

        specs = {
            "dinov2_vits14_reg": ("vit_small_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9]),
            "dinov2_vitb14_reg": ("vit_base_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9]),
            "dinov2_vitl14_reg": ("vit_large_patch14_reg4_dinov2.lvd142m", [12, 14, 16, 18, 20]),
        }
        timm_name, self.layer_indices = specs[backbone_name]
        self.image_size = image_size
        self.grid_size = image_size // 14
        self.max_layer = max(self.layer_indices)
        self.fp16_vit = fp16_vit

        self.model = timm.create_model(
            timm_name,
            pretrained=True,
            img_size=image_size,
            dynamic_img_size=False,
            num_classes=0,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if fp16_vit:
            self.model = self.model.half()

        self.wavelet = ExportableWaveletPatchExtractor(grid_size=self.grid_size)
        self.wavelet.eval()

        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, img_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freq_tokens = self.wavelet(img_01)

        x = (img_01 - self.mean) / self.std
        if self.fp16_vit:
            x = x.half()
        x = self.model.patch_embed(x)
        x = self.model._pos_embed(x)
        x = self.model.patch_drop(x)
        x = self.model.norm_pre(x)

        prefix = self.model.num_prefix_tokens
        selected = []
        for idx, blk in enumerate(self.model.blocks):
            x = blk(x)
            if idx in self.layer_indices:
                t = self.model.norm(x[:, prefix:, :]).float()
                selected.append(F.normalize(t, p=2, dim=-1))
            if idx == self.max_layer:
                break

        sem_tokens = F.normalize(torch.stack(selected, dim=0).mean(dim=0), p=2, dim=-1)
        return sem_tokens, freq_tokens

def export_onnx(
    frontend: ExportableRoSpecFrontend,
    onnx_path: Path,
    batch_size: int,
    image_size: int,
    device: torch.device,
) -> float:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(batch_size, 3, image_size, image_size, device=device, dtype=torch.float32).clamp(0.0, 1.0)
    t0 = time.perf_counter()
    export_kwargs: dict[str, Any] = {
        "input_names": ["img_01"],
        "output_names": ["sem_tokens", "freq_tokens"],
        "opset_version": 17,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(frontend, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(frontend, (dummy,), str(onnx_path), **export_kwargs)
    return time.perf_counter() - t0

class TensorRTRunner:

    def __init__(self, engine_bytes: bytes, device: torch.device) -> None:
        import tensorrt as trt

        self.trt = trt
        self.device = device
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        self.context = self.engine.create_execution_context()

        self.input_name = ""
        self.output_names: list[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_name = name
            else:
                self.output_names.append(name)
        if not self.input_name:
            raise RuntimeError("No INPUT tensor found in TensorRT engine")

        self.input_dtype = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(self.input_name))
        self.outputs: dict[str, torch.Tensor] = {}
        for name in self.output_names:
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = self._trt_to_torch_dtype(self.engine.get_tensor_dtype(name))
            self.outputs[name] = torch.empty(shape, dtype=dtype, device=device)

    @staticmethod
    def _trt_to_torch_dtype(trt_dtype: Any) -> torch.dtype:
        import tensorrt as trt

        mapping = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
            trt.DataType.INT8: torch.int8,
        }
        return mapping.get(trt_dtype, torch.float32)

    def __call__(self, img_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = img_01.contiguous().to(dtype=self.input_dtype)
        self.context.set_tensor_address(self.input_name, inp.data_ptr())
        for name, buf in self.outputs.items():
            self.context.set_tensor_address(name, buf.data_ptr())
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        ok = self.context.execute_async_v3(stream_ptr)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return self.outputs["sem_tokens"].float(), self.outputs["freq_tokens"].float()

def build_trt_engine(onnx_path: Path, fp16: bool, plan_path: Path) -> tuple[bytes, float]:
    import tensorrt as trt

    t0 = time.perf_counter()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    elif hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):
        config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build_serialized_network returned None (fp16={fp16})")
    raw = bytes(serialized)
    plan_path.write_bytes(raw)
    return raw, time.perf_counter() - t0

def time_cuda_callable(
    fn,
    batch_size: int,
    warmup: int = 15,
    iters: int = 60,
) -> dict[str, float]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    latencies_ms: list[float] = []
    min_free_bytes = torch.cuda.mem_get_info()[0]
    total_bytes = torch.cuda.mem_get_info()[1]
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        latencies_ms.append(ev0.elapsed_time(ev1))
        free_b, _ = torch.cuda.mem_get_info()
        if free_b < min_free_bytes:
            min_free_bytes = free_b

    arr = np.asarray(latencies_ms, dtype=np.float64)
    per_img = arr / batch_size
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    device_used_mb = (total_bytes - min_free_bytes) / (1024.0 * 1024.0)
    return {
        "batch_mean_ms": round(float(arr.mean()), 3),
        "img_mean_ms": round(float(per_img.mean()), 3),
        "img_p50_ms": round(float(np.percentile(per_img, 50)), 3),
        "img_p95_ms": round(float(np.percentile(per_img, 95)), 3),
        "img_p99_ms": round(float(np.percentile(per_img, 99)), 3),
        "fps": round(float(1000.0 / per_img.mean()), 2),
        "peak_torch_vram_mb": round(float(peak_vram_mb), 1),
        "device_used_vram_mb": round(float(device_used_mb), 1),
    }

def run_scoring_only_step(
    sem_test: torch.Tensor,
    freq_test: torch.Tensor,
    bank_sem: torch.Tensor,
    mu_s: torch.Tensor,
    U_s: torch.Tensor,
    mu_f: torch.Tensor,
    U_f: torch.Tensor,
    grid_size: int,
) -> torch.Tensor:
    b, p, d_s = sem_test.shape
    Zc = sem_test - mu_s.unsqueeze(0)
    R = Zc - torch.matmul(torch.matmul(Zc, U_s), U_s.T)
    raw_res = torch.linalg.norm(R, dim=-1)
    k_in = max(16, int(round(p * 0.75)))
    idx = torch.topk(raw_res, k=k_in, dim=1, largest=False).indices
    R_in = torch.gather(R, dim=1, index=idx.unsqueeze(-1).expand(-1, -1, d_s))
    delta_perp = R_in.mean(dim=1, keepdim=True)
    drift = torch.linalg.norm(delta_perp, dim=-1, keepdim=True)
    alpha = (1.0 - 0.02 / (drift + 1e-8)).clamp(0.0, 1.0) * 0.85
    Z_al = F.normalize(sem_test - alpha * delta_perp, p=2, dim=-1)
    z_sub = torch.linalg.norm(R - alpha * delta_perp, dim=-1)

    sim = torch.matmul(Z_al.reshape(-1, d_s), bank_sem.T)
    z_loc = (1.0 - sim.max(dim=-1).values).clamp_min(0.0).reshape(b, p)

    Zf = freq_test - mu_f.unsqueeze(0)
    Rf = Zf - torch.matmul(torch.matmul(Zf, U_f), U_f.T)
    z_f = torch.linalg.norm(Rf, dim=-1)
    fused = z_loc + 0.25 * z_sub + 0.10 * 3.0 * torch.tanh(z_f / 3.0)
    return F.interpolate(fused.reshape(b, 1, grid_size, grid_size), size=(128, 128), mode="bilinear", align_corners=False)

def extract_with_runner(
    records: list,
    runner,
    image_size: int,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])
    sems, freqs = [], []
    n = len(records)
    for start in range(0, n, batch_size):
        chunk = records[start : start + batch_size]
        real_n = len(chunk)
        imgs = [tfm(Image.open(r.image_path).convert("RGB")) for r in chunk]
        while len(imgs) < batch_size:
            imgs.append(imgs[-1])
        x = torch.stack(imgs, dim=0).to(device, non_blocking=True)
        with torch.inference_mode():
            s, f = runner(x)
        sems.append(s[:real_n].detach().cpu().float())
        freqs.append(f[:real_n].detach().cpu().float())
    return torch.cat(sems, dim=0), torch.cat(freqs, dim=0)

def main() -> int:
    parser = argparse.ArgumentParser(description="Exp05 NVIDIA TensorRT & ONNX Deployment Benchmark")
    parser.add_argument("--backbone", default="dinov2_vitb14_reg")
    parser.add_argument("--resolutions", default="224,336,448")
    parser.add_argument("--batch-sizes", default="1,4,8,16")
    parser.add_argument("--acc-resolution", type=int, default=448)
    parser.add_argument("--acc-batch-size", type=int, default=4)
    parser.add_argument("--acc-categories", default="bottle,cable,capsule,carpet,hazelnut,metal_nut")
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--data-root", type=Path, default=Path("/content/datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "./outputs")))
    parser.add_argument("--skip-latency", action="store_true", help="Skip Part 1 latency matrix and run Part 2 FP16 accuracy preservation only.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Exp05 TensorRT deployment benchmark requires a CUDA GPU.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[exp05] GPU: {gpu_name} | PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}", flush=True)

    has_trt = False
    trt_version = "unavailable"
    try:
        import tensorrt as trt

        has_trt = True
        trt_version = trt.__version__
    except Exception as exc:
        print(f"[exp05] TensorRT import note: {exc}", flush=True)

    has_ort = False
    ort_version = "unavailable"
    try:
        import onnxruntime as ort

        has_ort = "CUDAExecutionProvider" in ort.get_available_providers()
        ort_version = f"{ort.__version__} ({ort.get_available_providers()})"
    except Exception as exc:
        print(f"[exp05] ONNXRuntime import note: {exc}", flush=True)

    print(f"[exp05] TensorRT: {trt_version} (enabled={has_trt}) | ONNXRuntime: {ort_version} (cuda={has_ort})", flush=True)

    resolutions = [int(x) for x in args.resolutions.split(",") if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    acc_cats = [x.strip() for x in args.acc_categories.split(",") if x.strip()]

    bench_rows: list[dict[str, Any]] = []
    engine_dir = Path("/tmp/rospec_trt_engines")
    engine_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_latency:
      for img_size in resolutions:
        print(f"\n[exp05] === Resolution {img_size}x{img_size} ({args.backbone}) ===", flush=True)
        grid_size = img_size // 14
        p_tokens = grid_size * grid_size

        frontend_pt = ExportableRoSpecFrontend(args.backbone, image_size=img_size, use_fused_attn=True).to(device).eval()
        d_sem = frontend_pt.model.embed_dim

        bank_sem = F.normalize(torch.randn(8 * p_tokens, d_sem, device=device), dim=-1)
        mu_s = torch.zeros(1, d_sem, device=device)
        U_s = torch.linalg.qr(torch.randn(d_sem, min(180, d_sem - 1), device=device)).Q
        mu_f = torch.zeros(1, 72, device=device)
        U_f = torch.linalg.qr(torch.randn(72, 24, device=device)).Q

        pt32_e2e_by_bs: dict[int, float] = {}
        for bs in batch_sizes:
            x = torch.rand(bs, 3, img_size, img_size, device=device, dtype=torch.float32)

            with torch.inference_mode():
                t_pt32_fe = time_cuda_callable(lambda: frontend_pt(x), bs)
                def _e2e_pt32():
                    s, f = frontend_pt(x)
                    return run_scoring_only_step(s, f, bank_sem, mu_s, U_s, mu_f, U_f, grid_size)
                t_pt32_e2e = time_cuda_callable(_e2e_pt32, bs)
            pt32_e2e_by_bs[bs] = t_pt32_e2e["img_mean_ms"]

            bench_rows.append({
                "gpu": gpu_name, "backbone": args.backbone, "resolution": img_size, "batch_size": bs,
                "backend": "PyTorch_FP32", "frontend_ms_img": t_pt32_fe["img_mean_ms"],
                "e2e_ms_img": t_pt32_e2e["img_mean_ms"], "e2e_p95_ms_img": t_pt32_e2e["img_p95_ms"],
                "e2e_fps": t_pt32_e2e["fps"], "speedup_vs_pt32": 1.0,
                "peak_vram_mb": t_pt32_e2e["peak_torch_vram_mb"],
                "device_used_vram_mb": t_pt32_e2e["device_used_vram_mb"],
                "engine_mb": 0.0, "build_sec": 0.0,
            })

            with torch.inference_mode():
                def _fe_amp():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        return frontend_pt(x)
                t_amp_fe = time_cuda_callable(_fe_amp, bs)
                def _e2e_amp():
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        s, f = frontend_pt(x)
                    return run_scoring_only_step(s.float(), f.float(), bank_sem, mu_s, U_s, mu_f, U_f, grid_size)
                t_amp_e2e = time_cuda_callable(_e2e_amp, bs)

            bench_rows.append({
                "gpu": gpu_name, "backbone": args.backbone, "resolution": img_size, "batch_size": bs,
                "backend": "PyTorch_AMP_FP16", "frontend_ms_img": t_amp_fe["img_mean_ms"],
                "e2e_ms_img": t_amp_e2e["img_mean_ms"], "e2e_p95_ms_img": t_amp_e2e["img_p95_ms"],
                "e2e_fps": t_amp_e2e["fps"],
                "speedup_vs_pt32": round(pt32_e2e_by_bs[bs] / t_amp_e2e["img_mean_ms"], 2),
                "peak_vram_mb": t_amp_e2e["peak_torch_vram_mb"],
                "device_used_vram_mb": t_amp_e2e["device_used_vram_mb"],
                "engine_mb": 0.0, "build_sec": 0.0,
            })

        del frontend_pt
        gc.collect()
        torch.cuda.empty_cache()

        frontend_onnx32 = ExportableRoSpecFrontend(
            args.backbone, image_size=img_size, use_fused_attn=False, fp16_vit=False
        ).to(device).eval()
        exported_onnx32: dict[int, tuple[Path, float, float]] = {}
        for bs in batch_sizes:
            onnx_path = engine_dir / f"rospec_{img_size}_b{bs}_fp32.onnx"
            try:
                onnx_sec = export_onnx(frontend_onnx32, onnx_path, bs, img_size, device)
                onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 1)
                exported_onnx32[bs] = (onnx_path, onnx_sec, onnx_mb)
            except Exception as exc:
                print(f"[exp05] ONNX FP32 export failed ({img_size}, b={bs}): {exc}", flush=True)
        del frontend_onnx32
        gc.collect()
        torch.cuda.empty_cache()

        frontend_onnx16 = ExportableRoSpecFrontend(
            args.backbone, image_size=img_size, use_fused_attn=False, fp16_vit=True
        ).to(device).eval()
        exported_onnx16: dict[int, tuple[Path, float, float]] = {}
        for bs in batch_sizes:
            onnx_path16 = engine_dir / f"rospec_{img_size}_b{bs}_fp16.onnx"
            try:
                onnx_sec = export_onnx(frontend_onnx16, onnx_path16, bs, img_size, device)
                onnx_mb = round(onnx_path16.stat().st_size / (1024 * 1024), 1)
                exported_onnx16[bs] = (onnx_path16, onnx_sec, onnx_mb)
            except Exception as exc:
                print(f"[exp05] ONNX FP16 export failed ({img_size}, b={bs}): {exc}", flush=True)
        del frontend_onnx16
        gc.collect()
        torch.cuda.empty_cache()

        for bs in batch_sizes:
            if bs not in exported_onnx32:
                continue
            onnx_path, onnx_sec, onnx_mb = exported_onnx32[bs]
            pt32_ms = pt32_e2e_by_bs[bs]
            x = torch.rand(bs, 3, img_size, img_size, device=device, dtype=torch.float32)

            if has_ort:
                try:
                    import onnxruntime as ort

                    sess = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider"])
                    io_binding = sess.io_binding()
                    s_out = torch.empty((bs, p_tokens, d_sem), device=device, dtype=torch.float32)
                    f_out = torch.empty((bs, p_tokens, 72), device=device, dtype=torch.float32)

                    def _run_ort():
                        io_binding.bind_input(
                            "img_01", "cuda", 0, np.float32, tuple(x.shape), x.data_ptr()
                        )
                        io_binding.bind_output(
                            "sem_tokens", "cuda", 0, np.float32, tuple(s_out.shape), s_out.data_ptr()
                        )
                        io_binding.bind_output(
                            "freq_tokens", "cuda", 0, np.float32, tuple(f_out.shape), f_out.data_ptr()
                        )
                        sess.run_with_iobinding(io_binding)
                        return s_out, f_out

                    t_ort_fe = time_cuda_callable(_run_ort, bs, warmup=10, iters=40)
                    def _e2e_ort():
                        s, f = _run_ort()
                        return run_scoring_only_step(s, f, bank_sem, mu_s, U_s, mu_f, U_f, grid_size)
                    t_ort_e2e = time_cuda_callable(_e2e_ort, bs, warmup=10, iters=40)

                    bench_rows.append({
                        "gpu": gpu_name, "backbone": args.backbone, "resolution": img_size, "batch_size": bs,
                        "backend": "ONNXRuntime_CUDA_FP32", "frontend_ms_img": t_ort_fe["img_mean_ms"],
                        "e2e_ms_img": t_ort_e2e["img_mean_ms"], "e2e_p95_ms_img": t_ort_e2e["img_p95_ms"],
                        "e2e_fps": t_ort_e2e["fps"],
                        "speedup_vs_pt32": round(pt32_ms / t_ort_e2e["img_mean_ms"], 2),
                        "peak_vram_mb": t_ort_e2e["peak_torch_vram_mb"],
                        "device_used_vram_mb": t_ort_e2e["device_used_vram_mb"],
                        "engine_mb": onnx_mb, "build_sec": round(onnx_sec, 1),
                    })
                    del sess
                except Exception as exc:
                    print(f"[exp05] ORT CUDA failed ({img_size}, b={bs}): {exc}", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

            if has_trt:
                trt_variants: list[tuple[str, bool, Path]] = [("TensorRT_FP32", False, onnx_path)]
                if bs in exported_onnx16:
                    trt_variants.append(("TensorRT_FP16", True, exported_onnx16[bs][0]))
                for precision, is_fp16, src_onnx in trt_variants:
                    plan_path = engine_dir / f"rospec_{img_size}_b{bs}_{precision}.plan"
                    try:
                        raw_eng, build_s = build_trt_engine(src_onnx, fp16=is_fp16, plan_path=plan_path)
                        eng_mb = round(len(raw_eng) / (1024 * 1024), 1)
                        runner = TensorRTRunner(raw_eng, device)
                        t_trt_fe = time_cuda_callable(lambda: runner(x), bs, warmup=15, iters=60)
                        def _e2e_trt():
                            s, f = runner(x)
                            return run_scoring_only_step(s, f, bank_sem, mu_s, U_s, mu_f, U_f, grid_size)
                        t_trt_e2e = time_cuda_callable(_e2e_trt, bs, warmup=15, iters=60)

                        bench_rows.append({
                            "gpu": gpu_name, "backbone": args.backbone, "resolution": img_size, "batch_size": bs,
                            "backend": precision, "frontend_ms_img": t_trt_fe["img_mean_ms"],
                            "e2e_ms_img": t_trt_e2e["img_mean_ms"], "e2e_p95_ms_img": t_trt_e2e["img_p95_ms"],
                            "e2e_fps": t_trt_e2e["fps"],
                            "speedup_vs_pt32": round(pt32_ms / t_trt_e2e["img_mean_ms"], 2),
                            "peak_vram_mb": t_trt_e2e["peak_torch_vram_mb"],
                            "device_used_vram_mb": t_trt_e2e["device_used_vram_mb"],
                            "engine_mb": eng_mb, "build_sec": round(build_s, 1),
                        })
                        print(
                            f"  [{img_size} b={bs:2d}] {precision:14s}: E2E={t_trt_e2e['img_mean_ms']:6.2f} ms/img "
                            f"({t_trt_e2e['fps']:6.1f} FPS, {pt32_ms/t_trt_e2e['img_mean_ms']:.2f}x) "
                            f"| eng={eng_mb:.1f} MB | vram={t_trt_e2e['device_used_vram_mb']:.0f} MB",
                            flush=True,
                        )
                        del runner
                        if not (img_size == args.acc_resolution and bs == args.acc_batch_size and is_fp16):
                            plan_path.unlink(missing_ok=True)
                    except Exception as exc:
                        print(f"[exp05] {precision} failed ({img_size}, b={bs}): {exc}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

            onnx_path.unlink(missing_ok=True)
            if bs in exported_onnx16:
                exported_onnx16[bs][0].unlink(missing_ok=True)

    if bench_rows:
        bench_csv = args.output_dir / "tensorrt_latency_benchmark.csv"
        with bench_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
            w.writeheader()
            w.writerows(bench_rows)
        print(f"\n[exp05] Saved latency/throughput benchmark -> {bench_csv}", flush=True)

    print(f"\n[exp05] === Part 2: Exact Accuracy Preservation on MVTec-AD ({acc_cats}) ===", flush=True)
    acc_size = args.acc_resolution
    acc_bs = args.acc_batch_size
    grid_size = acc_size // 14

    frontend = ExportableRoSpecFrontend(args.backbone, image_size=acc_size, use_fused_attn=True).to(device).eval()
    runners: dict[str, Any] = {
        "PyTorch_FP32": lambda x: frontend(x),
        "PyTorch_AMP_FP16": lambda x: (
            lambda out: (out[0].float(), out[1].float())
        )(_run_amp(frontend, x)),
    }

    plan_fp16 = engine_dir / f"rospec_{acc_size}_b{acc_bs}_TensorRT_FP16.plan"
    if has_trt:
        if not plan_fp16.exists():
            tmp_onnx16 = engine_dir / f"acc_{acc_size}_b{acc_bs}_fp16.onnx"
            fe16 = ExportableRoSpecFrontend(
                args.backbone, image_size=acc_size, use_fused_attn=False, fp16_vit=True
            ).to(device).eval()
            export_onnx(fe16, tmp_onnx16, acc_bs, acc_size, device)
            del fe16
            gc.collect()
            torch.cuda.empty_cache()
            raw_eng, _ = build_trt_engine(tmp_onnx16, fp16=True, plan_path=plan_fp16)
            tmp_onnx16.unlink(missing_ok=True)
        else:
            raw_eng = plan_fp16.read_bytes()
        trt_runner = TensorRTRunner(raw_eng, device)
        runners["TensorRT_FP16"] = trt_runner

    acc_rows: list[dict[str, Any]] = []
    for cat in acc_cats:
        cat_data = load_category("mvtec", args.data_root, cat)
        all_recs = cat_data.train_normals + cat_data.test_normals + cat_data.test_anomalies
        n_tr = len(cat_data.train_normals)
        n_tn = len(cat_data.test_normals)
        n_ta = len(cat_data.test_anomalies)

        gt_masks_all = [
            load_mask_binary(r.mask_path, (128, 128)) if r.label == 1 else np.zeros((128, 128), dtype=np.uint8)
            for r in (cat_data.test_normals + cat_data.test_anomalies)
        ]

        splits_cache: dict[tuple[int, int], tuple[dict[str, Any], np.ndarray, np.ndarray, Any]] = {}
        for n_contam in (0, 3):
            for seed in seeds:
                split = sample_disjoint_fewshot(
                    n_train_normals=n_tr, n_test_normals=n_tn, n_test_anomalies=n_ta,
                    k_shot=8, n_contam=n_contam, max_contam_reserve=3, seed=seed,
                )
                y_true = np.asarray([0] * n_tn + [1] * len(split["eval_anom_idx"]), dtype=np.int32)
                gt_masks = np.stack(
                    gt_masks_all[:n_tn] + [gt_masks_all[n_tn + i] for i in split["eval_anom_idx"]], axis=0
                )
                cc_cache = precompute_connected_components(gt_masks)
                splits_cache[(n_contam, seed)] = (split, y_true, gt_masks, cc_cache)

        ref_sem_all, ref_freq_all = extract_with_runner(all_recs, runners["PyTorch_FP32"], acc_size, acc_bs, device)
        backend_order = ["PyTorch_FP32"] + [k for k in runners if k != "PyTorch_FP32"]
        for bname in backend_order:
            if bname == "PyTorch_FP32":
                sem_all, freq_all = ref_sem_all, ref_freq_all
                cos_sim, max_abs = 1.0, 0.0
            else:
                sem_all, freq_all = extract_with_runner(all_recs, runners[bname], acc_size, acc_bs, device)
                cos_sim = float(F.cosine_similarity(ref_sem_all, sem_all, dim=-1).mean().item())
                max_abs = float((ref_sem_all - sem_all).abs().max().item())

            tr_sem, tn_sem, ta_sem = sem_all[:n_tr], sem_all[n_tr : n_tr + n_tn], sem_all[n_tr + n_tn :]
            tr_frq, tn_frq, ta_frq = freq_all[:n_tr], freq_all[n_tr : n_tr + n_tn], freq_all[n_tr + n_tn :]

            for n_contam in (0, 3):
                setting = f"8shot_c{n_contam}"
                for seed in seeds:
                    split, y_true, gt_masks, cc_cache = splits_cache[(n_contam, seed)]
                    ref_s_parts = [tr_sem[split["ref_train_norm_idx"]]]
                    ref_f_parts = [tr_frq[split["ref_train_norm_idx"]]]
                    if split["ref_anom_idx"]:
                        ref_s_parts.append(ta_sem[split["ref_anom_idx"]])
                        ref_f_parts.append(ta_frq[split["ref_anom_idx"]])
                    ref_s = torch.cat(ref_s_parts, dim=0).to(device)
                    ref_f = torch.cat(ref_f_parts, dim=0).to(device)

                    tst_s = torch.cat([tn_sem, ta_sem[split["eval_anom_idx"]]], dim=0).to(device)
                    tst_f = torch.cat([tn_frq, ta_frq[split["eval_anom_idx"]]], dim=0).to(device)

                    out = RoSpecSubAD().fit_predict(
                        ref_s, tst_s, grid_size=grid_size, out_size=128, ref_freq=ref_f, test_freq=tst_f
                    )
                    m = evaluate_predictions(y_true, out.image_scores, gt_masks, out.pixel_maps, precomputed_comps=cc_cache)
                    acc_rows.append({
                        "category": cat, "setting": setting, "seed": seed, "backend": bname,
                        "feat_cos_sim": round(cos_sim, 6), "feat_max_abs_err": round(max_abs, 5),
                        **{k: round(float(v), 4) for k, v in m.items()},
                    })
                    del ref_s, ref_f, tst_s, tst_f, out

            if bname != "PyTorch_FP32":
                del sem_all, freq_all
                gc.collect()
                torch.cuda.empty_cache()

        del ref_sem_all, ref_freq_all, splits_cache, gt_masks_all
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [acc] Verified {cat} across {backend_order}", flush=True)

    for f in engine_dir.glob("*"):
        f.unlink(missing_ok=True)
    if engine_dir.exists():
        engine_dir.rmdir()

    acc_csv = args.output_dir / "tensorrt_accuracy_preservation.csv"
    with acc_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(acc_rows[0].keys()))
        w.writeheader()
        w.writerows(acc_rows)

    summary: dict[str, Any] = {
        "gpu": gpu_name,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "tensorrt": trt_version,
        "onnxruntime": ort_version,
        "platform": platform.platform(),
        "latency_rows": bench_rows,
        "accuracy_summary": {},
    }
    for setting in ("8shot_c0", "8shot_c3"):
        summary["accuracy_summary"][setting] = {}
        for bname in runners:
            sub = [r for r in acc_rows if r["setting"] == setting and r["backend"] == bname]
            summary["accuracy_summary"][setting][bname] = {
                "i_auroc": round(float(np.mean([r["i_auroc"] for r in sub])), 3),
                "p_auroc": round(float(np.mean([r["p_auroc"] for r in sub])), 3),
                "p_pro": round(float(np.mean([r["p_pro"] for r in sub])), 3),
                "feat_cos_sim": round(float(np.mean([r["feat_cos_sim"] for r in sub])), 6),
            }
    (args.output_dir / "tensorrt_deployment_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n[exp05] === ACCURACY PRESERVATION SUMMARY ===", flush=True)
    print(json.dumps(summary["accuracy_summary"], indent=2), flush=True)
    return 0

def _run_amp(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        return model(x)

if __name__ == "__main__":
    raise SystemExit(main())
