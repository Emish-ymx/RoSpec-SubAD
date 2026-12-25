from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from datasets import load_category, load_mask_binary, sample_disjoint_fewshot
from features import IMAGENET_MEAN, IMAGENET_STD, WaveletPatchExtractor
from metrics import evaluate_predictions, precompute_connected_components
from methods import AnomalyDINO, AnomalyDINO_LOIO_Clean, RoSpecSubAD, SubspaceAD

BACKBONE_CATALOG: dict[str, tuple[str, list[int], int, int]] = {
    "dinov2_vits14_reg": ("vit_small_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9], 448, 14),
    "dinov2_vitb14_reg": ("vit_base_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9], 448, 14),
    "dinov2_vitl14_reg": ("vit_large_patch14_reg4_dinov2.lvd142m", [12, 14, 16, 18, 20], 448, 14),
    "dinov2_vitb14_noreg": ("vit_base_patch14_dinov2.lvd142m", [5, 6, 7, 8, 9], 448, 14),
    "openclip_vitb16": ("vit_base_patch16_clip_224.openai", [5, 6, 7, 8, 9], 448, 16),
}

class FlexibleBackboneExtractor:
    def __init__(self, key: str, device: torch.device) -> None:
        import timm

        timm_name, self.layers, self.image_size, self.patch_size = BACKBONE_CATALOG[key]
        self.grid_size = self.image_size // self.patch_size
        self.device = device
        print(f"[exp04] Loading {key} -> {timm_name} ({self.image_size}px, grid={self.grid_size})", flush=True)
        self.model = timm.create_model(
            timm_name,
            pretrained=True,
            img_size=self.image_size,
            dynamic_img_size=True,
            num_classes=0,
        ).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.param_m = round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1)
        self.wavelet = WaveletPatchExtractor(grid_size=self.grid_size).to(device).eval()
        self.to_tensor = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])
        data_cfg = timm.data.resolve_model_data_config(self.model)
        mean = data_cfg.get("mean", IMAGENET_MEAN)
        std = data_cfg.get("std", IMAGENET_STD)
        print(f"  [exp04] {key} norm mean={tuple(round(v, 4) for v in mean)} std={tuple(round(v, 4) for v in std)}", flush=True)
        self.norm = transforms.Normalize(mean=mean, std=std)

    @torch.inference_mode()
    def extract(self, records: list, batch_size: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        sems, freqs = [], []
        for i in range(0, len(records), batch_size):
            batch = [self.to_tensor(Image.open(r.image_path).convert("RGB")) for r in records[i : i + batch_size]]
            x = torch.stack(batch, dim=0).to(self.device, non_blocking=True)
            f_tok = self.wavelet(x)
            inter = self.model.get_intermediate_layers(
                self.norm(x), n=self.layers, reshape=False, return_prefix_tokens=False, norm=True
            )
            stacked = torch.stack([F.normalize(t.float(), p=2, dim=-1) for t in inter], dim=0)
            s_tok = F.normalize(stacked.mean(dim=0), p=2, dim=-1)
            sems.append(s_tok.cpu())
            freqs.append(f_tok.cpu())
        return torch.cat(sems, dim=0), torch.cat(freqs, dim=0)

def eval_split(
    method_obj: Any,
    tr_s: torch.Tensor,
    tn_s: torch.Tensor,
    ta_s: torch.Tensor,
    tr_f: torch.Tensor,
    tn_f: torch.Tensor,
    ta_f: torch.Tensor,
    gt_masks_all: list[np.ndarray],
    n_tn: int,
    split: dict[str, Any],
    grid_size: int,
    device: torch.device,
    cc_cache: list | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    ref_s_p = [tr_s[split["ref_train_norm_idx"]]]
    ref_f_p = [tr_f[split["ref_train_norm_idx"]]]
    if split["ref_anom_idx"]:
        ref_s_p.append(ta_s[split["ref_anom_idx"]])
        ref_f_p.append(ta_f[split["ref_anom_idx"]])
    ref_s = torch.cat(ref_s_p, dim=0).to(device)
    ref_f = torch.cat(ref_f_p, dim=0).to(device)
    tst_s = torch.cat([tn_s, ta_s[split["eval_anom_idx"]]], dim=0).to(device)
    tst_f = torch.cat([tn_f, ta_f[split["eval_anom_idx"]]], dim=0).to(device)

    y_true = np.asarray([0] * n_tn + [1] * len(split["eval_anom_idx"]), dtype=np.int32)
    gt_masks = np.stack(gt_masks_all[:n_tn] + [gt_masks_all[n_tn + i] for i in split["eval_anom_idx"]], axis=0)
    if cc_cache is None:
        cc_cache = precompute_connected_components(gt_masks)

    out = method_obj.fit_predict(ref_s, tst_s, grid_size=grid_size, out_size=128, ref_freq=ref_f, test_freq=tst_f)
    metrics = evaluate_predictions(y_true, out.image_scores, gt_masks, out.pixel_maps, precomputed_comps=cc_cache)
    return metrics, out.extra

def main() -> int:
    parser = argparse.ArgumentParser(description="Exp04 Multi-Backbone, Sensitivity, and Spectrum Ablations")
    parser.add_argument(
        "--backbones",
        default="dinov2_vits14_reg,dinov2_vitb14_reg,dinov2_vitl14_reg,dinov2_vitb14_noreg,openclip_vitb16",
    )
    parser.add_argument(
        "--categories",
        default="bottle,cable,capsule,carpet,hazelnut,metal_nut,pill,screw,transistor",
        help="Representative 9-category MVTec-AD subset covering objects, textures, & heavy backgrounds",
    )
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data-root", type=Path, default=Path("/content/datasets"))
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "./outputs")))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    backbone_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    spectrum_records: list[dict[str, Any]] = []

    sweeps: list[tuple[str, list[Any]]] = [
        ("loio_gamma", [0.5, 0.8, 1.2, 1.5, 2.0, 2.5]),
        ("purify_thresh", [0.20, 0.30, 0.40, 0.55, 0.70]),
        ("lambda_sub", [0.0, 0.10, 0.25, 0.40, 0.60, 1.0]),
        ("lambda_freq", [0.0, 0.05, 0.10, 0.20, 0.35]),
        ("irls_iters", [1, 2, 3, 5, 8]),
    ]

    for bk_idx, bk in enumerate(backbones, start=1):
        t0 = time.perf_counter()
        try:
            ext = FlexibleBackboneExtractor(bk, device)
        except Exception as exc:
            print(f"[exp04] Skipping backbone {bk} due to load error: {exc}", flush=True)
            continue

        bk_bs = min(args.batch_size, 8) if "vitl" in bk else args.batch_size
        for cat_idx, cat in enumerate(cats, start=1):
            t_cat = time.perf_counter()
            cd = load_category("mvtec", args.data_root, cat)
            all_recs = cd.train_normals + cd.test_normals + cd.test_anomalies
            n_tr, n_tn, n_ta = len(cd.train_normals), len(cd.test_normals), len(cd.test_anomalies)
            sem_all, frq_all = ext.extract(all_recs, batch_size=bk_bs)
            tr_s, tn_s, ta_s = sem_all[:n_tr], sem_all[n_tr : n_tr + n_tn], sem_all[n_tr + n_tn :]
            tr_f, tn_f, ta_f = frq_all[:n_tr], frq_all[n_tr : n_tr + n_tn], frq_all[n_tr + n_tn :]
            gt_masks_all = [
                load_mask_binary(r.mask_path, (128, 128)) if r.label == 1 else np.zeros((128, 128), dtype=np.uint8)
                for r in (cd.test_normals + cd.test_anomalies)
            ]

            seed_cc_cache: dict[int, list] = {}
            for seed in seeds:
                sp0 = sample_disjoint_fewshot(n_tr, n_tn, n_ta, 8, 0, 3, seed)
                gtm = np.stack(gt_masks_all[:n_tn] + [gt_masks_all[n_tn + i] for i in sp0["eval_anom_idx"]], axis=0)
                seed_cc_cache[seed] = precompute_connected_components(gtm)

            methods = {
                "AnomalyDINO": AnomalyDINO(),
                "AnomalyDINO_LOIO": AnomalyDINO_LOIO_Clean(z_thresh=2.5),
                "SubspaceAD": SubspaceAD(var_ratio=0.99),
                "RoSpec_SubAD": RoSpecSubAD(),
            }
            for n_contam in (0, 3):
                setting = f"8shot_c{n_contam}"
                for seed in seeds:
                    split = sample_disjoint_fewshot(n_tr, n_tn, n_ta, 8, n_contam, 3, seed)
                    for mname, mobj in methods.items():
                        m, meta = eval_split(
                            mobj, tr_s, tn_s, ta_s, tr_f, tn_f, ta_f,
                            gt_masks_all, n_tn, split, ext.grid_size, device,
                            cc_cache=seed_cc_cache[seed],
                        )
                        backbone_rows.append({
                            "backbone": bk, "params_m": ext.param_m, "category": cat,
                            "setting": setting, "seed": seed, "method": mname,
                            **{k: round(float(v), 4) for k, v in m.items()},
                        })

                        if bk == "dinov2_vitb14_reg" and seed == seeds[0] and mname in ("SubspaceAD", "RoSpec_SubAD"):
                            spectrum_records.append({
                                "category": cat, "setting": setting, "method": mname,
                                "rank": meta.get("subspace_rank", meta.get("sem_rank", 0)),
                                "top10_eigvals": meta.get("top10_eigvals", []),
                                "suppressed_patch_pct": meta.get("suppressed_patch_pct", 0.0),
                            })

            if bk == "dinov2_vitb14_reg":
                for param_name, values in sweeps:
                    for val in values:
                        kwargs = {param_name: val}
                        if param_name == "loio_gamma":
                            kwargs["irls_gamma"] = val
                        mobj = RoSpecSubAD(**kwargs)
                        for n_contam in (0, 3):
                            setting = f"8shot_c{n_contam}"
                            for seed in seeds:
                                split = sample_disjoint_fewshot(n_tr, n_tn, n_ta, 8, n_contam, 3, seed)
                                m, meta = eval_split(
                                    mobj, tr_s, tn_s, ta_s, tr_f, tn_f, ta_f,
                                    gt_masks_all, n_tn, split, ext.grid_size, device,
                                    cc_cache=seed_cc_cache[seed],
                                )
                                sensitivity_rows.append({
                                    "param": param_name, "value": val, "category": cat,
                                    "setting": setting, "seed": seed,
                                    "suppressed_patch_pct": meta.get("suppressed_patch_pct", 0.0),
                                    **{k: round(float(v), 4) for k, v in m.items()},
                                })

            print(
                f"  [exp04] [{bk_idx}/{len(backbones)} {bk}] cat {cat_idx}/{len(cats)} ({cat}) "
                f"done in {time.perf_counter()-t_cat:.1f}s"
                + (" (+all 5 sensitivity sweeps)" if bk == "dinov2_vitb14_reg" else ""),
                flush=True,
            )

            del sem_all, frq_all, tr_s, tn_s, ta_s, tr_f, tn_f, ta_f, gt_masks_all, seed_cc_cache
            gc.collect()
            torch.cuda.empty_cache()

        print(f"[exp04] Finished backbone {bk} ({len(cats)} cats) in {time.perf_counter()-t0:.1f}s", flush=True)

        if backbone_rows:
            p = args.output_dir / "backbone_scaling_raw.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(backbone_rows[0].keys()))
                w.writeheader()
                w.writerows(backbone_rows)
        if sensitivity_rows:
            p = args.output_dir / "sensitivity_raw.csv"
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(sensitivity_rows[0].keys()))
                w.writeheader()
                w.writerows(sensitivity_rows)
        if spectrum_records:
            (args.output_dir / "eigenvalue_spectrum_analysis.json").write_text(
                json.dumps(spectrum_records, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        del ext
        gc.collect()
        torch.cuda.empty_cache()

    if backbone_rows:
        p = args.output_dir / "backbone_scaling_raw.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(backbone_rows[0].keys()))
            w.writeheader()
            w.writerows(backbone_rows)

        grp: dict[tuple, list[dict]] = defaultdict(list)
        for r in backbone_rows:
            grp[(r["backbone"], r["params_m"], r["setting"], r["method"])].append(r)
        bsum = []
        for (bk, pm, st, mn), rs in sorted(grp.items()):
            bsum.append({
                "backbone": bk, "params_m": pm, "setting": st, "method": mn,
                "i_auroc": round(float(np.mean([x["i_auroc"] for x in rs])), 2),
                "p_auroc": round(float(np.mean([x["p_auroc"] for x in rs])), 2),
                "p_pro": round(float(np.mean([x["p_pro"] for x in rs])), 2),
                "rec_fpr1": round(float(np.mean([x["rec_fpr1"] for x in rs])), 2),
                "rec_fpr5": round(float(np.mean([x["rec_fpr5"] for x in rs])), 2),
            })
        with (args.output_dir / "backbone_scaling_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(bsum[0].keys()))
            w.writeheader()
            w.writerows(bsum)

    if sensitivity_rows:
        p = args.output_dir / "sensitivity_raw.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(sensitivity_rows[0].keys()))
            w.writeheader()
            w.writerows(sensitivity_rows)

        sgrp: dict[tuple, list[dict]] = defaultdict(list)
        for r in sensitivity_rows:
            sgrp[(r["param"], r["value"], r["setting"])].append(r)
        ssum = []
        for (pm, vl, st), rs in sorted(sgrp.items(), key=lambda x: (x[0][0], x[0][2], float(x[0][1]))):
            ssum.append({
                "param": pm, "value": vl, "setting": st,
                "i_auroc": round(float(np.mean([x["i_auroc"] for x in rs])), 2),
                "p_auroc": round(float(np.mean([x["p_auroc"] for x in rs])), 2),
                "p_pro": round(float(np.mean([x["p_pro"] for x in rs])), 2),
                "supp_pct": round(float(np.mean([x["suppressed_patch_pct"] for x in rs])), 2),
            })
        with (args.output_dir / "sensitivity_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ssum[0].keys()))
            w.writeheader()
            w.writerows(ssum)

    (args.output_dir / "eigenvalue_spectrum_analysis.json").write_text(
        json.dumps(spectrum_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[exp04] ALL ABLATIONS COMPLETED CLEANLY!", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
