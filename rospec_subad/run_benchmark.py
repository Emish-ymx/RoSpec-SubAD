from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import random
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageDraw

from datasets import (
    CategoryData,
    SampleRecord,
    list_categories,
    load_category,
    load_mask_binary,
    sample_disjoint_fewshot,
)
from features import DualDomainFeatureExtractor, apply_capture_shift
from metrics import evaluate_predictions, precompute_connected_components
from methods import build_method

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def parse_contam_specs(spec_str: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for chunk in spec_str.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        k_s, cs_s = chunk.split(":")
        k = int(k_s.strip())
        for c_s in cs_s.split(","):
            c_s = c_s.strip()
            if c_s:
                pairs.append((k, int(c_s)))
    return pairs

def make_synthetic_category(root: Path, cat_name: str, seed: int = 0) -> CategoryData:
    rng = np.random.default_rng(seed)
    cat_dir = root / cat_name
    (cat_dir / "train").mkdir(parents=True, exist_ok=True)
    (cat_dir / "test_good").mkdir(parents=True, exist_ok=True)
    (cat_dir / "test_bad").mkdir(parents=True, exist_ok=True)
    (cat_dir / "gt").mkdir(parents=True, exist_ok=True)

    def _base_img(sz: int = 112) -> np.ndarray:
        yy, xx = np.mgrid[0:sz, 0:sz]
        bg = 128 + 30 * np.sin(xx / 6.0) + 30 * np.cos(yy / 6.0)
        noise = rng.normal(0, 4.0, size=(sz, sz, 3))
        arr = np.clip(bg[:, :, None] + noise, 0, 255).astype(np.uint8)
        return arr

    train_normals, test_normals, test_anoms = [], [], []
    for i in range(12):
        p = cat_dir / "train" / f"n_{i:03d}.png"
        Image.fromarray(_base_img()).save(p)
        train_normals.append(SampleRecord(p, 0, None, "good"))
    for i in range(6):
        p = cat_dir / "test_good" / f"g_{i:03d}.png"
        Image.fromarray(_base_img()).save(p)
        test_normals.append(SampleRecord(p, 0, None, "good"))
    for i in range(10):
        arr = _base_img()
        img = Image.fromarray(arr)
        mask = Image.new("L", img.size, 0)
        draw_i = ImageDraw.Draw(img)
        draw_m = ImageDraw.Draw(mask)
        x0, y0 = int(rng.integers(15, 70)), int(rng.integers(15, 70))
        x1, y1 = x0 + 22, y0 + 22
        draw_i.rectangle([x0, y0, x1, y1], fill=(245, 20, 20))
        draw_m.rectangle([x0, y0, x1, y1], fill=255)
        p_img = cat_dir / "test_bad" / f"a_{i:03d}.png"
        p_msk = cat_dir / "gt" / f"a_{i:03d}_mask.png"
        img.save(p_img)
        mask.save(p_msk)
        test_anoms.append(SampleRecord(p_img, 1, p_msk, "defect"))
    return CategoryData("synthetic", cat_name, train_normals, test_normals, test_anoms)

def save_qualitative_panel(
    out_path: Path,
    img_path: Path,
    gt_mask: np.ndarray,
    maps_by_method: dict[str, np.ndarray],
    title: str,
    shift: str | None = None,
) -> None:
    cols = 2 + len(maps_by_method)
    fig, axes = plt.subplots(1, cols, figsize=(3.4 * cols, 3.6), dpi=160)
    raw_img = Image.open(img_path).convert("RGB")
    if shift and shift != "clean":
        raw_img = apply_capture_shift(raw_img, shift)
    h, w = gt_mask.shape
    raw_np = np.asarray(raw_img.resize((w, h), Image.BICUBIC))

    axes[0].imshow(raw_np)
    axes[0].set_title("Input Image", fontsize=9, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(raw_np)
    axes[1].imshow(gt_mask, cmap="Reds", alpha=0.55)
    axes[1].set_title("Ground Truth", fontsize=9, fontweight="bold")
    axes[1].axis("off")

    for idx, (mname, amap) in enumerate(maps_by_method.items(), start=2):
        lo, hi = np.percentile(amap, 2), np.percentile(amap, 99.5)
        norm = np.clip((amap - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        axes[idx].imshow(raw_np)
        axes[idx].imshow(norm, cmap="jet", alpha=0.50)
        axes[idx].set_title(mname, fontsize=9, fontweight="bold")
        axes[idx].axis("off")

    fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)

def aggregate_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per_seed: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (r["dataset"], r["shift"], r["setting"], r["k_shot"], r["n_contam"], r["method"], r["seed"])
        per_seed[key].append(r)

    metrics_keys = ["i_auroc", "i_aupr", "p_auroc", "p_pro", "rec_fpr1", "rec_fpr5"]
    seed_means: dict[tuple, list[dict[str, float]]] = defaultdict(list)
    for key, grp in per_seed.items():
        ds, shift, setting, k, c, method, seed = key
        m_avg = {}
        for mk in metrics_keys:
            vals = [g[mk] for g in grp if g.get(mk) is not None and not np.isnan(g[mk])]
            m_avg[mk] = float(np.mean(vals)) if vals else float("nan")
        m_avg["n_cats"] = len(grp)
        seed_means[(ds, shift, setting, k, c, method)].append(m_avg)

    summary = []
    for (ds, shift, setting, k, c, method), s_list in sorted(seed_means.items()):
        entry: dict[str, Any] = {
            "dataset": ds,
            "shift": shift,
            "setting": setting,
            "k_shot": k,
            "n_contam": c,
            "contam_pct": round(100.0 * c / max(k, 1), 1) if k > 0 else 0.0,
            "method": method,
            "n_seeds": len(s_list),
            "n_categories": int(s_list[0]["n_cats"]),
        }
        for mk in metrics_keys:
            vals = [s[mk] for s in s_list if not np.isnan(s[mk])]
            entry[f"{mk}_mean"] = round(float(np.mean(vals)), 2) if vals else None
            entry[f"{mk}_std"] = round(float(np.std(vals)), 2) if len(vals) > 1 else 0.0
        summary.append(entry)
    return summary

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

def main() -> int:
    parser = argparse.ArgumentParser(description="RoSpec-SubAD Full Benchmark Runner")
    parser.add_argument("--datasets", default="mvtec,btad", help="Comma-separated: mvtec,visa,btad,mvtec_ad2")
    parser.add_argument("--categories", default="", help="Optional comma-separated category subset")
    parser.add_argument("--data-root", type=Path, default=Path("/content/datasets"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--backbone", default="dinov2_vitb14_reg")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--mask-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--contam-specs", default="1:0;2:0;4:0,1;8:0,1,2,3")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--shifts", default="clean", help="Comma-separated capture shifts: clean,dark,bright,gamma,blur,noise")
    parser.add_argument(
        "--methods",
        default="PatchCoreFS,SoftPatchFS,AnomalyDINO,AnomalyDINO_LOIO,SubspaceAD,RoSpec_SubOnly,RoSpec_PurifiedManifold,RoSpec_DualSpec,RoSpec_SubAD",
    )
    parser.add_argument("--batched-zeroshot", action="store_true", help="Also run batched 0-shot evaluation")
    parser.add_argument("--no-pro", action="store_true", help="Skip P-PRO for faster debugging")
    parser.add_argument("--save-heatmaps", action="store_true", help="Save qualitative heatmap comparisons")
    parser.add_argument("--benchmark-fps", action="store_true", help="Run single-GPU FPS & VRAM benchmark across methods")
    parser.add_argument("--dry-run", action="store_true", help="Fast CPU synthetic test to verify full pipeline")
    args = parser.parse_args()

    out_dir = args.output_dir or Path(os.environ.get("OUTPUT_DIR", "./outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[run] Device: {device} ({gpu_name}) | Output: {out_dir}", flush=True)

    contam_specs = parse_contam_specs(args.contam_specs)
    max_contam_reserve = max([c for _, c in contam_specs] + [0])
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    method_names = [m.strip() for m in args.methods.split(",") if m.strip()]
    shifts = [s.strip() for s in args.shifts.split(",") if s.strip()]
    datasets_list = ["synthetic"] if args.dry_run else [d.strip().lower() for d in args.datasets.split(",") if d.strip()]

    if args.dry_run:
        args.image_size = 112
        args.mask_size = 56
        contam_specs = [(4, 0), (4, 1)]
        seeds = [42]

    metadata = {
        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": gpu_name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python_version": platform.python_version(),
        "backbone": "synthetic_conv" if args.dry_run else args.backbone,
        "image_size": args.image_size,
        "mask_size": args.mask_size,
        "datasets": datasets_list,
        "contam_specs": contam_specs,
        "seeds": seeds,
        "shifts": shifts,
        "methods": method_names,
        "batched_zeroshot": args.batched_zeroshot,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    extractor = DualDomainFeatureExtractor(
        backbone_name=args.backbone,
        image_size=args.image_size,
        device=device,
        synthetic_backbone=args.dry_run,
    )
    grid_size = extractor.grid_size
    methods = {m: build_method(m) for m in method_names}

    plan: list[tuple[str, str]] = []
    if args.dry_run:
        plan = [("synthetic", "syn_cat_a"), ("synthetic", "syn_cat_b")]
    else:
        cat_filter = {c.strip() for c in args.categories.split(",") if c.strip()}
        for ds in datasets_list:
            cats = list_categories(ds)
            if cat_filter:
                cats = [c for c in cats if c in cat_filter]
            for c in cats:
                plan.append((ds, c))

    all_rows: list[dict[str, Any]] = []
    fps_results: dict[str, dict[str, float]] = {}
    t_global_start = time.monotonic()
    tmp_syn_dir = tempfile.TemporaryDirectory() if args.dry_run else None

    try:
        for cat_idx, (ds, cat) in enumerate(plan, start=1):
            t_cat = time.monotonic()
            print(f"\n[cat {cat_idx}/{len(plan)}] Loading {ds}/{cat} ...", flush=True)
            if args.dry_run:
                assert tmp_syn_dir is not None
                cat_data = make_synthetic_category(Path(tmp_syn_dir.name), cat, seed=cat_idx)
            else:
                cat_data = load_category(ds, args.data_root, cat)

            print(
                f"[cat {cat_idx}/{len(plan)}] {ds}/{cat}: train_norm={len(cat_data.train_normals)}, "
                f"test_norm={len(cat_data.test_normals)}, test_anom={len(cat_data.test_anomalies)}",
                flush=True,
            )

            tr_sem, tr_freq = extractor.extract_records(cat_data.train_normals, batch_size=args.batch_size)
            ta_clean_sem, ta_clean_freq = extractor.extract_records(cat_data.test_anomalies, batch_size=args.batch_size)
            tn_clean_sem, tn_clean_freq = extractor.extract_records(cat_data.test_normals, batch_size=args.batch_size)

            ms = args.mask_size
            gt_norm_masks = np.zeros((len(cat_data.test_normals), ms, ms), dtype=np.uint8)
            gt_anom_masks = np.stack(
                [load_mask_binary(r.mask_path, (ms, ms)) for r in cat_data.test_anomalies], axis=0
            )
            gt_norm_comps: list[list[np.ndarray]] = [[] for _ in range(len(cat_data.test_normals))]
            gt_anom_comps = precompute_connected_components(gt_anom_masks)

            if args.benchmark_fps and cat_idx == 1 and len(cat_data.train_normals) >= 8:
                ref_s_t = tr_sem[:8].to(device)
                ref_f_t = tr_freq[:8].to(device)
                test_s_t = torch.cat([tn_clean_sem, ta_clean_sem], dim=0)[:64].to(device)
                test_f_t = torch.cat([tn_clean_freq, ta_clean_freq], dim=0)[:64].to(device)
                n_timed = test_s_t.shape[0]
                for mname, detector in methods.items():
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                        torch.cuda.synchronize(device)
                    _ = detector.fit_predict(ref_s_t, test_s_t[:4], grid_size, ms, ref_freq=ref_f_t, test_freq=test_f_t[:4])
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    _ = detector.fit_predict(ref_s_t, test_s_t, grid_size, ms, ref_freq=ref_f_t, test_freq=test_f_t)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt_s = time.perf_counter() - t0
                    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
                    fps_results[mname] = {
                        "gpu": gpu_name,
                        "n_images": n_timed,
                        "total_sec": round(dt_s, 4),
                        "ms_per_image": round(1000.0 * dt_s / n_timed, 2),
                        "fps_scoring": round(n_timed / max(dt_s, 1e-6), 1),
                        "peak_vram_mb": round(peak_mb, 1),
                    }
                (out_dir / "fps_vram_benchmark.json").write_text(json.dumps(fps_results, indent=2), encoding="utf-8")
                print(f"[fps] Saved single-GPU efficiency benchmark for {len(fps_results)} methods.", flush=True)

            for shift in shifts:
                if shift == "clean":
                    tn_eval_sem, tn_eval_freq = tn_clean_sem, tn_clean_freq
                    ta_eval_sem, ta_eval_freq = ta_clean_sem, ta_clean_freq
                else:
                    tn_eval_sem, tn_eval_freq = extractor.extract_records(
                        cat_data.test_normals, batch_size=args.batch_size, capture_shift=shift
                    )
                    ta_eval_sem, ta_eval_freq = extractor.extract_records(
                        cat_data.test_anomalies, batch_size=args.batch_size, capture_shift=shift
                    )

                saved_heatmap_flag = False
                for seed in seeds:
                    for k_shot, n_contam in contam_specs:
                        split = sample_disjoint_fewshot(
                            n_train_normals=len(cat_data.train_normals),
                            n_test_normals=len(cat_data.test_normals),
                            n_test_anomalies=len(cat_data.test_anomalies),
                            k_shot=k_shot,
                            n_contam=n_contam,
                            max_contam_reserve=max_contam_reserve,
                            seed=seed,
                        )
                        ref_norm_idx = split["ref_train_norm_idx"]
                        ref_anom_idx = split["ref_anom_idx"]
                        eval_anom_idx = split["eval_anom_idx"]

                        ref_s_parts = [tr_sem[ref_norm_idx]]
                        ref_f_parts = [tr_freq[ref_norm_idx]]
                        if ref_anom_idx:
                            ref_s_parts.append(ta_clean_sem[ref_anom_idx])
                            ref_f_parts.append(ta_clean_freq[ref_anom_idx])
                        ref_s = torch.cat(ref_s_parts, dim=0).to(device)
                        ref_f = torch.cat(ref_f_parts, dim=0).to(device)

                        test_s = torch.cat([tn_eval_sem, ta_eval_sem[eval_anom_idx]], dim=0).to(device)
                        test_f = torch.cat([tn_eval_freq, ta_eval_freq[eval_anom_idx]], dim=0).to(device)
                        y_true = np.concatenate([
                            np.zeros(len(cat_data.test_normals), dtype=np.int32),
                            np.ones(len(eval_anom_idx), dtype=np.int32),
                        ])
                        gt_masks = np.concatenate([gt_norm_masks, gt_anom_masks[eval_anom_idx]], axis=0)
                        gt_comps = gt_norm_comps + [gt_anom_comps[idx] for idx in eval_anom_idx]

                        collect_viz = (
                            args.save_heatmaps
                            and not saved_heatmap_flag
                            and seed == seeds[0]
                            and ((n_contam > 0 and k_shot >= 8) or (shift != "clean" and n_contam == 0) or args.dry_run)
                        )
                        viz_maps: dict[str, np.ndarray] = {}

                        for mname in method_names:
                            detector = methods[mname]
                            out = detector.fit_predict(
                                ref_sem=ref_s,
                                test_sem=test_s,
                                grid_size=grid_size,
                                out_size=ms,
                                ref_freq=ref_f,
                                test_freq=test_f,
                            )
                            m_scores = evaluate_predictions(
                                image_labels=y_true,
                                image_scores=out.image_scores,
                                pixel_masks=gt_masks,
                                pixel_maps=out.pixel_maps,
                                compute_pro=(not args.no_pro),
                                precomputed_comps=gt_comps,
                            )
                            row = {
                                "dataset": ds,
                                "category": cat,
                                "shift": shift,
                                "setting": f"{k_shot}shot_c{n_contam}",
                                "k_shot": split["effective_k"],
                                "n_contam": split["effective_contam"],
                                "contam_ratio": round(split["contam_ratio"], 4),
                                "seed": seed,
                                "method": mname,
                                "i_auroc": m_scores["i_auroc"],
                                "i_aupr": m_scores["i_aupr"],
                                "p_auroc": m_scores.get("p_auroc"),
                                "p_pro": m_scores.get("p_pro"),
                                "rec_fpr1": m_scores["rec_fpr1"],
                                "rec_fpr5": m_scores["rec_fpr5"],
                                "mean_tita_alpha": out.extra.get("mean_tita_alpha_sem", 0.0),
                                "suppressed_patch_pct": out.extra.get("suppressed_patch_pct", 0.0),
                            }
                            all_rows.append(row)

                            if collect_viz and mname in ("AnomalyDINO", "SubspaceAD", "RoSpec_SubAD"):
                                viz_maps[mname] = out.pixel_maps

                        if collect_viz and viz_maps and eval_anom_idx:
                            n_norm = len(cat_data.test_normals)
                            pick_local = n_norm
                            for offset_a in range(len(eval_anom_idx)):
                                if gt_masks[n_norm + offset_a].sum() > 20:
                                    pick_local = n_norm + offset_a
                                    break
                            anom_rec = cat_data.test_anomalies[eval_anom_idx[pick_local - n_norm]]
                            save_qualitative_panel(
                                out_path=out_dir / "heatmaps" / f"{ds}_{cat}_{shift}_{k_shot}shot_c{n_contam}.png",
                                img_path=anom_rec.image_path,
                                gt_mask=gt_masks[pick_local],
                                maps_by_method={k: v[pick_local] for k, v in viz_maps.items()},
                                title=f"{ds.upper()} / {cat} ({shift}, {k_shot}-shot, c={n_contam} contaminated)",
                                shift=shift,
                            )
                            saved_heatmap_flag = True

                if args.batched_zeroshot:
                    test_all_s = torch.cat([tn_eval_sem, ta_eval_sem], dim=0).to(device)
                    test_all_f = torch.cat([tn_eval_freq, ta_eval_freq], dim=0).to(device)
                    y_all = np.concatenate([
                        np.zeros(len(cat_data.test_normals), dtype=np.int32),
                        np.ones(len(cat_data.test_anomalies), dtype=np.int32),
                    ])
                    gt_all = np.concatenate([gt_norm_masks, gt_anom_masks], axis=0)
                    gt_all_comps = gt_norm_comps + gt_anom_comps
                    for mname in [m for m in ("SubspaceAD", "RoSpec_SubOnly", "RoSpec_SubAD") if m in methods]:
                        out = methods[mname].fit_predict(
                            ref_sem=test_all_s,
                            test_sem=test_all_s,
                            grid_size=grid_size,
                            out_size=ms,
                            ref_freq=test_all_f,
                            test_freq=test_all_f,
                            is_batched_zeroshot=True,
                        )
                        m_scores = evaluate_predictions(
                            image_labels=y_all,
                            image_scores=out.image_scores,
                            pixel_masks=gt_all,
                            pixel_maps=out.pixel_maps,
                            compute_pro=(not args.no_pro),
                            precomputed_comps=gt_all_comps,
                        )
                        all_rows.append({
                            "dataset": ds,
                            "category": cat,
                            "shift": shift,
                            "setting": "batched_0shot",
                            "k_shot": 0,
                            "n_contam": 0,
                            "contam_ratio": round(len(cat_data.test_anomalies) / max(len(y_all), 1), 4),
                            "seed": 0,
                            "method": mname,
                            "i_auroc": m_scores["i_auroc"],
                            "i_aupr": m_scores["i_aupr"],
                            "p_auroc": m_scores.get("p_auroc"),
                            "p_pro": m_scores.get("p_pro"),
                            "rec_fpr1": m_scores["rec_fpr1"],
                            "rec_fpr5": m_scores["rec_fpr5"],
                            "mean_tita_alpha": out.extra.get("mean_tita_alpha_sem", 0.0),
                            "suppressed_patch_pct": out.extra.get("suppressed_patch_pct", 0.0),
                        })

            write_csv(out_dir / "raw_results.csv", all_rows)
            summary = aggregate_summary(all_rows)
            write_csv(out_dir / "summary_table.csv", summary)
            (out_dir / "summary_table.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

            cat_sec = time.monotonic() - t_cat
            elapsed_total = time.monotonic() - t_global_start
            hi_setting = max(contam_specs, key=lambda x: (x[1], x[0]))
            hi_lbl = f"{hi_setting[0]}shot_c{hi_setting[1]}"
            dino_v = [r["i_auroc"] for r in all_rows if r["dataset"] == ds and r["category"] == cat and r["setting"] == hi_lbl and r["shift"] == shifts[0] and r["method"] == "AnomalyDINO"]
            sub_v = [r["i_auroc"] for r in all_rows if r["dataset"] == ds and r["category"] == cat and r["setting"] == hi_lbl and r["shift"] == shifts[0] and r["method"] == "SubspaceAD"]
            our_v = [r["i_auroc"] for r in all_rows if r["dataset"] == ds and r["category"] == cat and r["setting"] == hi_lbl and r["shift"] == shifts[0] and r["method"] == "RoSpec_SubAD"]
            our_p = [r["p_pro"] for r in all_rows if r["dataset"] == ds and r["category"] == cat and r["setting"] == hi_lbl and r["shift"] == shifts[0] and r["method"] == "RoSpec_SubAD"]
            d_str = f"DINO={np.mean(dino_v):.2f}" if dino_v else ""
            s_str = f"SubAD={np.mean(sub_v):.2f}" if sub_v else ""
            o_str = f"Ours={np.mean(our_v):.2f} (PRO={np.mean(our_p):.2f})" if our_v else ""
            print(
                f"[PROGRESS] {cat_idx}/{len(plan)} ({ds}/{cat}) done in {cat_sec:.1f}s (total {elapsed_total/60:.1f}m) | "
                f"{hi_lbl} I-AUC: {d_str} | {s_str} | {o_str}",
                flush=True,
            )

            if device.type == "cuda":
                torch.cuda.empty_cache()

        final_summary = aggregate_summary(all_rows)
        print("\n==================== FINAL SUMMARY TABLE ====================", flush=True)
        for row in final_summary:
            print(
                f"{row['dataset']:<8} | {row['shift']:<6} | {row['setting']:<13} | {row['method']:<18} | "
                f"I-AUC={row['i_auroc_mean']}±{row['i_auroc_std']} | I-AP={row['i_aupr_mean']} | "
                f"P-AUC={row['p_auroc_mean']} | P-PRO={row['p_pro_mean']} | R@1%={row['rec_fpr1_mean']}",
                flush=True,
            )

        metadata["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        metadata["total_runtime_seconds"] = round(time.monotonic() - t_global_start, 2)
        (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"\n[run] ALL DONE in {metadata['total_runtime_seconds']/60:.2f} min.", flush=True)
        return 0
    finally:
        if tmp_syn_dir is not None:
            tmp_syn_dir.cleanup()

if __name__ == "__main__":
    raise SystemExit(main())
