from __future__ import annotations

import csv
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DATASET_URLS = {
    "mvtec": "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz",
    "visa": "https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar",
    "btad": "https://avires.dimi.uniud.it/papers/btad/btad.zip",
    "mvtec_ad2": "https://mvtec-datasets.com/datasets/mvtec_ad2/mvtec_ad_2.tar.gz",
}

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

MVTEC_TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}

VISA_CATEGORIES = [
    "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
    "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
]

BTAD_CATEGORIES = ["01", "02", "03"]

MVTEC_AD2_CATEGORIES = [
    "can", "fabric", "fruit_jelly", "rice",
    "sheet_metal", "vial", "wallplugs", "walnuts",
]

@dataclass
class SampleRecord:
    image_path: Path
    label: int
    mask_path: Path | None = None
    defect_type: str = "good"

@dataclass
class CategoryData:
    dataset: str
    category: str
    train_normals: list[SampleRecord]
    test_normals: list[SampleRecord]
    test_anomalies: list[SampleRecord]

def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 10_000_000:
        print(f"[data] Reusing cached archive: {dst}", flush=True)
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[data] Downloading {url} -> {dst} ...", flush=True)
    if shutil.which("curl"):
        cmd = ["curl", "-fL", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(tmp), url]
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"curl failed downloading {url} (rc={proc.returncode})")
    else:
        urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    print(f"[data] Downloaded {dst.name} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)

def ensure_dataset(dataset: str, data_root: Path) -> Path:
    dataset = dataset.lower()
    if dataset not in DATASET_URLS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    ds_dir = data_root / dataset
    marker = ds_dir / ".extracted_ok"
    if marker.exists():
        return ds_dir

    ds_dir.mkdir(parents=True, exist_ok=True)
    url = DATASET_URLS[dataset]
    archive_name = url.rsplit("/", 1)[-1]

    if dataset == "mvtec_ad2" and shutil.which("curl") and shutil.which("tar"):
        print(f"[data] Stream-downloading & extracting {url} -> {ds_dir} ...", flush=True)
        p_curl = subprocess.Popen(
            ["curl", "-fL", "--retry", "5", "--retry-delay", "3", url],
            stdout=subprocess.PIPE,
        )
        p_tar = subprocess.Popen(
            ["tar", "-xzf", "-", "-C", str(ds_dir)],
            stdin=p_curl.stdout,
        )
        assert p_curl.stdout is not None
        p_curl.stdout.close()
        rc_tar = p_tar.wait()
        rc_curl = p_curl.wait()
        if rc_curl != 0 or rc_tar != 0:
            raise RuntimeError(f"Streaming extract failed for {dataset} (curl={rc_curl}, tar={rc_tar})")
        marker.write_text("ok\n", encoding="utf-8")
        return ds_dir

    archive_path = data_root / "_archives" / archive_name
    _download_file(url, archive_path)

    print(f"[data] Extracting {archive_path.name} -> {ds_dir} ...", flush=True)
    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(ds_dir)
    else:
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(ds_dir)

    marker.write_text("ok\n", encoding="utf-8")
    archive_path.unlink(missing_ok=True)
    return ds_dir

def _find_root_with_subdir(base: Path, probe_name: str) -> Path:
    if (base / probe_name).is_dir():
        return base
    for p in base.rglob(probe_name):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError(f"Could not locate '{probe_name}' under {base}")

def _list_images(folder: Path) -> list[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])

def load_mvtec_category(ds_dir: Path, category: str) -> CategoryData:
    root = _find_root_with_subdir(ds_dir, category)
    cat_dir = root / category
    train_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(cat_dir / "train" / "good")]
    test_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(cat_dir / "test" / "good")]

    test_anomalies: list[SampleRecord] = []
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    for sub in sorted(test_dir.iterdir()):
        if not sub.is_dir() or sub.name == "good":
            continue
        for img_p in _list_images(sub):
            mask_p = gt_dir / sub.name / f"{img_p.stem}_mask.png"
            if not mask_p.exists():
                mask_p = gt_dir / sub.name / f"{img_p.stem}.png"
            test_anomalies.append(SampleRecord(img_p, 1, mask_p if mask_p.exists() else None, sub.name))

    return CategoryData("mvtec", category, train_normals, test_normals, test_anomalies)

def load_btad_category(ds_dir: Path, category: str) -> CategoryData:
    root = _find_root_with_subdir(ds_dir, category)
    cat_dir = root / category
    train_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(cat_dir / "train" / "ok")]
    test_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(cat_dir / "test" / "ok")]

    test_anomalies: list[SampleRecord] = []
    gt_dir = cat_dir / "ground_truth" / "ko"
    for img_p in _list_images(cat_dir / "test" / "ko"):
        mask_p = None
        for ext in (".png", ".bmp", ".jpg"):
            cand = gt_dir / f"{img_p.stem}{ext}"
            if cand.exists():
                mask_p = cand
                break
        test_anomalies.append(SampleRecord(img_p, 1, mask_p, "ko"))

    return CategoryData("btad", category, train_normals, test_normals, test_anomalies)

def load_visa_category(ds_dir: Path, category: str) -> CategoryData:
    root = _find_root_with_subdir(ds_dir, category)
    split_csv = root / "split_csv" / "1cls.csv"
    train_normals: list[SampleRecord] = []
    test_normals: list[SampleRecord] = []
    test_anomalies: list[SampleRecord] = []

    if split_csv.exists():
        with split_csv.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["object"] != category:
                    continue
                img_p = root / row["image"]
                mask_rel = (row.get("mask") or "").strip()
                mask_p = (root / mask_rel) if mask_rel else None
                if mask_p is not None and not mask_p.exists():
                    mask_p = None
                is_anom = row["label"].strip().lower() != "normal"
                rec = SampleRecord(img_p, 1 if is_anom else 0, mask_p, "anomaly" if is_anom else "good")
                if row["split"].strip().lower() == "train":
                    if not is_anom:
                        train_normals.append(rec)
                else:
                    if is_anom:
                        test_anomalies.append(rec)
                    else:
                        test_normals.append(rec)
    else:
        cat_dir = root / category / "Data"
        normals = _list_images(cat_dir / "Images" / "Normal")
        n_test = max(10, int(0.1 * len(normals)))
        train_normals = [SampleRecord(p, 0, None, "good") for p in normals[:-n_test]]
        test_normals = [SampleRecord(p, 0, None, "good") for p in normals[-n_test:]]
        for img_p in _list_images(cat_dir / "Images" / "Anomaly"):
            mask_p = cat_dir / "Masks" / "Anomaly" / f"{img_p.stem}.png"
            test_anomalies.append(SampleRecord(img_p, 1, mask_p if mask_p.exists() else None, "anomaly"))

    return CategoryData("visa", category, train_normals, test_normals, test_anomalies)

def load_mvtec_ad2_category(ds_dir: Path, category: str) -> CategoryData:
    root = _find_root_with_subdir(ds_dir, category)
    cat_dir = root / category
    train_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(cat_dir / "train" / "good")]
    pub_dir = cat_dir / "test_public"
    test_normals = [SampleRecord(p, 0, None, "good") for p in _list_images(pub_dir / "good")]
    test_anomalies: list[SampleRecord] = []
    gt_dir = pub_dir / "ground_truth" / "bad"
    for img_p in _list_images(pub_dir / "bad"):
        mask_p = gt_dir / f"{img_p.stem}_mask.png"
        if not mask_p.exists():
            mask_p = gt_dir / f"{img_p.stem}.png"
        test_anomalies.append(SampleRecord(img_p, 1, mask_p if mask_p.exists() else None, "bad"))
    return CategoryData("mvtec_ad2", category, train_normals, test_normals, test_anomalies)

def load_category(dataset: str, data_root: Path, category: str) -> CategoryData:
    ds_dir = ensure_dataset(dataset, data_root)
    dataset = dataset.lower()
    if dataset == "mvtec":
        return load_mvtec_category(ds_dir, category)
    if dataset == "visa":
        return load_visa_category(ds_dir, category)
    if dataset == "btad":
        return load_btad_category(ds_dir, category)
    if dataset == "mvtec_ad2":
        return load_mvtec_ad2_category(ds_dir, category)
    raise ValueError(f"Unsupported dataset: {dataset}")

def list_categories(dataset: str) -> list[str]:
    return {
        "mvtec": MVTEC_CATEGORIES,
        "visa": VISA_CATEGORIES,
        "btad": BTAD_CATEGORIES,
        "mvtec_ad2": MVTEC_AD2_CATEGORIES,
    }[dataset.lower()]

def load_mask_binary(mask_path: Path | None, size: tuple[int, int]) -> np.ndarray:
    h, w = size
    if mask_path is None or not mask_path.exists():
        return np.zeros((h, w), dtype=np.uint8)
    m = Image.open(mask_path).convert("L").resize((w, h), resample=Image.NEAREST)
    arr = np.asarray(m)
    return (arr > 0).astype(np.uint8)

def sample_disjoint_fewshot(
    n_train_normals: int,
    n_test_normals: int,
    n_test_anomalies: int,
    k_shot: int,
    n_contam: int,
    max_contam_reserve: int,
    seed: int,
) -> dict[str, Any]:

    rng = np.random.default_rng(seed)
    perm_train = rng.permutation(n_train_normals)
    perm_anom = rng.permutation(n_test_anomalies)

    reserve = min(max_contam_reserve, max(0, n_test_anomalies // 3))
    c = min(n_contam, reserve, max(0, k_shot - 1))
    n_clean = min(k_shot - c, n_train_normals)

    ref_train_norm_idx = perm_train[:n_clean].tolist()
    ref_anom_idx = perm_anom[:c].tolist()
    eval_anom_idx = perm_anom[reserve:].tolist()
    eval_norm_idx = list(range(n_test_normals))

    return {
        "ref_train_norm_idx": ref_train_norm_idx,
        "ref_anom_idx": ref_anom_idx,
        "eval_norm_idx": eval_norm_idx,
        "eval_anom_idx": eval_anom_idx,
        "effective_k": n_clean + len(ref_anom_idx),
        "effective_contam": len(ref_anom_idx),
        "contam_ratio": len(ref_anom_idx) / max(n_clean + len(ref_anom_idx), 1),
    }
