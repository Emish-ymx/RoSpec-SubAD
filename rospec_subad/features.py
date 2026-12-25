from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from datasets import SampleRecord

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def apply_capture_shift(img: Image.Image, shift: str | None) -> Image.Image:
    if not shift or shift == "clean":
        return img
    if shift == "dark":
        return ImageEnhance.Brightness(img).enhance(0.45)
    if shift == "bright":
        return ImageEnhance.Brightness(img).enhance(1.65)
    if shift == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.55)
    if shift == "gamma":
        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = np.clip(arr, 0.0, 1.0) ** 1.8
        return Image.fromarray((arr * 255.0).astype(np.uint8))
    if shift == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.8))
    if shift == "noise":
        rng = np.random.default_rng(12345)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        noisy = np.clip(arr + rng.normal(0.0, 0.06, size=arr.shape), 0.0, 1.0)
        return Image.fromarray((noisy * 255.0).astype(np.uint8))
    raise ValueError(f"Unknown capture shift: {shift}")

class WaveletPatchExtractor(nn.Module):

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

    def _pool_stats(self, band: torch.Tensor) -> torch.Tensor:
        g = self.grid_size
        abs_b = band.abs()
        mean_abs = F.adaptive_avg_pool2d(abs_b, (g, g))
        max_abs = F.adaptive_max_pool2d(abs_b, (g, g))
        rms = torch.sqrt(F.adaptive_avg_pool2d(band * band, (g, g)) + 1e-8)
        return torch.cat([mean_abs, max_abs, rms], dim=1)

    @torch.inference_mode()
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
            self._pool_stats(lh1_n),
            self._pool_stats(hl1_n),
            self._pool_stats(hh1_n),
            self._pool_stats(lh2_n),
            self._pool_stats(hl2_n),
            self._pool_stats(hh2_n),
        ]
        feat_map = torch.cat(feats, dim=1)
        b, d, g1, g2 = feat_map.shape
        tokens = feat_map.permute(0, 2, 3, 1).reshape(b, g1 * g2, d)
        return F.normalize(tokens.float(), p=2, dim=-1)

class DualDomainFeatureExtractor(nn.Module):

    BACKBONE_SPECS = {
        "dinov2_vits14_reg": ("vit_small_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9]),
        "dinov2_vitb14_reg": ("vit_base_patch14_reg4_dinov2.lvd142m", [5, 6, 7, 8, 9]),
        "dinov2_vitl14_reg": ("vit_large_patch14_reg4_dinov2.lvd142m", [12, 14, 16, 18, 20]),
    }

    def __init__(
        self,
        backbone_name: str = "dinov2_vitb14_reg",
        image_size: int = 448,
        device: str | torch.device = "cuda",
        synthetic_backbone: bool = False,
    ) -> None:
        super().__init__()
        assert image_size % 14 == 0, f"image_size ({image_size}) must be divisible by 14 for DINOv2"
        self.backbone_name = backbone_name
        self.image_size = image_size
        self.grid_size = image_size // 14
        self.device = torch.device(device)
        self.synthetic_backbone = synthetic_backbone

        self.wavelet = WaveletPatchExtractor(grid_size=self.grid_size).to(self.device)
        self.wavelet.eval()

        if synthetic_backbone:
            torch.manual_seed(0)
            self.dummy_proj = nn.Conv2d(3, 128, kernel_size=14, stride=14, bias=False).to(self.device)
            self.dummy_proj.eval()
            self.sem_dim = 128
            self.model = None
            self.layer_indices = []
        else:
            import timm

            if backbone_name not in self.BACKBONE_SPECS:
                raise ValueError(f"Unknown backbone: {backbone_name}")
            timm_name, self.layer_indices = self.BACKBONE_SPECS[backbone_name]
            print(f"[feat] Loading frozen {timm_name} (img_size={image_size}, layers={self.layer_indices})...", flush=True)
            self.model = timm.create_model(
                timm_name,
                pretrained=True,
                img_size=image_size,
                dynamic_img_size=True,
                num_classes=0,
            ).to(self.device)
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.sem_dim = int(self.model.embed_dim)

        self.to_tensor = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    @torch.inference_mode()
    def extract_batch(self, imgs_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freq_tokens = self.wavelet(imgs_01)

        imgs_norm = self.normalize(imgs_01)
        if self.synthetic_backbone:
            fmap = self.dummy_proj(imgs_norm)
            b, d, g1, g2 = fmap.shape
            sem_tokens = fmap.permute(0, 2, 3, 1).reshape(b, g1 * g2, d)
            sem_tokens = F.normalize(sem_tokens.float(), p=2, dim=-1)
            return sem_tokens, freq_tokens

        inter = self.model.get_intermediate_layers(
            imgs_norm,
            n=self.layer_indices,
            reshape=False,
            return_prefix_tokens=False,
            norm=True,
        )
        stacked = torch.stack([F.normalize(t.float(), p=2, dim=-1) for t in inter], dim=0)
        sem_tokens = F.normalize(stacked.mean(dim=0), p=2, dim=-1)
        return sem_tokens, freq_tokens

    @torch.inference_mode()
    def extract_records(
        self,
        records: Sequence[SampleRecord],
        batch_size: int = 16,
        capture_shift: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sem_list: list[torch.Tensor] = []
        freq_list: list[torch.Tensor] = []
        n = len(records)
        for start in range(0, n, batch_size):
            batch_recs = records[start : start + batch_size]
            tensors = []
            for r in batch_recs:
                img = Image.open(r.image_path).convert("RGB")
                if capture_shift and capture_shift != "clean":
                    img = apply_capture_shift(img, capture_shift)
                tensors.append(self.to_tensor(img))
            batch_t = torch.stack(tensors, dim=0).to(self.device, non_blocking=True)
            s_tok, f_tok = self.extract_batch(batch_t)
            sem_list.append(s_tok.cpu())
            freq_list.append(f_tok.cpu())
        return torch.cat(sem_list, dim=0), torch.cat(freq_list, dim=0)
