from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

def gaussian_smooth_2d(maps: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    if sigma <= 0:
        return maps
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=maps.device, dtype=maps.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    x = maps.unsqueeze(1)
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    x = F.conv2d(x, k1d.view(1, 1, 1, -1))
    x = F.conv2d(x, k1d.view(1, 1, -1, 1))
    return x.squeeze(1)

def upsample_maps(patch_maps: torch.Tensor, out_size: int = 224, smooth_sigma_grid: float = 1.0) -> np.ndarray:
    smoothed = gaussian_smooth_2d(patch_maps, sigma=smooth_sigma_grid)
    up = F.interpolate(
        smoothed.unsqueeze(1),
        size=(out_size, out_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    return up.detach().cpu().numpy().astype(np.float32)

def tail_image_score(patch_scores: torch.Tensor, top_frac: float = 0.01) -> np.ndarray:
    b, p = patch_scores.shape
    k = max(1, int(round(p * top_frac)))
    topk = torch.topk(patch_scores, k=k, dim=1).values
    return topk.mean(dim=1).detach().cpu().numpy().astype(np.float64)

def _min_cosine_dist_chunked(query: torch.Tensor, bank: torch.Tensor, chunk_q: int = 4096) -> tuple[torch.Tensor, torch.Tensor]:
    q_n = query.shape[0]
    min_d = torch.empty(q_n, device=query.device, dtype=query.dtype)
    min_i = torch.empty(q_n, device=query.device, dtype=torch.long)
    bank_t = bank.T
    for s in range(0, q_n, chunk_q):
        e = min(q_n, s + chunk_q)
        sim = torch.matmul(query[s:e], bank_t)
        max_sim, argmax = sim.max(dim=1)
        min_d[s:e] = (1.0 - max_sim).clamp_min(0.0)
        min_i[s:e] = argmax
    return min_d, min_i

def _topk_cosine_dist_chunked(query: torch.Tensor, bank: torch.Tensor, k: int, chunk_q: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    k_eff = min(k, bank.shape[0])
    q_n = query.shape[0]
    vals = torch.empty((q_n, k_eff), device=query.device, dtype=query.dtype)
    idxs = torch.empty((q_n, k_eff), device=query.device, dtype=torch.long)
    bank_t = bank.T
    for s in range(0, q_n, chunk_q):
        e = min(q_n, s + chunk_q)
        sim = torch.matmul(query[s:e], bank_t)
        top_sim, top_idx = torch.topk(sim, k=k_eff, dim=1, largest=True)
        vals[s:e] = (1.0 - top_sim).clamp_min(0.0)
        idxs[s:e] = top_idx
    return vals, idxs

@dataclass
class DetectorOutput:
    image_scores: np.ndarray
    pixel_maps: np.ndarray
    extra: dict[str, Any]

class PatchCoreFS:
    def __init__(self, k_nn: int = 3, top_frac: float = 0.01) -> None:
        self.k_nn = k_nn
        self.top_frac = top_frac

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        **_kwargs: Any,
    ) -> DetectorOutput:
        bank = ref_sem.reshape(-1, ref_sem.shape[-1])
        n_test, p, d = test_sem.shape
        q = test_sem.reshape(-1, d)
        dists, _ = _topk_cosine_dist_chunked(q, bank, k=self.k_nn)
        scores = dists.mean(dim=1).reshape(n_test, p)
        img_scores = tail_image_score(scores, top_frac=self.top_frac)
        pmaps = upsample_maps(scores.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(img_scores, pmaps, {})

class SoftPatchFS:
    def __init__(self, k_density: int = 5, prune_ratio: float = 0.10, top_frac: float = 0.01) -> None:
        self.k_density = k_density
        self.prune_ratio = prune_ratio
        self.top_frac = top_frac

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        **_kwargs: Any,
    ) -> DetectorOutput:
        bank = ref_sem.reshape(-1, ref_sem.shape[-1])
        m = bank.shape[0]
        k = min(self.k_density + 1, m)
        d_self, _ = _topk_cosine_dist_chunked(bank, bank, k=k)
        outlier_score = d_self[:, 1:].mean(dim=1) if k > 1 else torch.zeros(m, device=bank.device)

        keep_n = max(1, int(round(m * (1.0 - self.prune_ratio))))
        keep_idx = torch.topk(outlier_score, k=keep_n, largest=False).indices
        clean_bank = bank[keep_idx]
        clean_out = outlier_score[keep_idx]

        norm_out = (clean_out - clean_out.min()) / (clean_out.max() - clean_out.min() + 1e-6)
        bank_weights = 1.0 + norm_out

        n_test, p, d = test_sem.shape
        q = test_sem.reshape(-1, d)
        min_d, min_i = _min_cosine_dist_chunked(q, clean_bank)
        weighted_d = (min_d * bank_weights[min_i]).reshape(n_test, p)

        img_scores = tail_image_score(weighted_d, top_frac=self.top_frac)
        pmaps = upsample_maps(weighted_d.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(img_scores, pmaps, {"kept_patches": int(keep_n)})

class AnomalyDINO:
    def __init__(self, top_frac: float = 0.01) -> None:
        self.top_frac = top_frac

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        **_kwargs: Any,
    ) -> DetectorOutput:
        bank = ref_sem.reshape(-1, ref_sem.shape[-1])
        n_test, p, d = test_sem.shape
        min_d, _ = _min_cosine_dist_chunked(test_sem.reshape(-1, d), bank)
        scores = min_d.reshape(n_test, p)
        img_scores = tail_image_score(scores, top_frac=self.top_frac)
        pmaps = upsample_maps(scores.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(img_scores, pmaps, {})

class AnomalyDINO_LOIO_Clean:

    def __init__(self, z_thresh: float = 2.5, top_frac: float = 0.01) -> None:
        self.z_thresh = z_thresh
        self.top_frac = top_frac

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        **_kwargs: Any,
    ) -> DetectorOutput:
        n_ref, p, d = ref_sem.shape
        dropped = 0
        if n_ref >= 4:
            loio_img_scores = []
            for i in range(n_ref):
                others = torch.cat([ref_sem[:i], ref_sem[i + 1 :]], dim=0).reshape(-1, d)
                min_d, _ = _min_cosine_dist_chunked(ref_sem[i], others)
                k_top = max(1, int(round(p * self.top_frac)))
                loio_img_scores.append(float(torch.topk(min_d, k=k_top).values.mean().item()))
            arr = np.asarray(loio_img_scores, dtype=np.float64)
            med = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med))) * 1.4826 + 1e-6
            z = (arr - med) / mad
            keep_mask = z <= self.z_thresh
            if keep_mask.sum() < 2:
                keep_idx = np.argsort(arr)[: max(2, n_ref // 2)]
                keep_mask = np.zeros(n_ref, dtype=bool)
                keep_mask[keep_idx] = True
            dropped = int((~keep_mask).sum())
            ref_clean = ref_sem[torch.as_tensor(keep_mask, device=ref_sem.device)]
        else:
            ref_clean = ref_sem

        bank = ref_clean.reshape(-1, d)
        n_test = test_sem.shape[0]
        min_d, _ = _min_cosine_dist_chunked(test_sem.reshape(-1, d), bank)
        scores = min_d.reshape(n_test, p)
        img_scores = tail_image_score(scores, top_frac=self.top_frac)
        pmaps = upsample_maps(scores.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(img_scores, pmaps, {"dropped_images": dropped})

class SubspaceAD:

    def __init__(self, var_ratio: float = 0.99, top_frac: float = 0.01) -> None:
        self.var_ratio = var_ratio
        self.top_frac = top_frac

    @staticmethod
    def _fit_pca(X: torch.Tensor, var_ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m, d = X.shape
        mu = X.mean(dim=0, keepdim=True)
        Xc = X - mu
        cov = (Xc.T @ Xc) / max(1, m - 1)
        cov = 0.5 * (cov + cov.T) + 1e-6 * torch.eye(d, device=X.device, dtype=X.dtype)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = eigvals.flip(0).clamp_min(0.0)
        eigvecs = eigvecs.flip(1)
        total_var = eigvals.sum().clamp_min(1e-12)
        cum = torch.cumsum(eigvals, dim=0) / total_var
        r = int(torch.searchsorted(cum, torch.tensor(var_ratio, device=X.device)).item()) + 1
        r = max(1, min(r, d - 1, max(1, m - 1)))
        U = eigvecs[:, :r]
        return mu, U, eigvals

    @staticmethod
    def _residual(Z: torch.Tensor, mu: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        Zc = Z - mu
        proj = (Zc @ U) @ U.T
        return torch.linalg.norm(Zc - proj, dim=-1)

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        **_kwargs: Any,
    ) -> DetectorOutput:
        X = ref_sem.reshape(-1, ref_sem.shape[-1]).float()
        mu, U, eigvals = self._fit_pca(X, self.var_ratio)
        n_test, p, d = test_sem.shape
        res = self._residual(test_sem.reshape(-1, d).float(), mu, U).reshape(n_test, p)
        img_scores = tail_image_score(res, top_frac=self.top_frac)
        pmaps = upsample_maps(res.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(
            img_scores,
            pmaps,
            {"subspace_rank": int(U.shape[1]), "top10_eigvals": eigvals[:10].cpu().tolist()},
        )

class RoSpecSubAD:

    def __init__(
        self,
        var_ratio: float = 0.99,
        freq_var_ratio: float = 0.95,
        use_loio: bool = True,
        use_irls: bool = True,
        use_purified: bool = True,
        use_wavelet: bool = True,
        use_tita: bool = True,
        irls_iters: int = 5,
        loio_gamma: float = 1.5,
        loio_beta: float = 1.5,
        irls_gamma: float = 1.5,
        irls_beta: float = 1.5,
        purify_thresh: float = 0.40,
        lambda_sub: float = 0.25,
        lambda_freq: float = 0.10,
        tita_inlier_q: float = 0.75,
        tita_alpha_max: float = 0.85,
        tita_drift_k: float = 2.0,
        top_frac: float = 0.01,
    ) -> None:
        self.var_ratio = var_ratio
        self.freq_var_ratio = freq_var_ratio
        self.use_loio = use_loio
        self.use_irls = use_irls
        self.use_purified = use_purified
        self.use_wavelet = use_wavelet
        self.use_tita = use_tita
        self.irls_iters = irls_iters
        self.loio_gamma = loio_gamma
        self.loio_beta = loio_beta
        self.irls_gamma = irls_gamma
        self.irls_beta = irls_beta
        self.purify_thresh = purify_thresh
        self.lambda_sub = lambda_sub
        self.lambda_freq = lambda_freq
        self.tita_inlier_q = tita_inlier_q
        self.tita_alpha_max = tita_alpha_max
        self.tita_drift_k = tita_drift_k
        self.top_frac = top_frac

    @staticmethod
    def _bice_zscore(scores_np: torch.Tensor, is_batched_zeroshot: bool = False) -> torch.Tensor:

        n_img, _ = scores_np.shape
        s = scores_np.float()
        q95_img = torch.quantile(s, 0.95, dim=1)
        q99_img = torch.quantile(s, 0.99, dim=1)

        if is_batched_zeroshot:
            q_img = 0.15
        elif n_img <= 3:
            q_img = 0.50
        else:
            q_img = 0.35

        m_env = torch.quantile(q95_img, q_img)
        u_env = torch.quantile(q99_img, q_img)
        sigma_env = torch.clamp(u_env - m_env, min=0.15 * float(u_env.item()) + 1e-4)
        return (s - u_env) / sigma_env

    @staticmethod
    def _ref_tail_scale(x: torch.Tensor) -> tuple[float, float]:
        xf = x.float()
        med = float(torch.median(xf).item())
        q98 = float(torch.quantile(xf, 0.98).item())
        spread = max(q98 - med, 1e-5)
        return med, spread

    def _compute_loio_patch_weights(
        self,
        ref_feats: torch.Tensor,
        grid_size: int,
        is_batched_zeroshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_ref, p, d = ref_feats.shape
        if n_ref < 2 or not self.use_loio:
            ones = torch.ones(n_ref * p, device=ref_feats.device, dtype=torch.float32)
            zeros = torch.zeros(n_ref * p, device=ref_feats.device, dtype=torch.float32)
            return ones, zeros

        peer_cap = 16
        n_peers = min(n_ref - 1, peer_cap)
        other_dists = torch.empty((n_ref, p, n_peers), device=ref_feats.device, dtype=torch.float32)
        for i in range(n_ref):
            xi = ref_feats[i].float()
            peers = [j for j in range(n_ref) if j != i]
            if len(peers) > n_peers:
                step = len(peers) / n_peers
                peers = [peers[int(k * step)] for k in range(n_peers)]
            for col, j in enumerate(peers):
                sim = xi @ ref_feats[j].float().T
                other_dists[i, :, col] = (1.0 - sim.max(dim=1).values).clamp_min(0.0)

        sorted_d, _ = torch.sort(other_dists, dim=-1)
        k_idx = n_peers // 2
        consensus_np = sorted_d[:, :, k_idx]
        consensus_d = consensus_np.reshape(-1)

        z_raw = self._bice_zscore(consensus_np, is_batched_zeroshot=is_batched_zeroshot)
        if grid_size * grid_size == p:
            z_map = z_raw.reshape(n_ref, 1, grid_size, grid_size)
            z_smooth = F.avg_pool2d(z_map, kernel_size=3, stride=1, padding=1).reshape(n_ref, p)
            z_eff = (0.65 * z_raw + 0.35 * z_smooth).reshape(-1)
        else:
            z_eff = z_raw.reshape(-1)

        excess = (z_eff - self.loio_gamma).clamp_min(0.0)
        w0 = 1.0 / (1.0 + (excess / self.loio_beta) ** 2)
        w0 = torch.where(z_eff > 4.0, w0 * 0.01, w0)
        return w0, consensus_d

    def _fit_robust_subspace(
        self,
        X: torch.Tensor,
        w0: torch.Tensor,
        var_ratio: float,
        n_ref: int,
        p: int,
        is_batched_zeroshot: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
        m, d = X.shape
        w = w0.clone().float()
        run_irls = self.use_irls and (n_ref >= 2)
        n_iters = self.irls_iters if run_irls else 1

        mu = X.mean(dim=0, keepdim=True)
        U = torch.eye(d, 1, device=X.device, dtype=torch.float32)
        eigvals = torch.ones(d, device=X.device, dtype=torch.float32)
        res = torch.zeros(m, device=X.device, dtype=torch.float32)
        eye_d = torch.eye(d, device=X.device, dtype=torch.float32)

        for _ in range(n_iters):
            w_sum = w.sum().clamp_min(1e-8)
            w_norm = w / w_sum
            mu = (w_norm.unsqueeze(1) * X).sum(dim=0, keepdim=True)
            Xc = X - mu
            Xw = Xc * torch.sqrt(w_norm).unsqueeze(1)
            cov = Xw.T @ Xw
            cov = 0.5 * (cov + cov.T) + 1e-6 * eye_d
            eigvals, eigvecs = torch.linalg.eigh(cov)
            eigvals = eigvals.flip(0).clamp_min(0.0)
            eigvecs = eigvecs.flip(1)

            total_var = eigvals.sum().clamp_min(1e-12)
            cum = torch.cumsum(eigvals, dim=0) / total_var
            r = int(torch.searchsorted(cum, torch.tensor(var_ratio, device=X.device)).item()) + 1
            eff_n = int((w > 0.1).sum().item())
            r = max(1, min(r, d - 1, max(1, eff_n - 1)))
            U = eigvecs[:, :r]

            proj = (Xc @ U) @ U.T
            res = torch.linalg.norm(Xc - proj, dim=-1)

            if run_irls:
                z_res = self._bice_zscore(res.reshape(n_ref, p), is_batched_zeroshot=is_batched_zeroshot).reshape(-1)
                excess = (z_res - self.irls_gamma).clamp_min(0.0)
                w_irls = 1.0 / (1.0 + (excess / self.irls_beta) ** 2)
                w_irls = torch.where(z_res > 4.0, w_irls * 0.01, w_irls)
                w = w0 * w_irls

        trusted = w > 0.5
        res_ref = res[trusted] if trusted.sum() > 32 else res
        ref_med, ref_spread = self._ref_tail_scale(res_ref)
        return mu, U, w, eigvals, ref_med, ref_spread

    def _estimate_ref_orthogonal_drift(
        self,
        ref_feats: torch.Tensor,
        w_flat: torch.Tensor,
        mu: torch.Tensor,
        U: torch.Tensor,
    ) -> float:
        n_ref, p, d = ref_feats.shape
        if n_ref < 2:
            return 0.02
        w_img = w_flat.reshape(n_ref, p)
        drifts = []
        for i in range(n_ref):
            wi = w_img[i]
            if wi.sum() < 1e-4:
                continue
            mean_i = (wi.unsqueeze(1) * ref_feats[i]).sum(dim=0, keepdim=True) / wi.sum()
            delta = mean_i - mu
            delta_perp = delta - (delta @ U) @ U.T
            drifts.append(float(torch.linalg.norm(delta_perp).item()))
        if not drifts:
            return 0.05
        arr = np.asarray(drifts, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826 + 1e-6
        return max(med + self.tita_drift_k * mad, 0.02)

    def _align_and_score_subspace(
        self,
        test_feats: torch.Tensor,
        mu: torch.Tensor,
        U: torch.Tensor,
        tau_drift: float,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        n_test, p, d = test_feats.shape
        Z = test_feats.float()
        Zc = Z - mu.unsqueeze(0)
        R = Zc - torch.matmul(torch.matmul(Zc, U), U.T)
        raw_res = torch.linalg.norm(R, dim=-1)

        if not self.use_tita:
            return raw_res, Z, 0.0

        k_in = max(16, int(round(p * self.tita_inlier_q)))
        inlier_idx = torch.topk(raw_res, k=k_in, dim=1, largest=False).indices
        gather_idx = inlier_idx.unsqueeze(-1).expand(-1, -1, d)
        R_inliers = torch.gather(R, dim=1, index=gather_idx)

        delta_perp = R_inliers.mean(dim=1, keepdim=True)
        drift_norm = torch.linalg.norm(delta_perp, dim=-1, keepdim=True)

        alpha = (1.0 - tau_drift / (drift_norm + 1e-8)).clamp(min=0.0, max=1.0) * self.tita_alpha_max
        Z_aligned = F.normalize(Z - alpha * delta_perp, p=2, dim=-1)
        R_aligned = R - alpha * delta_perp
        aligned_res = torch.linalg.norm(R_aligned, dim=-1)
        return aligned_res, Z_aligned, float(alpha.mean().item())

    def _score_purified_manifold(
        self,
        X_ref: torch.Tensor,
        w_ref: torch.Tensor,
        loio_ref_d: torch.Tensor,
        Z_test_aligned: torch.Tensor,
        n_ref: int,
    ) -> torch.Tensor:
        n_test, p, d = Z_test_aligned.shape
        if n_ref < 2:
            bank = X_ref
            penalty = torch.ones(X_ref.shape[0], device=X_ref.device, dtype=torch.float32)
            keep_mask = torch.ones(X_ref.shape[0], device=X_ref.device, dtype=torch.bool)
        else:
            keep_mask = w_ref >= self.purify_thresh
            if keep_mask.float().mean().item() < 0.75:
                k_min = max(p, int(round(X_ref.shape[0] * 0.80)))
                keep_idx = torch.topk(w_ref, k=k_min, largest=True).indices
                bank = X_ref[keep_idx]
                bank_w = w_ref[keep_idx]
            else:
                bank = X_ref[keep_mask]
                bank_w = w_ref[keep_mask]
            penalty = 1.0 + 0.6 * (1.0 - bank_w)

        min_d, min_i = _min_cosine_dist_chunked(Z_test_aligned.reshape(-1, d), bank)
        loc_dist = (min_d * penalty[min_i]).reshape(n_test, p)

        if n_ref >= 2 and self.use_loio:
            ref_d = loio_ref_d[keep_mask] if keep_mask.sum() > 32 else loio_ref_d
            med_l, spread_l = self._ref_tail_scale(ref_d)
        else:
            sim_self = X_ref @ X_ref.T
            sim_self.fill_diagonal_(-1.0)
            self_nn_d = (1.0 - sim_self.max(dim=1).values).clamp_min(0.0)
            med_l, spread_l = self._ref_tail_scale(self_nn_d)
        return (loc_dist - med_l) / (spread_l + 1e-6)

    @torch.inference_mode()
    def fit_predict(
        self,
        ref_sem: torch.Tensor,
        test_sem: torch.Tensor,
        grid_size: int,
        out_size: int = 224,
        ref_freq: torch.Tensor | None = None,
        test_freq: torch.Tensor | None = None,
        is_batched_zeroshot: bool = False,
    ) -> DetectorOutput:
        n_ref, p, d_sem = ref_sem.shape
        X_sem = ref_sem.reshape(-1, d_sem).float()

        w0_sem, loio_d_sem = self._compute_loio_patch_weights(
            ref_sem, grid_size, is_batched_zeroshot=is_batched_zeroshot
        )
        mu_s, U_s, w_s, eig_s, med_s, spread_s = self._fit_robust_subspace(
            X_sem, w0_sem, self.var_ratio, n_ref=n_ref, p=p, is_batched_zeroshot=is_batched_zeroshot
        )
        tau_s = self._estimate_ref_orthogonal_drift(ref_sem.float(), w_s, mu_s, U_s)
        res_s, test_sem_aligned, mean_alpha_s = self._align_and_score_subspace(test_sem, mu_s, U_s, tau_s)
        z_sub = (res_s - med_s) / (spread_s + 1e-6)

        if self.use_purified:
            if is_batched_zeroshot and n_ref >= 2:
                loio_map = loio_d_sem.reshape(n_ref, p)
                med_b, spread_b = self._ref_tail_scale(loio_d_sem)
                z_loc = (loio_map - med_b) / (spread_b + 1e-6)
                fused_sem = z_loc + self.lambda_sub * z_sub.clamp_min(0.0)
            else:
                z_loc = self._score_purified_manifold(X_sem, w_s, loio_d_sem, test_sem_aligned, n_ref)
                fused_sem = z_loc + self.lambda_sub * z_sub.clamp_min(0.0)
        else:
            fused_sem = z_sub

        mean_alpha_f = 0.0
        freq_rank = 0
        if self.use_wavelet and ref_freq is not None and test_freq is not None:
            d_freq = ref_freq.shape[-1]
            X_freq = ref_freq.reshape(-1, d_freq).float()
            w0_freq, _ = self._compute_loio_patch_weights(
                ref_freq, grid_size, is_batched_zeroshot=is_batched_zeroshot
            )
            w0_joint = torch.minimum(w0_sem, w0_freq)
            mu_f, U_f, w_f, _, med_f, spread_f = self._fit_robust_subspace(
                X_freq, w0_joint, self.freq_var_ratio, n_ref=n_ref, p=p, is_batched_zeroshot=is_batched_zeroshot
            )
            tau_f = self._estimate_ref_orthogonal_drift(ref_freq.float(), w_f, mu_f, U_f)
            res_f, _, mean_alpha_f = self._align_and_score_subspace(test_freq, mu_f, U_f, tau_f)
            z_f_raw = ((res_f - med_f) / (spread_f + 1e-6)).clamp_min(0.0)
            z_f_bounded = 3.0 * torch.tanh(z_f_raw / 3.0)
            fused = fused_sem + self.lambda_freq * z_f_bounded
            freq_rank = int(U_f.shape[1])
        else:
            fused = fused_sem

        n_test = test_sem.shape[0]
        img_scores = tail_image_score(fused, top_frac=self.top_frac)
        pmaps = upsample_maps(fused.reshape(n_test, grid_size, grid_size), out_size=out_size)
        return DetectorOutput(
            img_scores,
            pmaps,
            {
                "sem_rank": int(U_s.shape[1]),
                "freq_rank": freq_rank,
                "mean_patch_weight": float(w_s.mean().item()),
                "suppressed_patch_pct": round(100.0 * float((w_s < self.purify_thresh).float().mean().item()), 2),
                "tau_drift_sem": round(tau_s, 4),
                "mean_tita_alpha_sem": round(mean_alpha_s, 4),
                "mean_tita_alpha_freq": round(mean_alpha_f, 4),
                "top10_eigvals": eig_s[:10].cpu().tolist(),
            },
        )

def build_method(name: str) -> Any:
    registry = {
        "PatchCoreFS": lambda: PatchCoreFS(k_nn=3),
        "SoftPatchFS": lambda: SoftPatchFS(k_density=5, prune_ratio=0.10),
        "AnomalyDINO": lambda: AnomalyDINO(),
        "AnomalyDINO_LOIO": lambda: AnomalyDINO_LOIO_Clean(z_thresh=2.5),
        "SubspaceAD": lambda: SubspaceAD(var_ratio=0.99),
        "RoSpec_SubOnly": lambda: RoSpecSubAD(use_loio=True, use_irls=True, use_purified=False, use_wavelet=False, use_tita=False),
        "RoSpec_PurifiedManifold": lambda: RoSpecSubAD(use_loio=True, use_irls=True, use_purified=True, use_wavelet=False, use_tita=False),
        "RoSpec_DualSpec": lambda: RoSpecSubAD(use_loio=True, use_irls=True, use_purified=True, use_wavelet=True, use_tita=False),
        "RoSpec_SubAD": lambda: RoSpecSubAD(use_loio=True, use_irls=True, use_purified=True, use_wavelet=True, use_tita=True),
    }
    if name not in registry:
        raise ValueError(f"Unknown method '{name}'. Available: {list(registry)}")
    return registry[name]()
