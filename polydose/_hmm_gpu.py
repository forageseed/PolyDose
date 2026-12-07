"""Optional PyTorch CUDA backend for the polyploid Li-Stephens HMM."""
from __future__ import annotations

import functools
import os
from typing import Sequence

import numpy as np

from .hmm import (
    DEFAULT_READ_ERR,
    DEFAULT_SEQ_ERR,
    DEFAULT_UNIF,
    _dosage_freq_logs,
    _initial_prior,
    build_hap_membership,
    build_states,
    prepare_observations,
)
from .model_priors import _validate_alpha, phred_to_error


def _import_torch():
    try:
        import torch  # type: ignore
    except ImportError:
        return None
    return torch


def gpu_available() -> bool:
    """Return True when PyTorch is importable and at least one CUDA GPU is ready."""
    torch = _import_torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def gpu_device_info(device: str | None = None) -> str:
    """Return a concise CUDA device and free/total VRAM string."""
    torch = _import_torch()
    if torch is None or not gpu_available():
        return "unavailable"
    dev = torch.device(device or "cuda:0")
    try:
        props = torch.cuda.get_device_properties(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        gb = float(1024 ** 3)
        return f"{props.name} ({free_b / gb:.1f}/{total_b / gb:.1f} GiB free)"
    except Exception:
        return str(dev)


def _require_torch():
    torch = _import_torch()
    if torch is None:
        raise RuntimeError(
            "GPU HMM backend requires PyTorch with CUDA support (`pip install torch`), "
            "or use --hmm-engine auto / rust / python."
        )
    return torch


@functools.lru_cache(maxsize=4)
def _sparse_transition_support(num_haps: int, ploidy: int):
    c, nt = build_states(num_haps, ploidy)
    n = nt.T.tocsr()
    m = build_hap_membership(c, num_haps, ploidy)
    return c, nt.tocoo(), n.tocoo(), m


def _to_torch_sparse(torch, coo, device):
    indices = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.int64, device=device)
    values = torch.tensor(coo.data, dtype=torch.float32, device=device)
    coo_t = torch.sparse_coo_tensor(indices, values, size=coo.shape, dtype=torch.float32, device=device).coalesce()
    if device.type == "cuda":
        try:
            csr_t = coo_t.to_sparse_csr()
            # Probe CSR spmm once on this device/torch build.
            probe = torch.ones((coo.shape[1], 1), dtype=torch.float32, device=device)
            _ = torch.sparse.mm(csr_t, probe)
            return csr_t
        except Exception:
            pass
    return coo_t


def _dosage_given_state_block(torch, q_blk, c_idx):
    """Vectorized Poisson-binomial dosage emission [S_blk, Kst, P+1] on target device."""
    q_copies = q_blk[:, c_idx]  # [S_blk, Kst, P]
    s_blk, kst, ploidy = q_copies.shape
    d_mat = torch.zeros((s_blk, kst, ploidy + 1), dtype=torch.float32, device=q_blk.device)
    d_mat[:, :, 0] = 1.0
    for j in range(ploidy):
        p = q_copies[:, :, j : j + 1]
        one_minus = 1.0 - p
        next_d = torch.empty_like(d_mat)
        next_d[:, :, 0] = d_mat[:, :, 0] * one_minus[:, :, 0]
        next_d[:, :, 1:] = d_mat[:, :, 1:] * one_minus + d_mat[:, :, :-1] * p
        d_mat = next_d
    return d_mat


class TorchHMM:
    """Exact Li-Stephens polyploid HMM executed on PyTorch CUDA (or explicit torch device)."""

    def __init__(self, num_haps: int, ploidy: int = 4, *, device: str | None = None) -> None:
        torch = _require_torch()
        if device is None:
            if not gpu_available():
                raise RuntimeError(
                    "No CUDA GPU is available for --hmm-engine gpu/cuda. Use --hmm-engine auto or rust."
                )
            device = os.environ.get("POLYDOSE_GPU_DEVICE", "cuda:0")
        self.torch = torch
        self.num_haps = int(num_haps)
        self.ploidy = int(ploidy)
        self.device = torch.device(device)

        c_np, nt_coo, n_coo, m_np = _sparse_transition_support(self.num_haps, self.ploidy)
        self.states = c_np
        self.num_states = len(c_np)
        self.c_dev = torch.tensor(c_np, dtype=torch.int64, device=self.device)
        self.nt_dev = _to_torch_sparse(torch, nt_coo, self.device)
        self.n_dev = _to_torch_sparse(torch, n_coo, self.device)
        self.m_dev = torch.tensor(m_np, dtype=torch.float32, device=self.device)
        self.mt_dev = self.m_dev.T.contiguous()

    def _prior_tensor(self, alpha_ibd: float | None):
        prior_np = _initial_prior(self.states, self.num_haps, alpha_ibd)
        if prior_np is None:
            return None
        return self.torch.tensor(prior_np, dtype=self.torch.float32, device=self.device)

    def _site_likelihoods_dev(self, alt, depth, seq_err: float, likelihoods):
        torch = self.torch
        if likelihoods is not None:
            return torch.tensor(np.asarray(likelihoods, dtype=np.float32), dtype=torch.float32, device=self.device)
        lf_np, l1f_np = _dosage_freq_logs(self.ploidy, seq_err)
        lf = torch.tensor(lf_np, dtype=torch.float32, device=self.device)[:, None, None]
        l1f = torch.tensor(l1f_np, dtype=torch.float32, device=self.device)[:, None, None]
        alt_t = torch.tensor(np.asarray(alt, dtype=np.float32), dtype=torch.float32, device=self.device)
        dep_t = torch.tensor(np.asarray(depth, dtype=np.float32), dtype=torch.float32, device=self.device)
        ref_t = (dep_t - alt_t).clamp_min_(0.0)
        ll = lf * alt_t[None, :, :] + l1f * ref_t[None, :, :]  # [P+1, S, B]
        ll = ll.permute(1, 0, 2).contiguous()  # [S, P+1, B]
        ll = ll - ll.amax(dim=1, keepdim=True)
        return torch.exp(ll)

    def _sample_tile_size(self, sc: int, b: int) -> int:
        if b <= 1:
            return b
        bytes_per_sample = max(1, sc * self.num_states * 4)
        if self.device.type == "cuda":
            try:
                free_b, _ = self.torch.cuda.mem_get_info(self.device)
                budget = int(free_b * 0.55)
            except Exception:
                budget = 8 * (1024 ** 3)
        else:
            budget = 2 * (1024 ** 3)
        # Keep reserve for emission tile and intermediates (~256 MiB).
        budget = max(bytes_per_sample, budget - 256 * (1024 ** 2))
        return max(1, min(b, int(budget // bytes_per_sample)))

    def _forward_scan(self, q_dev, l_tile, rho_vals: list[float], unif: float, prior_dev, site_blk: int = 512):
        torch = self.torch
        sc = q_dev.shape[0]
        kst = self.num_states
        b_tile = l_tile.shape[2]
        alpha = torch.empty((sc, kst, b_tile), dtype=torch.float32, device=self.device)
        prev = None
        for s0 in range(0, sc, site_blk):
            s1 = min(sc, s0 + site_blk)
            d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
            e_blk = torch.bmm(d_blk, l_tile[s0:s1])  # [blk, Kst, B_tile]
            for i in range(s1 - s0):
                t = s0 + i
                e_t = e_blk[i]
                if prev is None:
                    x = e_t * (1.0 / kst) if prior_dev is None else e_t * prior_dev[:, None]
                else:
                    r_ = rho_vals[t]
                    if r_ == 0.0:
                        mix = prev
                    else:
                        if prior_dev is None:
                            jmp = (unif / kst) * prev.sum(dim=0, keepdim=True)
                        else:
                            jmp = (unif * prev.sum(dim=0, keepdim=True)) * prior_dev[:, None]
                        mix = (1.0 - r_) * prev + r_ * ((1.0 - unif) * torch.sparse.mm(self.nt_dev, prev) + jmp)
                    x = e_t * mix
                x = x / x.sum(dim=0, keepdim=True).clamp_min_(1e-30)
                alpha[t] = x
                prev = x
        return alpha

    def _backward_step(self, y, r_: float, unif: float, prior_dev):
        torch = self.torch
        if r_ == 0.0:
            beta = y
        else:
            if prior_dev is None:
                jmp = (unif / self.num_states) * y.sum(dim=0, keepdim=True)
            else:
                jmp = unif * torch.matmul(prior_dev[None, :], y)
            beta = (1.0 - r_) * y + r_ * ((1.0 - unif) * torch.sparse.mm(self.n_dev, y) + jmp)
        return beta / beta.sum(dim=0, keepdim=True).clamp_min_(1e-30)

    def call_site(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        q: np.ndarray,
        rho: np.ndarray,
        *,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        anchor_sites: Sequence[int] | None = None,
        alpha_ibd: float | None = None,
    ):
        torch = self.torch
        alt_np = np.asarray(alt)
        depth_np = np.asarray(depth)
        sc, b = alt_np.shape
        anchors = () if anchor_sites is None else tuple(int(s) for s in anchor_sites)
        anchor_map = {site: idx for idx, site in enumerate(anchors)}

        with torch.inference_mode():
            q_dev = torch.tensor(np.asarray(q, dtype=np.float32), dtype=torch.float32, device=self.device)
            l_all = self._site_likelihoods_dev(alt_np, depth_np, seq_err, likelihoods)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_vals = [float(x) for x in rho]
            post_np = np.empty((sc, self.ploidy + 1, b), dtype=np.float32)
            smoothed_np = (
                np.empty((b, len(anchors), self.num_states), dtype=np.float32) if anchors else None
            )

            tile = self._sample_tile_size(sc, b)
            site_blk = 512
            for b0 in range(0, b, tile):
                b1 = min(b, b0 + tile)
                b_cur = b1 - b0
                l_tile = l_all[:, :, b0:b1]
                alpha = self._forward_scan(q_dev, l_tile, rho_vals, unif, prior_dev, site_blk=site_blk)
                post_tile = torch.empty((sc, self.ploidy + 1, b_cur), dtype=torch.float32, device=self.device)
                beta = torch.full((self.num_states, b_cur), 1.0 / self.num_states, dtype=torch.float32, device=self.device)

                for s1 in range(sc, 0, -site_blk):
                    s0 = max(0, s1 - site_blk)
                    d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
                    e_blk = torch.bmm(d_blk, l_tile[s0:s1])
                    for i in range(s1 - s0 - 1, -1, -1):
                        t = s0 + i
                        g = alpha[t] * beta
                        g = g / g.sum(dim=0, keepdim=True).clamp_min_(1e-30)
                        if smoothed_np is not None and t in anchor_map:
                            smoothed_np[b0:b1, anchor_map[t], :] = g.T.detach().cpu().numpy()
                        ratio = g / e_blk[i].clamp_min_(1e-30)
                        p = torch.matmul(d_blk[i].T, ratio) * l_tile[t]
                        post_tile[t] = p / p.sum(dim=0, keepdim=True).clamp_min_(1e-30)
                        if t > 0:
                            beta = self._backward_step(e_blk[i] * beta, rho_vals[t], unif, prior_dev)

                post_np[:, :, b0:b1] = post_tile.detach().cpu().numpy()
                del alpha, post_tile, beta

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if anchor_sites is None:
            return post_np
        return post_np, smoothed_np

    def em_batch(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        q: np.ndarray,
        rho: np.ndarray,
        *,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        alpha_ibd: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        alt_np = np.asarray(alt, dtype=np.float32)
        depth_np = np.asarray(depth, dtype=np.float32)
        sc, b = alt_np.shape

        with torch.inference_mode():
            q_dev = torch.tensor(np.asarray(q, dtype=np.float32), dtype=torch.float32, device=self.device)
            l_all = self._site_likelihoods_dev(alt_np, depth_np, seq_err, likelihoods)
            alt_all = torch.tensor(alt_np, dtype=torch.float32, device=self.device)
            ref_all = (torch.tensor(depth_np, dtype=torch.float32, device=self.device) - alt_all).clamp_min_(0.0)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_vals = [float(x) for x in rho]
            num_acc = torch.zeros((sc, self.num_haps), dtype=torch.float64, device=self.device)
            den_acc = torch.zeros((sc, self.num_haps), dtype=torch.float64, device=self.device)

            tile = self._sample_tile_size(sc, b)
            site_blk = 512
            for b0 in range(0, b, tile):
                b1 = min(b, b0 + tile)
                b_cur = b1 - b0
                l_tile = l_all[:, :, b0:b1]
                alpha = self._forward_scan(q_dev, l_tile, rho_vals, unif, prior_dev, site_blk=site_blk)
                beta = torch.full((self.num_states, b_cur), 1.0 / self.num_states, dtype=torch.float32, device=self.device)

                for s1 in range(sc, 0, -site_blk):
                    s0 = max(0, s1 - site_blk)
                    blk = s1 - s0
                    d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
                    e_blk = torch.bmm(d_blk, l_tile[s0:s1])
                    g_blk = torch.empty((blk, self.num_states, b_cur), dtype=torch.float32, device=self.device)
                    for i in range(blk - 1, -1, -1):
                        t = s0 + i
                        g = alpha[t] * beta
                        g = g / g.sum(dim=0, keepdim=True).clamp_min_(1e-30)
                        g_blk[i] = g
                        if t > 0:
                            beta = self._backward_step(e_blk[i] * beta, rho_vals[t], unif, prior_dev)

                    # Vectorized M-step update over [s0:s1] x [b0:b1].
                    w_blk = torch.matmul(
                        self.mt_dev, g_blk.permute(1, 0, 2).reshape(self.num_states, blk * b_cur)
                    ).reshape(self.num_haps, blk, b_cur).permute(1, 0, 2)  # [blk, H, b_cur]
                    q_s = q_dev[s0:s1, :, None]
                    wa = w_blk * q_s
                    wr = w_blk * (1.0 - q_s)
                    ra = alt_all[s0:s1, None, b0:b1] * wa / wa.sum(dim=1, keepdim=True).clamp_min_(1e-30)
                    rr = ref_all[s0:s1, None, b0:b1] * wr / wr.sum(dim=1, keepdim=True).clamp_min_(1e-30)
                    num_acc[s0:s1] += ra.sum(dim=2).to(torch.float64)
                    den_acc[s0:s1] += (ra + rr).sum(dim=2).to(torch.float64)

                del alpha, beta

            num_np = num_acc.detach().cpu().numpy()
            den_np = den_acc.detach().cpu().numpy()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        return num_np, den_np

    def _fragment_logprob_and_emissions(self, obs_frag, obs_site, obs_allele, q_dev, read_err: float, errors):
        torch = self.torch
        sc = q_dev.shape[0]
        if len(obs_frag) == 0:
            empty_i = torch.empty(0, dtype=torch.int64, device=self.device)
            empty_f = torch.empty((0, self.num_haps), dtype=torch.float32, device=self.device)
            emissions = torch.ones((sc, self.num_states), dtype=torch.float32, device=self.device)
            return empty_i, empty_i, empty_i, empty_i, empty_i, empty_f, empty_f, emissions

        starts_np = np.flatnonzero(np.r_[True, obs_frag[1:] != obs_frag[:-1]])
        sizes_np = np.diff(np.r_[starts_np, len(obs_frag)])
        anchors_np = obs_site[starts_np + sizes_np // 2]
        n_frags = len(starts_np)
        frag_of_obs_np = np.repeat(np.arange(n_frags, dtype=np.int64), sizes_np)

        site_dev = torch.tensor(obs_site.astype(np.int64), dtype=torch.int64, device=self.device)
        allele_dev = torch.tensor(obs_allele.astype(np.float32), dtype=torch.float32, device=self.device)[:, None]
        frag_idx_dev = torch.tensor(frag_of_obs_np, dtype=torch.int64, device=self.device)
        anchors_dev = torch.tensor(anchors_np.astype(np.int64), dtype=torch.int64, device=self.device)

        copied = q_dev[site_dev]  # [M, H]
        p = torch.where(allele_dev == 1.0, copied, 1.0 - copied)
        if errors is None:
            err_t = read_err
        else:
            err_t = torch.tensor(errors.astype(np.float32), dtype=torch.float32, device=self.device)[:, None]
        lp_obs = torch.log((p * (1.0 - err_t) + (1.0 - p) * err_t).clamp_min_(1e-30))
        log_prob = torch.zeros((n_frags, self.num_haps), dtype=torch.float32, device=self.device)
        log_prob.index_add_(0, frag_idx_dev, lp_obs)

        log_e = torch.zeros((sc, self.num_states), dtype=torch.float32, device=self.device)
        block = max(512, min(8192, int(2.5e7 // max(1, self.num_states))))
        for s0 in range(0, n_frags, block):
            s1 = min(n_frags, s0 + block)
            lp = log_prob[s0:s1]
            peak = lp.amax(dim=1, keepdim=True)
            rel = torch.exp(lp - peak)
            log_site = torch.log(rel[:, self.c_dev].mean(dim=2).clamp_min_(1e-30)) + peak
            log_e.index_add_(0, anchors_dev[s0:s1], log_site)
        log_e -= log_e.amax(dim=1, keepdim=True)
        emissions = torch.exp(log_e)
        return (
            torch.tensor(starts_np, dtype=torch.int64, device=self.device),
            torch.tensor(sizes_np, dtype=torch.int64, device=self.device),
            anchors_dev,
            frag_idx_dev,
            site_dev,
            allele_dev,
            log_prob,
            emissions,
        )

    def _smooth_fragment_states(self, emissions, rho_vals: list[float], unif: float, prior_dev):
        torch = self.torch
        sc, kst = emissions.shape
        alpha = torch.empty_like(emissions)
        prev = torch.full((kst, 1), 1.0 / kst, dtype=torch.float32, device=self.device) if prior_dev is None else prior_dev[:, None]
        for t in range(sc):
            r_ = rho_vals[t] if t else 0.0
            if r_ == 0.0:
                pred = prev
            else:
                if prior_dev is None:
                    jmp = (unif / kst) * prev.sum(dim=0, keepdim=True)
                else:
                    jmp = (unif * prev.sum(dim=0, keepdim=True)) * prior_dev[:, None]
                pred = (1.0 - r_) * prev + r_ * ((1.0 - unif) * torch.sparse.mm(self.nt_dev, prev) + jmp)
            x = emissions[t : t + 1].T * pred
            total = float(x.sum().item())
            if total == 0.0:
                emissions[t] = 1.0
                x = pred
                total = float(x.sum().item())
            x = x / total
            alpha[t] = x[:, 0]
            prev = x

        gamma_all = torch.empty_like(alpha)
        beta = torch.full((kst, 1), 1.0 / kst, dtype=torch.float32, device=self.device)
        for t in range(sc - 1, -1, -1):
            g = alpha[t : t + 1].T * beta
            if float(g.max().item()) <= 0.0:
                g = alpha[t : t + 1].T.clone()
            g = g / float(g.sum().item())
            gamma_all[t] = g[:, 0]
            if t > 0:
                y = emissions[t : t + 1].T * beta
                r_ = rho_vals[t]
                if r_ == 0.0:
                    beta = y
                else:
                    if prior_dev is None:
                        jmp = (unif / kst) * y.sum(dim=0, keepdim=True)
                    else:
                        jmp = unif * torch.matmul(prior_dev[None, :], y)
                    beta = (1.0 - r_) * y + r_ * ((1.0 - unif) * torch.sparse.mm(self.n_dev, y) + jmp)
                btot = float(beta.sum().item())
                if btot > 0.0:
                    beta = beta / btot
                else:
                    beta.fill_(1.0 / kst)
        return gamma_all

    def call_reads(
        self,
        obs_frag: np.ndarray,
        obs_site_local: np.ndarray,
        obs_allele: np.ndarray,
        alt_t: np.ndarray,
        depth_t: np.ndarray,
        xr: np.ndarray,
        xs: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        anchor_sites: Sequence[int] | None = None,
        qual: np.ndarray | None = None,
        alpha_ibd: float | None = None,
    ):
        torch = self.torch
        errors = None
        if qual is not None:
            obs_frag, obs_site_local, obs_allele, qual = prepare_observations(
                obs_frag, obs_site_local, obs_allele, len(xr), qual=qual,
            )
            errors = phred_to_error(qual).astype(np.float32)

        with torch.inference_mode():
            xr_dev = torch.tensor(np.asarray(xr, dtype=np.float32), dtype=torch.float32, device=self.device)
            xs_dev = torch.tensor(np.asarray(xs, dtype=np.float32), dtype=torch.float32, device=self.device)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_vals = [float(x) for x in rho]
            out = self._fragment_logprob_and_emissions(obs_frag, obs_site_local, obs_allele, xr_dev, read_err, errors)
            emissions = out[-1]
            gamma_all = self._smooth_fragment_states(emissions, rho_vals, unif, prior_dev)

            l_all = self._site_likelihoods_dev(
                np.asarray(alt_t)[:, None], np.asarray(depth_t)[:, None], seq_err,
                None if likelihoods is None else np.asarray(likelihoods)[:, :, None],
            )[:, :, 0]  # [S, P+1]

            sc = len(xs_dev)
            post_dev = torch.empty((sc, self.ploidy + 1), dtype=torch.float32, device=self.device)
            site_blk = 512
            for s0 in range(0, sc, site_blk):
                s1 = min(sc, s0 + site_blk)
                pd = _dosage_given_state_block(torch, xs_dev[s0:s1], self.c_dev)
                cond = pd * l_all[s0:s1, None, :]
                cond = cond / cond.sum(dim=2, keepdim=True).clamp_min_(1e-30)
                pdist = torch.bmm(gamma_all[s0:s1, None, :], cond)[:, 0, :]
                post_dev[s0:s1] = pdist / pdist.sum(dim=1, keepdim=True).clamp_min_(1e-30)

            post_np = post_dev.detach().cpu().numpy()
            if anchor_sites is None:
                return post_np
            anchors = tuple(int(s) for s in anchor_sites)
            smoothed_np = gamma_all[list(anchors)].detach().cpu().numpy() if anchors else np.empty((0, self.num_states), dtype=np.float32)
            return post_np, smoothed_np

    def em_reads(
        self,
        obs_frag: np.ndarray,
        obs_site_local: np.ndarray,
        obs_allele: np.ndarray,
        q: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        unif: float = DEFAULT_UNIF,
        qual: np.ndarray | None = None,
        alpha_ibd: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        obs = prepare_observations(obs_frag, obs_site_local, obs_allele, len(q), qual=qual)
        obs_frag, obs_site_local, obs_allele = obs[:3]
        errors = phred_to_error(obs[3]).astype(np.float32) if qual is not None else None
        if len(obs_frag) == 0:
            z = np.zeros(q.shape, dtype=np.float64)
            return z, z.copy()

        with torch.inference_mode():
            q_dev = torch.tensor(np.asarray(q, dtype=np.float32), dtype=torch.float32, device=self.device)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_vals = [float(x) for x in rho]
            _, _, anchors_dev, frag_idx_dev, site_dev, allele_dev, log_prob, emissions = (
                self._fragment_logprob_and_emissions(obs_frag, obs_site_local, obs_allele, q_dev, read_err, errors)
            )
            gamma_all = self._smooth_fragment_states(emissions, rho_vals, unif, prior_dev)

            n_frags = len(log_prob)
            relative = torch.exp(log_prob - log_prob.amax(dim=1, keepdim=True))
            resp_all = torch.zeros((n_frags, self.num_haps), dtype=torch.float64, device=self.device)
            block = max(256, min(4096, int(1.5e7 // max(1, self.num_states * self.ploidy))))
            for f0 in range(0, n_frags, block):
                f1 = min(n_frags, f0 + block)
                prob = relative[f0:f1].to(torch.float64)
                copies = prob[:, self.c_dev]  # [fb, Kst, P]
                mass = copies.sum(dim=2)
                g_f = gamma_all[anchors_dev[f0:f1]].to(torch.float64)  # [fb, Kst]
                w = torch.where(mass > 0.0, g_f / mass.clamp_min(1e-30), torch.zeros_like(mass))
                contrib = (w[:, :, None] * copies).reshape(f1 - f0, -1)
                idx = self.c_dev.reshape(1, -1).expand(f1 - f0, -1)
                resp_all[f0:f1].scatter_add_(1, idx, contrib)

            q64 = q_dev[site_dev].to(torch.float64)
            if errors is None:
                err_obs = torch.full((len(site_dev), 1), float(read_err), dtype=torch.float64, device=self.device)
            else:
                err_obs = torch.tensor(errors.astype(np.float64), dtype=torch.float64, device=self.device)[:, None]
            a_is_1 = allele_dev == 1.0
            p_alt_err = torch.where(a_is_1, 1.0 - err_obs, err_obs)
            p_ref_err = torch.where(a_is_1, err_obs, 1.0 - err_obs)
            alt_given = q64 * p_alt_err
            ref_given = (1.0 - q64) * p_ref_err
            scale = alt_given + ref_given
            frac = torch.where(scale > 0.0, alt_given / scale.clamp_min(1e-30), q64)
            obs_resp = resp_all[frag_idx_dev]  # [M, H]

            num_acc = torch.zeros((len(q), self.num_haps), dtype=torch.float64, device=self.device)
            den_acc = torch.zeros_like(num_acc)
            num_acc.index_add_(0, site_dev, obs_resp * frac)
            den_acc.index_add_(0, site_dev, obs_resp)
            return num_acc.detach().cpu().numpy(), den_acc.detach().cpu().numpy()
