"""Optional PyTorch CUDA + Triton backend for the polyploid Li-Stephens HMM."""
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
    _fragment_site_scale,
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


def _triton_available(device) -> bool:
    if os.environ.get("POLYDOSE_GPU_NO_TRITON") == "1":
        return False
    if device.type != "cuda":
        return False
    try:
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401
    except Exception:
        return False
    return True


@functools.lru_cache(maxsize=1)
def _get_triton_kernels():
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_fwd_chunk_kernel(
        e_ptr,
        rho_ptr,
        nbr_ptr,
        deg_ptr,
        inv_deg_ptr,
        prior_ptr,
        prev_ptr,
        prev_s_ptr,
        next_ptr,
        pred_ptr,
        alpha_ptr,
        stride_eb,
        stride_et,
        stride_ab,
        stride_at,
        stride_buf,
        T,
        unif,
        KST: tl.constexpr,
        MAX_DEG: tl.constexpr,
        BLOCK_S: tl.constexpr,
        IS_FIRST_CHUNK: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        FRAG_FALLBACK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        s_eb = tl.zeros((), dtype=tl.int64) + stride_eb
        s_et = tl.zeros((), dtype=tl.int64) + stride_et
        s_ab = tl.zeros((), dtype=tl.int64) + stride_ab
        s_at = tl.zeros((), dtype=tl.int64) + stride_at
        s_buf = tl.zeros((), dtype=tl.int64) + stride_buf
        row_off = pid * s_buf
        e_base = pid * s_eb
        a_base = pid * s_ab
        offs_0 = tl.arange(0, BLOCK_S)
        unif_val = tl.full((BLOCK_S,), 1.0 / KST, dtype=tl.float32)
        ones_val = tl.full((BLOCK_S,), 1.0, dtype=tl.float32)

        for t in range(T):
            t64 = tl.zeros((), dtype=tl.int64) + t
            r_t = tl.load(rho_ptr + t64)
            use_init = (t == 0) if IS_FIRST_CHUNK else False
            total = tl.full((), 0.0, dtype=tl.float32)
            for s0 in range(0, KST, BLOCK_S):
                s = s0 + offs_0
                s64 = s.to(tl.int64)
                m = s < KST
                if use_init:
                    if HAS_PRIOR:
                        pred = tl.load(prior_ptr + s, mask=m, other=0.0)
                    else:
                        pred = tl.where(m, unif_val, 0.0)
                elif r_t == 0.0:
                    pred = tl.load(prev_ptr + row_off + s64, mask=m, other=0.0)
                else:
                    deg = tl.load(deg_ptr + s, mask=m, other=0)
                    spmm = tl.zeros((BLOCK_S,), dtype=tl.float32)
                    for k in range(MAX_DEG):
                        nb_mask = m & (k < deg)
                        nb_idx = tl.load(nbr_ptr + k * KST + s, mask=nb_mask, other=0).to(tl.int64)
                        spmm += tl.load(prev_s_ptr + row_off + nb_idx, mask=nb_mask, other=0.0)
                    prev_v = tl.load(prev_ptr + row_off + s64, mask=m, other=0.0)
                    if HAS_PRIOR:
                        pr = tl.load(prior_ptr + s, mask=m, other=0.0)
                        jmp = unif * pr
                    else:
                        jmp = unif / KST
                    pred = (1.0 - r_t) * prev_v + r_t * ((1.0 - unif) * spmm + jmp)
                ev = tl.load(e_ptr + e_base + t64 * s_et + s64, mask=m, other=0.0)
                x = ev * pred
                if FRAG_FALLBACK:
                    tl.store(pred_ptr + row_off + s64, pred, mask=m)
                tl.store(next_ptr + row_off + s64, x, mask=m)
                total += tl.sum(x, axis=0)

            if FRAG_FALLBACK:
                if total <= 0.0:
                    total_p = tl.full((), 0.0, dtype=tl.float32)
                    for s0 in range(0, KST, BLOCK_S):
                        s = s0 + offs_0
                        s64 = s.to(tl.int64)
                        m = s < KST
                        pred_saved = tl.load(pred_ptr + row_off + s64, mask=m, other=0.0)
                        tl.store(e_ptr + e_base + t64 * s_et + s64, ones_val, mask=m)
                        tl.store(next_ptr + row_off + s64, pred_saved, mask=m)
                        total_p += tl.sum(pred_saved, axis=0)
                    total = total_p

            tl.debug_barrier()
            inv_tot = 1.0 / tl.maximum(total, 1e-30)
            for s0 in range(0, KST, BLOCK_S):
                s = s0 + offs_0
                s64 = s.to(tl.int64)
                m = s < KST
                xn = tl.load(next_ptr + row_off + s64, mask=m, other=0.0) * inv_tot
                inv_d = tl.load(inv_deg_ptr + s, mask=m, other=0.0)
                tl.store(alpha_ptr + a_base + t64 * s_at + s64, xn, mask=m)
                tl.store(prev_ptr + row_off + s64, xn, mask=m)
                tl.store(prev_s_ptr + row_off + s64, xn * inv_d, mask=m)
            tl.debug_barrier()

    @triton.jit
    def _triton_bwd_chunk_kernel(
        alpha_ptr,
        e_ptr,
        rho_ptr,
        nbr_ptr,
        deg_ptr,
        inv_deg_ptr,
        prior_ptr,
        beta_ptr,
        y_ptr,
        tmp_ptr,
        g_ptr,
        stride_ab,
        stride_at,
        stride_eb,
        stride_et,
        stride_gb,
        stride_gt,
        stride_buf,
        T,
        unif,
        KST: tl.constexpr,
        MAX_DEG: tl.constexpr,
        BLOCK_S: tl.constexpr,
        IS_FIRST_CHUNK: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        FRAG_FALLBACK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        s_ab = tl.zeros((), dtype=tl.int64) + stride_ab
        s_at = tl.zeros((), dtype=tl.int64) + stride_at
        s_eb = tl.zeros((), dtype=tl.int64) + stride_eb
        s_et = tl.zeros((), dtype=tl.int64) + stride_et
        s_gb = tl.zeros((), dtype=tl.int64) + stride_gb
        s_gt = tl.zeros((), dtype=tl.int64) + stride_gt
        s_buf = tl.zeros((), dtype=tl.int64) + stride_buf
        row_off = pid * s_buf
        a_base = pid * s_ab
        e_base = pid * s_eb
        g_base = pid * s_gb
        offs_0 = tl.arange(0, BLOCK_S)
        unif_val = tl.full((BLOCK_S,), 1.0 / KST, dtype=tl.float32)

        for step in range(T):
            t = T - 1 - step
            t64 = tl.zeros((), dtype=tl.int64) + t
            g_sum = tl.full((), 0.0, dtype=tl.float32)
            g_max = tl.full((), 0.0, dtype=tl.float32)
            a_sum = tl.full((), 0.0, dtype=tl.float32)
            y_sum = tl.full((), 0.0, dtype=tl.float32)
            for s0 in range(0, KST, BLOCK_S):
                s = s0 + offs_0
                s64 = s.to(tl.int64)
                m = s < KST
                av = tl.load(alpha_ptr + a_base + t64 * s_at + s64, mask=m, other=0.0)
                bv = tl.load(beta_ptr + row_off + s64, mask=m, other=0.0)
                ev = tl.load(e_ptr + e_base + t64 * s_et + s64, mask=m, other=0.0)
                g = av * bv
                y = ev * bv
                tl.store(tmp_ptr + row_off + s64, g, mask=m)
                tl.store(y_ptr + row_off + s64, y, mask=m)
                g_sum += tl.sum(g, axis=0)
                if FRAG_FALLBACK:
                    g_max = tl.maximum(g_max, tl.max(g, axis=0))
                    a_sum += tl.sum(av, axis=0)
                if HAS_PRIOR:
                    pr = tl.load(prior_ptr + s, mask=m, other=0.0)
                    y_sum += tl.sum(y * pr, axis=0)
                else:
                    y_sum += tl.sum(y, axis=0)

            tl.debug_barrier()
            if FRAG_FALLBACK:
                use_a_fallback = g_max <= 0.0
                denom_g = tl.where(use_a_fallback, a_sum, g_sum)
            else:
                use_a_fallback = False
                denom_g = g_sum
            inv_g = 1.0 / tl.maximum(denom_g, 1e-30)
            do_step = (t > 0) if IS_FIRST_CHUNK else True
            r_t = tl.load(rho_ptr + t64)
            jmp = (unif * y_sum) if HAS_PRIOR else ((unif / KST) * y_sum)
            b_sum = tl.full((), 0.0, dtype=tl.float32)
            for s0 in range(0, KST, BLOCK_S):
                s = s0 + offs_0
                s64 = s.to(tl.int64)
                m = s < KST
                if use_a_fallback:
                    gv = tl.load(alpha_ptr + a_base + t64 * s_at + s64, mask=m, other=0.0)
                else:
                    gv = tl.load(tmp_ptr + row_off + s64, mask=m, other=0.0)
                tl.store(g_ptr + g_base + t64 * s_gt + s64, gv * inv_g, mask=m)

                if do_step:
                    yv = tl.load(y_ptr + row_off + s64, mask=m, other=0.0)
                    if r_t == 0.0:
                        bn = yv
                    else:
                        deg = tl.load(deg_ptr + s, mask=m, other=0)
                        inv_d = tl.load(inv_deg_ptr + s, mask=m, other=0.0)
                        spmm = tl.zeros((BLOCK_S,), dtype=tl.float32)
                        for k in range(MAX_DEG):
                            nb_mask = m & (k < deg)
                            nb_idx = tl.load(nbr_ptr + k * KST + s, mask=nb_mask, other=0).to(tl.int64)
                            spmm += tl.load(y_ptr + row_off + nb_idx, mask=nb_mask, other=0.0)
                        bn = (1.0 - r_t) * yv + r_t * ((1.0 - unif) * (inv_d * spmm) + jmp)
                    tl.store(tmp_ptr + row_off + s64, bn, mask=m)
                    b_sum += tl.sum(bn, axis=0)

            tl.debug_barrier()
            if do_step:
                if FRAG_FALLBACK:
                    b_bad = b_sum <= 0.0
                else:
                    b_bad = False
                inv_b = 1.0 / tl.maximum(b_sum, 1e-30)
                for s0 in range(0, KST, BLOCK_S):
                    s = s0 + offs_0
                    s64 = s.to(tl.int64)
                    m = s < KST
                    if b_bad:
                        bn_norm = tl.where(m, unif_val, 0.0)
                    else:
                        bn_norm = tl.load(tmp_ptr + row_off + s64, mask=m, other=0.0) * inv_b
                    tl.store(beta_ptr + row_off + s64, bn_norm, mask=m)
                tl.debug_barrier()

    return _triton_fwd_chunk_kernel, _triton_bwd_chunk_kernel


@functools.lru_cache(maxsize=4)
def _sparse_transition_support(num_haps: int, ploidy: int):
    c, nt = build_states(num_haps, ploidy)
    n = nt.T.tocsr()
    m = build_hap_membership(c, num_haps, ploidy)
    nt_csr = nt.tocsr()
    if not (
        np.array_equal(n.indptr, nt_csr.indptr)
        and np.array_equal(n.indices, nt_csr.indices)
    ):
        raise AssertionError("Expected symmetric neighbor graph between N and N^T")
    kst = len(c)
    deg_np = np.diff(n.indptr).astype(np.int32)
    max_deg = int(deg_np.max()) if len(deg_np) else 0
    inv_deg_np = np.where(deg_np > 0, 1.0 / np.maximum(deg_np, 1), 0.0).astype(np.float32)
    nbr_np = np.zeros((max_deg, kst), dtype=np.int32)
    for s in range(kst):
        lo, hi = int(n.indptr[s]), int(n.indptr[s + 1])
        if hi > lo:
            nbr_np[: hi - lo, s] = n.indices[lo:hi]
    return c, nt.tocoo(), n.tocoo(), m, deg_np, inv_deg_np, nbr_np, max_deg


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
    """Exact Li-Stephens polyploid HMM executed on PyTorch CUDA + Triton (or CPU/PyTorch)."""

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

        c_np, nt_coo, n_coo, m_np, deg_np, inv_deg_np, nbr_np, max_deg = _sparse_transition_support(
            self.num_haps, self.ploidy
        )
        self.states = c_np
        self.num_states = len(c_np)
        self.max_deg = max_deg
        self.c_dev = torch.tensor(c_np, dtype=torch.int64, device=self.device)
        self.nt_dev = _to_torch_sparse(torch, nt_coo, self.device)
        self.n_dev = _to_torch_sparse(torch, n_coo, self.device)
        self.m_dev = torch.tensor(m_np, dtype=torch.float32, device=self.device)
        self.mt_dev = self.m_dev.T.contiguous()

        self.deg_dev = torch.tensor(deg_np, dtype=torch.int32, device=self.device)
        self.inv_deg_dev = torch.tensor(inv_deg_np, dtype=torch.float32, device=self.device)
        self.nbr_dev = torch.tensor(nbr_np, dtype=torch.int32, device=self.device)
        self._dummy_f32 = torch.empty(1, dtype=torch.float32, device=self.device)

    @property
    def _use_triton(self) -> bool:
        return self.num_states > 1 and self.max_deg > 0 and _triton_available(self.device)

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
                budget = int(free_b * 0.65)
            except Exception:
                budget = 8 * (1024 ** 3)
        else:
            budget = 2 * (1024 ** 3)
        # Keep reserve for emission/posterior chunk buffers (~1 GiB).
        budget = max(bytes_per_sample, budget - 1024 * (1024 ** 2))
        return max(1, min(b, int(budget // bytes_per_sample)))

    def _block_s(self) -> int:
        return 512 if self.num_states >= 512 else 256

    def _forward_scan_triton(
        self, q_dev, l_tile, rho_dev, unif: float, prior_dev, site_blk: int = 512
    ):
        torch = self.torch
        fwd_kernel, _ = _get_triton_kernels()
        sc = q_dev.shape[0]
        kst = self.num_states
        b_tile = l_tile.shape[2]
        alpha = torch.empty((b_tile, sc, kst), dtype=torch.float32, device=self.device)
        prev_buf = torch.empty((b_tile, kst), dtype=torch.float32, device=self.device)
        prev_s_buf = torch.empty((b_tile, kst), dtype=torch.float32, device=self.device)
        next_buf = torch.empty((b_tile, kst), dtype=torch.float32, device=self.device)
        has_prior = prior_dev is not None
        prior_arg = prior_dev if has_prior else self._dummy_f32
        block_s = self._block_s()

        for s0 in range(0, sc, site_blk):
            s1 = min(sc, s0 + site_blk)
            t_len = s1 - s0
            d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
            e_blk = torch.bmm(d_blk, l_tile[s0:s1]).permute(2, 0, 1).contiguous()  # [B_tile, T, Kst]
            fwd_kernel[(b_tile,)](
                e_blk, rho_dev[s0:s1], self.nbr_dev, self.deg_dev, self.inv_deg_dev, prior_arg,
                prev_buf, prev_s_buf, next_buf, self._dummy_f32, alpha[:, s0:s1, :],
                e_blk.stride(0), e_blk.stride(1), alpha.stride(0), alpha.stride(1), prev_buf.stride(0),
                t_len, float(unif),
                KST=kst, MAX_DEG=self.max_deg, BLOCK_S=block_s,
                IS_FIRST_CHUNK=(s0 == 0), HAS_PRIOR=has_prior, FRAG_FALLBACK=False,
                num_warps=8,
            )
        return alpha

    def _forward_scan_torch(self, q_dev, l_tile, rho_vals: list[float], unif: float, prior_dev, site_blk: int = 512):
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
        frag_rho: float = 0.0,
    ):
        torch = self.torch
        alt_np = np.asarray(alt)
        depth_np = np.asarray(depth)
        sc, b = alt_np.shape
        anchors = () if anchor_sites is None else tuple(int(s) for s in anchor_sites)
        anchor_map = {site: idx for idx, site in enumerate(anchors)}
        use_triton = self._use_triton

        with torch.inference_mode():
            q_dev = torch.tensor(np.asarray(q, dtype=np.float32), dtype=torch.float32, device=self.device)
            l_all = self._site_likelihoods_dev(alt_np, depth_np, seq_err, likelihoods)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_np = np.asarray(rho, dtype=np.float32)
            rho_dev = torch.tensor(rho_np, dtype=torch.float32, device=self.device) if use_triton else None
            rho_vals = None if use_triton else [float(x) for x in rho_np]
            post_np = np.empty((sc, self.ploidy + 1, b), dtype=np.float32)
            smoothed_np = (
                np.empty((b, len(anchors), self.num_states), dtype=np.float32) if anchors else None
            )

            tile = self._sample_tile_size(sc, b)
            site_blk = 512
            if use_triton:
                _, bwd_kernel = _get_triton_kernels()
                has_prior = prior_dev is not None
                prior_arg = prior_dev if has_prior else self._dummy_f32
                block_s = self._block_s()

            for b0 in range(0, b, tile):
                b1 = min(b, b0 + tile)
                b_cur = b1 - b0
                l_tile = l_all[:, :, b0:b1]
                post_tile = torch.empty((sc, self.ploidy + 1, b_cur), dtype=torch.float32, device=self.device)

                if use_triton:
                    alpha = self._forward_scan_triton(q_dev, l_tile, rho_dev, unif, prior_dev, site_blk=site_blk)
                    beta_buf = torch.full((b_cur, self.num_states), 1.0 / self.num_states, dtype=torch.float32, device=self.device)
                    y_buf = torch.empty_like(beta_buf)
                    tmp_buf = torch.empty_like(beta_buf)
                    for s1 in range(sc, 0, -site_blk):
                        s0 = max(0, s1 - site_blk)
                        blk = s1 - s0
                        d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
                        e_blk_s = torch.bmm(d_blk, l_tile[s0:s1])  # [blk, Kst, B_cur]
                        e_blk = e_blk_s.permute(2, 0, 1).contiguous()
                        g_blk = torch.empty((b_cur, blk, self.num_states), dtype=torch.float32, device=self.device)
                        alpha_blk = alpha[:, s0:s1, :]
                        bwd_kernel[(b_cur,)](
                            alpha_blk, e_blk, rho_dev[s0:s1], self.nbr_dev, self.deg_dev, self.inv_deg_dev, prior_arg,
                            beta_buf, y_buf, tmp_buf, g_blk,
                            alpha.stride(0), alpha.stride(1), e_blk.stride(0), e_blk.stride(1), g_blk.stride(0), g_blk.stride(1),
                            beta_buf.stride(0), blk, float(unif),
                            KST=self.num_states, MAX_DEG=self.max_deg, BLOCK_S=block_s,
                            IS_FIRST_CHUNK=(s0 == 0), HAS_PRIOR=has_prior, FRAG_FALLBACK=False,
                            num_warps=8,
                        )
                        if smoothed_np is not None:
                            for t in range(s0, s1):
                                if t in anchor_map:
                                    smoothed_np[b0:b1, anchor_map[t], :] = g_blk[:, t - s0, :].detach().cpu().numpy()
                        g_blk_s = g_blk.permute(1, 2, 0)  # [blk, Kst, B_cur]
                        ratio = g_blk_s / e_blk_s.clamp_min_(1e-30)
                        p = torch.bmm(d_blk.transpose(1, 2), ratio) * l_tile[s0:s1]
                        post_tile[s0:s1] = p / p.sum(dim=1, keepdim=True).clamp_min_(1e-30)
                    del alpha, beta_buf, y_buf, tmp_buf
                else:
                    assert rho_vals is not None
                    alpha = self._forward_scan_torch(q_dev, l_tile, rho_vals, unif, prior_dev, site_blk=site_blk)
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
                    del alpha, beta

                post_np[:, :, b0:b1] = post_tile.detach().cpu().numpy()
                del post_tile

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
        use_triton = self._use_triton

        with torch.inference_mode():
            q_dev = torch.tensor(np.asarray(q, dtype=np.float32), dtype=torch.float32, device=self.device)
            l_all = self._site_likelihoods_dev(alt_np, depth_np, seq_err, likelihoods)
            alt_all = torch.tensor(alt_np, dtype=torch.float32, device=self.device)
            ref_all = (torch.tensor(depth_np, dtype=torch.float32, device=self.device) - alt_all).clamp_min_(0.0)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_np = np.asarray(rho, dtype=np.float32)
            rho_dev = torch.tensor(rho_np, dtype=torch.float32, device=self.device) if use_triton else None
            rho_vals = None if use_triton else [float(x) for x in rho_np]
            num_acc = torch.zeros((sc, self.num_haps), dtype=torch.float64, device=self.device)
            den_acc = torch.zeros((sc, self.num_haps), dtype=torch.float64, device=self.device)

            tile = self._sample_tile_size(sc, b)
            site_blk = 512
            if use_triton:
                _, bwd_kernel = _get_triton_kernels()
                has_prior = prior_dev is not None
                prior_arg = prior_dev if has_prior else self._dummy_f32
                block_s = self._block_s()

            for b0 in range(0, b, tile):
                b1 = min(b, b0 + tile)
                b_cur = b1 - b0
                l_tile = l_all[:, :, b0:b1]
                if use_triton:
                    alpha = self._forward_scan_triton(q_dev, l_tile, rho_dev, unif, prior_dev, site_blk=site_blk)
                    beta_buf = torch.full((b_cur, self.num_states), 1.0 / self.num_states, dtype=torch.float32, device=self.device)
                    y_buf = torch.empty_like(beta_buf)
                    tmp_buf = torch.empty_like(beta_buf)
                    for s1 in range(sc, 0, -site_blk):
                        s0 = max(0, s1 - site_blk)
                        blk = s1 - s0
                        d_blk = _dosage_given_state_block(torch, q_dev[s0:s1], self.c_dev)
                        e_blk = torch.bmm(d_blk, l_tile[s0:s1]).permute(2, 0, 1).contiguous()
                        g_blk = torch.empty((b_cur, blk, self.num_states), dtype=torch.float32, device=self.device)
                        alpha_blk = alpha[:, s0:s1, :]
                        bwd_kernel[(b_cur,)](
                            alpha_blk, e_blk, rho_dev[s0:s1], self.nbr_dev, self.deg_dev, self.inv_deg_dev, prior_arg,
                            beta_buf, y_buf, tmp_buf, g_blk,
                            alpha.stride(0), alpha.stride(1), e_blk.stride(0), e_blk.stride(1), g_blk.stride(0), g_blk.stride(1),
                            beta_buf.stride(0), blk, float(unif),
                            KST=self.num_states, MAX_DEG=self.max_deg, BLOCK_S=block_s,
                            IS_FIRST_CHUNK=(s0 == 0), HAS_PRIOR=has_prior, FRAG_FALLBACK=False,
                            num_warps=8,
                        )
                        w_blk = torch.matmul(
                            self.mt_dev, g_blk.reshape(b_cur * blk, self.num_states).T
                        ).reshape(self.num_haps, b_cur, blk).permute(2, 0, 1)  # [blk, H, b_cur]
                        q_s = q_dev[s0:s1, :, None]
                        wa = w_blk * q_s
                        wr = w_blk * (1.0 - q_s)
                        ra = alt_all[s0:s1, None, b0:b1] * wa / wa.sum(dim=1, keepdim=True).clamp_min_(1e-30)
                        rr = ref_all[s0:s1, None, b0:b1] * wr / wr.sum(dim=1, keepdim=True).clamp_min_(1e-30)
                        num_acc[s0:s1] += ra.sum(dim=2).to(torch.float64)
                        den_acc[s0:s1] += (ra + rr).sum(dim=2).to(torch.float64)
                    del alpha, beta_buf, y_buf, tmp_buf
                else:
                    assert rho_vals is not None
                    alpha = self._forward_scan_torch(q_dev, l_tile, rho_vals, unif, prior_dev, site_blk=site_blk)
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

    def _fragment_logprob_and_emissions(
        self, obs_frag, obs_site, obs_allele, q_dev, read_err: float, errors, *, site_scale_dev=None,
    ):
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
        if site_scale_dev is not None:
            log_e *= site_scale_dev[:, None]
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

    def _smooth_fragment_states_batch_triton(self, emissions_b, rho_dev, unif: float, prior_dev):
        """Zero-sync fused Triton smoothing for [B, S, Kst] emissions."""
        torch = self.torch
        fwd_kernel, bwd_kernel = _get_triton_kernels()
        b, sc, kst = emissions_b.shape
        emissions_b = emissions_b.contiguous()
        alpha = torch.empty_like(emissions_b)
        gamma_all = torch.empty_like(emissions_b)
        prev_buf = torch.empty((b, kst), dtype=torch.float32, device=self.device)
        prev_s_buf = torch.empty((b, kst), dtype=torch.float32, device=self.device)
        next_buf = torch.empty((b, kst), dtype=torch.float32, device=self.device)
        pred_buf = torch.empty((b, kst), dtype=torch.float32, device=self.device)
        has_prior = prior_dev is not None
        prior_arg = prior_dev if has_prior else self._dummy_f32
        block_s = self._block_s()
        site_blk = 512

        for s0 in range(0, sc, site_blk):
            s1 = min(sc, s0 + site_blk)
            e_blk = emissions_b[:, s0:s1, :]
            a_blk = alpha[:, s0:s1, :]
            fwd_kernel[(b,)](
                e_blk, rho_dev[s0:s1], self.nbr_dev, self.deg_dev, self.inv_deg_dev, prior_arg,
                prev_buf, prev_s_buf, next_buf, pred_buf, a_blk,
                emissions_b.stride(0), emissions_b.stride(1),
                alpha.stride(0), alpha.stride(1),
                prev_buf.stride(0),
                s1 - s0, float(unif),
                KST=kst, MAX_DEG=self.max_deg, BLOCK_S=block_s,
                IS_FIRST_CHUNK=(s0 == 0), HAS_PRIOR=has_prior, FRAG_FALLBACK=True,
                num_warps=8,
            )

        beta_buf = torch.full((b, kst), 1.0 / kst, dtype=torch.float32, device=self.device)
        y_buf = next_buf
        tmp_buf = prev_buf
        for s1 in range(sc, 0, -site_blk):
            s0 = max(0, s1 - site_blk)
            e_blk = emissions_b[:, s0:s1, :]
            a_blk = alpha[:, s0:s1, :]
            g_blk = gamma_all[:, s0:s1, :]
            bwd_kernel[(b,)](
                a_blk, e_blk, rho_dev[s0:s1], self.nbr_dev, self.deg_dev, self.inv_deg_dev, prior_arg,
                beta_buf, y_buf, tmp_buf, g_blk,
                alpha.stride(0), alpha.stride(1),
                emissions_b.stride(0), emissions_b.stride(1),
                gamma_all.stride(0), gamma_all.stride(1),
                beta_buf.stride(0),
                s1 - s0, float(unif),
                KST=kst, MAX_DEG=self.max_deg, BLOCK_S=block_s,
                IS_FIRST_CHUNK=(s0 == 0), HAS_PRIOR=has_prior, FRAG_FALLBACK=True,
                num_warps=8,
            )
        return gamma_all

    def _smooth_fragment_states_batch_torch(self, emissions_b, rho_vals: list[float], unif: float, prior_dev):
        """Branchless zero-sync PyTorch fragment smoother for [B, S, Kst] emissions."""
        torch = self.torch
        b, sc, kst = emissions_b.shape
        alpha = torch.empty_like(emissions_b)
        prev = (
            torch.full((kst, b), 1.0 / kst, dtype=torch.float32, device=self.device)
            if prior_dev is None
            else prior_dev[:, None].expand(kst, b).clone()
        )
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
            em_t = emissions_b[:, t, :].T  # [Kst, B]
            x = em_t * pred
            tot = x.sum(dim=0, keepdim=True)
            bad = tot <= 0.0
            emissions_b[:, t, :] = torch.where(bad, 1.0, em_t).T
            x = torch.where(bad, pred, x)
            tot = torch.where(bad, pred.sum(dim=0, keepdim=True), tot).clamp_min_(1e-30)
            xn = x / tot
            alpha[:, t, :] = xn.T
            prev = xn

        gamma_all = torch.empty_like(alpha)
        beta = torch.full((kst, b), 1.0 / kst, dtype=torch.float32, device=self.device)
        for t in range(sc - 1, -1, -1):
            a_t = alpha[:, t, :].T
            g = a_t * beta
            g_bad = g.amax(dim=0, keepdim=True) <= 0.0
            g = torch.where(g_bad, a_t, g)
            g = g / g.sum(dim=0, keepdim=True).clamp_min_(1e-30)
            gamma_all[:, t, :] = g.T
            if t > 0:
                y = emissions_b[:, t, :].T * beta
                r_ = rho_vals[t]
                if r_ == 0.0:
                    beta = y
                else:
                    if prior_dev is None:
                        jmp = (unif / kst) * y.sum(dim=0, keepdim=True)
                    else:
                        jmp = unif * torch.matmul(prior_dev[None, :], y)
                    beta = (1.0 - r_) * y + r_ * ((1.0 - unif) * torch.sparse.mm(self.n_dev, y) + jmp)
                btot = beta.sum(dim=0, keepdim=True)
                beta = torch.where(btot > 0.0, beta / btot.clamp_min(1e-30), 1.0 / kst)
        return gamma_all

    def _smooth_fragment_states_batch(self, emissions_b, rho_np: np.ndarray, unif: float, prior_dev):
        if self._use_triton:
            rho_dev = self.torch.tensor(rho_np, dtype=self.torch.float32, device=self.device)
            return self._smooth_fragment_states_batch_triton(emissions_b, rho_dev, unif, prior_dev)
        return self._smooth_fragment_states_batch_torch(emissions_b, [float(x) for x in rho_np], unif, prior_dev)

    def _smooth_fragment_states(self, emissions, rho_vals, unif: float, prior_dev):
        rho_np = np.asarray(rho_vals, dtype=np.float32)
        return self._smooth_fragment_states_batch(emissions[None, :, :], rho_np, unif, prior_dev)[0]

    def _decode_reads_dosage(self, gamma_b, l_all_b, xs_dev):
        """Marginalize [B, S, Kst] smoothed state posteriors and [S, P+1, B] likelihoods to [S, P+1, B]."""
        torch = self.torch
        b, sc, _ = gamma_b.shape
        post_dev = torch.empty((sc, self.ploidy + 1, b), dtype=torch.float32, device=self.device)
        site_blk = 512
        for s0 in range(0, sc, site_blk):
            s1 = min(sc, s0 + site_blk)
            pd = _dosage_given_state_block(torch, xs_dev[s0:s1], self.c_dev)  # [blk, Kst, P+1]
            l_slice = l_all_b[s0:s1].permute(0, 2, 1)  # [blk, B, P+1]
            # cond[t, b, s, d] = pd[t, s, d] * l_slice[t, b, d], normalized across d then contracted over s.
            cond = pd[:, None, :, :] * l_slice[:, :, None, :]  # [blk, B, Kst, P+1]
            cond = cond / cond.sum(dim=3, keepdim=True).clamp_min_(1e-30)
            g_slice = gamma_b[:, s0:s1, :].permute(1, 0, 2)  # [blk, B, Kst]
            pdist = torch.einsum("tbs,tbsd->tbd", g_slice, cond)  # [blk, B, P+1]
            pdist = pdist / pdist.sum(dim=2, keepdim=True).clamp_min_(1e-30)
            post_dev[s0:s1] = pdist.permute(0, 2, 1)
        return post_dev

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
        frag_rho: float = 0.0,
    ):
        post_b = self.call_reads_batch(
            [(obs_frag, obs_site_local, obs_allele, qual)],
            np.asarray(alt_t)[:, None],
            np.asarray(depth_t)[:, None],
            xr,
            xs,
            rho,
            read_err=read_err,
            seq_err=seq_err,
            unif=unif,
            likelihoods=None if likelihoods is None else np.asarray(likelihoods)[:, :, None],
            anchor_sites=anchor_sites,
            alpha_ibd=alpha_ibd,
            frag_rho=frag_rho,
        )
        if anchor_sites is None:
            return post_b[:, :, 0]
        post, smoothed = post_b
        return post[:, :, 0], smoothed[0]

    def call_reads_batch(
        self,
        obs_list: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
        alt: np.ndarray,
        depth: np.ndarray,
        xr: np.ndarray,
        xs: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        anchor_sites: Sequence[int] | None = None,
        alpha_ibd: float | None = None,
        frag_rho: float = 0.0,
    ):
        torch = self.torch
        alt_np = np.asarray(alt)
        depth_np = np.asarray(depth)
        sc, b = alt_np.shape
        if len(obs_list) != b:
            raise ValueError(f"Expected {b} observation tuples, got {len(obs_list)}")
        anchors = () if anchor_sites is None else tuple(int(s) for s in anchor_sites)

        prepared_obs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = []
        for item in obs_list:
            obs_f, obs_s, obs_a = item[0], item[1], item[2]
            qual = item[3] if len(item) > 3 else None
            if qual is not None:
                obs_f, obs_s, obs_a, qual_p = prepare_observations(obs_f, obs_s, obs_a, sc, qual=qual)
                errors = phred_to_error(qual_p).astype(np.float32)
            else:
                errors = None
            prepared_obs.append((obs_f, obs_s, obs_a, errors))

        with torch.inference_mode():
            xr_dev = torch.tensor(np.asarray(xr, dtype=np.float32), dtype=torch.float32, device=self.device)
            xs_dev = torch.tensor(np.asarray(xs, dtype=np.float32), dtype=torch.float32, device=self.device)
            prior_dev = self._prior_tensor(_validate_alpha(alpha_ibd))
            rho_np = np.asarray(rho, dtype=np.float32)
            l_all = self._site_likelihoods_dev(alt_np, depth_np, seq_err, likelihoods)

            post_np = np.empty((sc, self.ploidy + 1, b), dtype=np.float32)
            smoothed_np = (
                np.empty((b, len(anchors), self.num_states), dtype=np.float32) if anchors else None
            )

            tile = self._sample_tile_size(sc, b)
            for b0 in range(0, b, tile):
                b1 = min(b, b0 + tile)
                b_cur = b1 - b0
                emissions_b = torch.empty((b_cur, sc, self.num_states), dtype=torch.float32, device=self.device)
                for idx_local, (obs_f, obs_s, obs_a, errors) in enumerate(prepared_obs[b0:b1]):
                    scale_np = _fragment_site_scale(depth_np[:, b0 + idx_local], frag_rho)
                    scale_dev = (
                        None if scale_np is None
                        else torch.tensor(scale_np, dtype=torch.float32, device=self.device)
                    )
                    emissions_b[idx_local] = self._fragment_logprob_and_emissions(
                        obs_f, obs_s, obs_a, xr_dev, read_err, errors, site_scale_dev=scale_dev,
                    )[-1]
                gamma_b = self._smooth_fragment_states_batch(emissions_b, rho_np, unif, prior_dev)
                del emissions_b

                post_b = self._decode_reads_dosage(gamma_b, l_all[:, :, b0:b1], xs_dev)
                post_np[:, :, b0:b1] = post_b.detach().cpu().numpy()
                if smoothed_np is not None:
                    smoothed_np[b0:b1] = (
                        gamma_b[:, list(anchors), :].detach().cpu().numpy()
                        if anchors
                        else np.empty((b_cur, 0, self.num_states), dtype=np.float32)
                    )
                del gamma_b, post_b

            if self.device.type == "cuda":
                torch.cuda.empty_cache()

        if anchor_sites is None:
            return post_np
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
            rho_np = np.asarray(rho, dtype=np.float32)
            _, _, anchors_dev, frag_idx_dev, site_dev, allele_dev, log_prob, emissions = (
                self._fragment_logprob_and_emissions(obs_frag, obs_site_local, obs_allele, q_dev, read_err, errors)
            )
            gamma_all = self._smooth_fragment_states(emissions, rho_np, unif, prior_dev)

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
