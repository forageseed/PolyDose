"""Verify GPU HMM parity against reference NumPy implementation and CLI/cohort wiring."""
from __future__ import annotations

import numpy as np
import pytest

from polydose import _hmm_gpu, _inference, cli
from polydose._hmm_gpu import TorchHMM, gpu_available
from polydose._inference import InferenceOptions
from polydose.cohort import fit_cohort_panel, joint_call_cohort
from polydose.hmm import (
    build_hap_membership,
    build_states,
    call_chunk_reads,
    call_chunk_site,
    em_chunk_batch,
    em_chunk_reads,
)
from polydose.panel import load_sites

try:
    import torch  # noqa: F401

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_gpu_engine_validation_and_unavailable_error(monkeypatch):
    assert InferenceOptions(engine="gpu").engine == "cuda"
    assert InferenceOptions(engine="cuda").engine == "cuda"
    monkeypatch.setattr(_inference, "gpu_available", lambda: False)
    with pytest.raises(RuntimeError, match="GPU HMM is unavailable"):
        InferenceOptions(engine="gpu").backend(4, 4)

    parser = cli.build_parser()
    ns = parser.parse_args([
        "call", "--sites", "s.tsv", "--panel", "p.tsv", "--samplesheet", "sh.tsv",
        "--cache-dir", "c", "--out", "o.vcf", "--hmm-engine", "gpu",
    ])
    assert ns.hmm_engine == "gpu"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
@pytest.mark.parametrize("alpha_ibd", [None, 0.25])
def test_torch_hmm_matches_reference_exact_methods(alpha_ibd):
    device = "cuda:0" if gpu_available() else "cpu"
    rng = np.random.default_rng(12345)
    sc, h, ploidy, b = 18, 4, 4, 3
    q = np.clip(rng.uniform(0.05, 0.95, size=(sc, h)), 0.02, 0.98).astype(np.float32)
    xr = q.copy()
    xs = np.clip(q * 0.9 + 0.05, 0.02, 0.98).astype(np.float32)
    rho = np.r_[0.0, rng.uniform(0.01, 0.15, size=sc - 1)].astype(np.float32)
    depth = rng.integers(0, 12, size=(sc, b), dtype=np.int32)
    alt = rng.integers(0, np.maximum(depth, 1), size=(sc, b), dtype=np.int32)
    alt = np.minimum(alt, depth)
    custom_lik = rng.uniform(0.05, 1.0, size=(sc, ploidy + 1, b)).astype(np.float32)

    c, nt = build_states(h, ploidy)
    n = nt.T.tocsr()
    m = build_hap_membership(c, h, ploidy)
    gpu_hmm = TorchHMM(h, ploidy, device=device)

    # 1. call_site (multi-sample batch + custom likelihoods)
    ref_post = call_chunk_site(alt, depth, xs, rho, c, nt, n, ploidy, 0.01, 0.05, alpha_ibd=alpha_ibd)
    gpu_post = gpu_hmm.call_site(alt, depth, xs, rho, seq_err=0.01, unif=0.05, alpha_ibd=alpha_ibd)
    np.testing.assert_allclose(gpu_post, ref_post, atol=1e-4, rtol=1e-4)

    ref_post_l = call_chunk_site(
        alt, depth, xs, rho, c, nt, n, ploidy, 0.01, 0.05, likelihoods=custom_lik, alpha_ibd=alpha_ibd,
    )
    gpu_post_l = gpu_hmm.call_site(
        alt, depth, xs, rho, seq_err=0.01, unif=0.05, likelihoods=custom_lik, alpha_ibd=alpha_ibd,
    )
    np.testing.assert_allclose(gpu_post_l, ref_post_l, atol=1e-4, rtol=1e-4)

    # Single-sample anchor posteriors
    ref_anchors = {2: None, 10: None}
    ref_s1 = call_chunk_site(
        alt[:, :1], depth[:, :1], xs, rho, c, nt, n, ploidy, 0.01, 0.05,
        state_posteriors=ref_anchors, alpha_ibd=alpha_ibd,
    )
    gpu_s1, gpu_sm = gpu_hmm.call_site(
        alt[:, :1], depth[:, :1], xs, rho, seq_err=0.01, unif=0.05,
        anchor_sites=(2, 10), alpha_ibd=alpha_ibd,
    )
    np.testing.assert_allclose(gpu_s1, ref_s1, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_sm[0, 0], ref_anchors[2][1], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_sm[0, 1], ref_anchors[10][1], atol=1e-4, rtol=1e-4)

    # 2. em_batch
    ref_num, ref_den = em_chunk_batch(alt, depth, q, rho, c, nt, n, m, ploidy, 0.01, 0.05, alpha_ibd=alpha_ibd)
    gpu_num, gpu_den = gpu_hmm.em_batch(alt, depth, q, rho, seq_err=0.01, unif=0.05, alpha_ibd=alpha_ibd)
    np.testing.assert_allclose(gpu_num, ref_num, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_den, ref_den, atol=1e-4, rtol=1e-4)

    # 3. call_reads and em_reads (including Phred qualities)
    obs_frag = np.repeat(np.arange(8, dtype=np.uint64), 3)
    obs_site = np.array([0, 2, 5, 1, 4, 7, 3, 6, 9, 5, 8, 11, 7, 10, 13, 9, 12, 15, 11, 14, 17, 2, 9, 16], dtype=np.uint32)
    obs_allele = rng.integers(0, 2, size=len(obs_frag), dtype=np.uint8)
    qual = rng.integers(15, 38, size=len(obs_frag), dtype=np.uint8)

    r_anch = {4: None, 12: None}
    ref_reads_post = call_chunk_reads(
        obs_frag, obs_site, obs_allele, alt[:, 0], depth[:, 0], xr, xs, rho, c, nt, n, ploidy,
        read_err=0.06, seq_err=0.01, unif=0.05, state_posteriors=r_anch, qual=qual, alpha_ibd=alpha_ibd,
    )
    gpu_reads_post, gpu_reads_sm = gpu_hmm.call_reads(
        obs_frag, obs_site, obs_allele, alt[:, 0], depth[:, 0], xr, xs, rho,
        read_err=0.06, seq_err=0.01, unif=0.05, anchor_sites=(4, 12), qual=qual, alpha_ibd=alpha_ibd,
    )
    np.testing.assert_allclose(gpu_reads_post, ref_reads_post, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_reads_sm[0], r_anch[4][1], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_reads_sm[1], r_anch[12][1], atol=1e-4, rtol=1e-4)

    # Empty fragment edge case
    empty_u = np.empty(0, dtype=np.uint64)
    ref_empty = call_chunk_reads(
        empty_u, empty_u.astype(np.uint32), empty_u.astype(np.uint8),
        alt[:, 0], depth[:, 0], xr, xs, rho, c, nt, n, ploidy,
    )
    gpu_empty = gpu_hmm.call_reads(
        empty_u, empty_u.astype(np.uint32), empty_u.astype(np.uint8),
        alt[:, 0], depth[:, 0], xr, xs, rho,
    )
    np.testing.assert_allclose(gpu_empty, ref_empty, atol=1e-4, rtol=1e-4)

    ref_em_r = em_chunk_reads(
        obs_frag, obs_site, obs_allele, q, rho, c, nt, n, read_err=0.06, unif=0.05, qual=qual, alpha_ibd=alpha_ibd,
    )
    gpu_em_r = gpu_hmm.em_reads(
        obs_frag, obs_site, obs_allele, q, rho, read_err=0.06, unif=0.05, qual=qual, alpha_ibd=alpha_ibd,
    )
    np.testing.assert_allclose(gpu_em_r[0], ref_em_r[0], atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(gpu_em_r[1], ref_em_r[1], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_cohort_gpu_backend_inprocess_and_batch_expansion(tmp_path, monkeypatch):
    device = "cuda:0" if gpu_available() else "cpu"
    if not gpu_available():
        monkeypatch.setattr(_inference, "gpu_available", lambda: True)
        monkeypatch.setattr(_hmm_gpu, "gpu_available", lambda: True)
        monkeypatch.setattr(_inference, "TorchHMM", lambda h, p: TorchHMM(h, p, device=device))

    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text("chr1\t20\tA\tG\nchr1\t80\tC\tT\nchr1\t140\tG\tA\n", encoding="ascii")
    sites = load_sites(sites_tsv)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_map = {}
    for idx in range(6):
        name = f"s{idx + 1}"
        cpath = cache_dir / f"{name}.counts.npz"
        np.savez(cpath, ref=np.array([3, 1, 4], dtype=np.uint32), alt=np.array([1, 3, 0], dtype=np.uint32))
        cache_map[name] = (cpath, None)

    opts = InferenceOptions(engine="gpu")
    q_mat, _ = fit_cohort_panel(
        sites=sites, sample_names=list(cache_map), cache_map=cache_map,
        out_q_path=tmp_path / "gpu.q.tsv", mode="denovo", k_founders=2, iters=2,
        nproc=4, batch_size=2, inference_options=opts,
    )
    assert q_mat.shape == (3, 2)
    out_vcf = joint_call_cohort(
        sites=sites, sample_names=list(cache_map), cache_map=cache_map,
        out_vcf_path=tmp_path / "gpu.vcf", q_mat=q_mat, freeze_panel=False,
        nproc=4, batch_size=2, inference_options=opts,
    )
    assert out_vcf.is_file()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
@pytest.mark.parametrize("use_no_triton", [False, True])
def test_gpu_multi_chunk_and_batched_reads_parity(monkeypatch, use_no_triton):
    if use_no_triton:
        monkeypatch.setenv("POLYDOSE_GPU_NO_TRITON", "1")
    device = "cuda:0" if gpu_available() else "cpu"
    rng = np.random.default_rng(202612)
    sc, h, ploidy, b = 600, 4, 4, 3  # sc > 512 exercises multi-chunk Triton boundary handoff
    q = np.clip(rng.uniform(0.05, 0.95, size=(sc, h)), 0.02, 0.98).astype(np.float32)
    xr = q.copy()
    xs = np.clip(q * 0.9 + 0.05, 0.02, 0.98).astype(np.float32)
    rho = np.r_[0.0, rng.uniform(0.01, 0.12, size=sc - 1)].astype(np.float32)
    # Include an intentional rho=0.0 site inside chunk 2 to exercise r_t == 0.0 branch.
    rho[520] = 0.0
    depth = rng.integers(0, 10, size=(sc, b), dtype=np.int32)
    alt = np.minimum(rng.integers(0, np.maximum(depth, 1), size=(sc, b), dtype=np.int32), depth)

    c, nt = build_states(h, ploidy)
    n = nt.T.tocsr()
    m = build_hap_membership(c, h, ploidy)
    gpu_hmm = TorchHMM(h, ploidy, device=device)

    for alpha_ibd in (None, 0.2):
        ref_post = call_chunk_site(alt, depth, xs, rho, c, nt, n, ploidy, 0.01, 0.05, alpha_ibd=alpha_ibd)
        gpu_post = gpu_hmm.call_site(alt, depth, xs, rho, seq_err=0.01, unif=0.05, alpha_ibd=alpha_ibd)
        np.testing.assert_allclose(gpu_post, ref_post, atol=2e-4, rtol=2e-4)

        ref_num, ref_den = em_chunk_batch(alt, depth, q, rho, c, nt, n, m, ploidy, 0.01, 0.05, alpha_ibd=alpha_ibd)
        gpu_num, gpu_den = gpu_hmm.em_batch(alt, depth, q, rho, seq_err=0.01, unif=0.05, alpha_ibd=alpha_ibd)
        np.testing.assert_allclose(gpu_num, ref_num, atol=2e-4, rtol=2e-4)
        np.testing.assert_allclose(gpu_den, ref_den, atol=2e-4, rtol=2e-4)

    # Batched call_reads_batch: sample 0 has fragments+qual, sample 1 has fragments(no qual), sample 2 is empty
    f0 = np.repeat(np.arange(20, dtype=np.uint64), 3)
    s0 = (np.repeat(np.linspace(10, 580, 20, dtype=np.int64), 3) + np.tile([0, 4, 9], 20)).astype(np.uint32)
    a0 = rng.integers(0, 2, size=len(f0), dtype=np.uint8)
    q0 = rng.integers(15, 38, size=len(f0), dtype=np.uint8)

    f1 = np.repeat(np.arange(15, dtype=np.uint64), 2)
    s1 = (np.repeat(np.linspace(25, 560, 15, dtype=np.int64), 2) + np.tile([0, 6], 15)).astype(np.uint32)
    a1 = rng.integers(0, 2, size=len(f1), dtype=np.uint8)

    empty_u64 = np.empty(0, dtype=np.uint64)
    obs_list = [
        (f0, s0, a0, q0),
        (f1, s1, a1, None),
        (empty_u64, empty_u64.astype(np.uint32), empty_u64.astype(np.uint8), None),
    ]
    anchors = (12, 515)
    for frag_rho in (0.0, 0.25):
        ref_batch = []
        ref_sm = []
        for j, (fj, sj, aj, qj) in enumerate(obs_list):
            amap = {anchors[0]: None, anchors[1]: None}
            rp = call_chunk_reads(
                fj, sj, aj, alt[:, j], depth[:, j], xr, xs, rho, c, nt, n, ploidy,
                read_err=0.06, seq_err=0.01, unif=0.05, state_posteriors=amap, qual=qj, alpha_ibd=0.2,
                frag_rho=frag_rho,
            )
            ref_batch.append(rp)
            ref_sm.append(np.stack([amap[a][1] for a in anchors], axis=0))

        gpu_posts, gpu_sm = gpu_hmm.call_reads_batch(
            obs_list, alt, depth, xr, xs, rho,
            read_err=0.06, seq_err=0.01, unif=0.05, anchor_sites=anchors, alpha_ibd=0.2,
            frag_rho=frag_rho,
        )
        for j in range(b):
            np.testing.assert_allclose(gpu_posts[:, :, j], ref_batch[j], atol=2e-4, rtol=2e-4)
            np.testing.assert_allclose(gpu_sm[j], ref_sm[j], atol=2e-4, rtol=2e-4)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this environment")
def test_cohort_gpu_batched_fragments_joint_call(tmp_path, monkeypatch):
    device = "cuda:0" if gpu_available() else "cpu"
    if not gpu_available():
        monkeypatch.setattr(_inference, "gpu_available", lambda: True)
        monkeypatch.setattr(_hmm_gpu, "gpu_available", lambda: True)
        monkeypatch.setattr(_inference, "TorchHMM", lambda h, p: TorchHMM(h, p, device=device))

    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text(
        "".join(f"chr1\t{(i + 1) * 50}\tA\tG\n" for i in range(6)),
        encoding="ascii",
    )
    sites = load_sites(sites_tsv)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    cache_map = {}
    for idx in range(4):
        name = f"s{idx + 1}"
        cpath = cache_dir / f"{name}.counts.npz"
        opath = cache_dir / f"{name}.obs.npz"
        np.savez(cpath, ref=np.array([3, 1, 4, 2, 3, 1], dtype=np.uint32), alt=np.array([1, 3, 0, 2, 1, 3], dtype=np.uint32))
        if idx < 3:
            np.savez(
                opath,
                frag=np.array([0, 0, 1, 1], dtype=np.uint64),
                site=np.array([0, 2, 3, 5], dtype=np.uint32),
                allele=np.array([0, 1, 1, 0], dtype=np.uint8),
            )
        else:
            np.savez(
                opath,
                frag=np.empty(0, dtype=np.uint64),
                site=np.empty(0, dtype=np.uint32),
                allele=np.empty(0, dtype=np.uint8),
            )
        cache_map[name] = (cpath, opath)

    q_mat = np.tile(np.array([[0.1, 0.9, 0.2, 0.8]], dtype=np.float32), (6, 1))
    opts = InferenceOptions(engine="gpu")
    out_vcf = joint_call_cohort(
        sites=sites, sample_names=list(cache_map), cache_map=cache_map,
        out_vcf_path=tmp_path / "gpu_frags.vcf", q_mat=q_mat, freeze_panel=False,
        nproc=1, batch_size=3, inference_options=opts,
    )
    assert out_vcf.is_file()
