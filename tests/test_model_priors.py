import numpy as np
import pytest
from scipy.stats import wilcoxon

from polydose._hmm_rust import RustHMM, call_rust_beam, rust_priors_available
from polydose._inference import ChunkInference, InferenceOptions
from polydose.hmm import build_states, compute_rho
from polydose.hmm_pruned import call_chunk_pruned
from polydose.model_priors import (
    compute_state_prior,
    estimate_alpha_ibd,
    estimate_local_lam_from_panel,
    load_genetic_map_rho,
    phred_to_error,
)
from polydose.panel import Sites, load_sites


def test_phred_floors_and_validation():
    np.testing.assert_allclose(phred_to_error([0, 8, 10, 12, 20, 40]), [0.5, 10**-0.8, 0.1, 10**-1.2, 0.01, 0.005])
    with pytest.raises(ValueError, match="Phred"):
        phred_to_error([30, np.nan])
    with pytest.raises(ValueError, match="min_err"):
        phred_to_error([30], min_err=0.6)


def test_genetic_map_interpolation_and_chromosome_breaks(tmp_path):
    path = tmp_path / "sites.tsv"
    path.write_text("chr1 1 A T\nchr1 11 A T\nchr1 21 A T\nchr1 31 A T\nchr1 51 A T\nchr2 10 A T\nchr2 20 A T\n")
    sites = load_sites(path)
    genetic = tmp_path / "map.tsv"
    genetic.write_text("# map\nchrom pos cM\nchr1 31 2\nchr1 11 0\nchr1 41 1002\nchr1 11 0\nchr2 20 4\n")
    rho = load_genetic_map_rho(sites, genetic, max_rho=0.8, fallback_lam=0.002)
    np.testing.assert_allclose(rho, [0, -np.expm1(-0.01), -np.expm1(-0.01), -np.expm1(-0.01), .8, 0, -np.expm1(-.02)])
    with pytest.raises(ValueError, match="chr2"):
        load_genetic_map_rho(sites, genetic)
    genetic.write_text("chr1 1 3\nchr1 31 2\n")
    with pytest.raises(ValueError, match="nondecreasing"):
        load_genetic_map_rho(sites, genetic)
    with pytest.raises(ValueError, match="local_lam"):
        compute_rho(sites.pos, local_lam=np.ones(1))


@pytest.mark.parametrize("base", ["uniform", "multinomial"])
@pytest.mark.parametrize("ploidy", [3, 4, 6])
def test_state_prior_normalization_and_pair_moment(base, ploidy):
    haps = 5
    states, _ = build_states(haps, ploidy)
    alpha = 0.38
    zero = compute_state_prior(states, haps, 0, base=base)
    weights = compute_state_prior(states, haps, alpha, base=base)
    np.testing.assert_allclose(weights.sum(), 1.0)
    np.testing.assert_allclose(zero.sum(), 1.0)
    pair = np.mean(np.stack([states[:, i] == states[:, j] for i in range(ploidy) for j in range(i)]), axis=0)
    background = 2 / (haps + 1) if base == "uniform" else 1 / haps
    assert zero @ pair == pytest.approx(background)
    one_pair = zero @ (pair * pair) / background
    paired_units = background + (1 - background) * (ploidy // 2) / (ploidy * (ploidy - 1) / 2)
    assert weights @ pair == pytest.approx((1 - alpha) * background + alpha * (one_pair + paired_units) / 2)
    assert weights[0] > zero[0]
    np.testing.assert_allclose(compute_state_prior(states[::7, ::-1], haps, alpha, base=base), weights[::7])


@pytest.mark.parametrize("engine", ["python", "rust"])
@pytest.mark.parametrize("beam", [None, 4])
def test_low_quality_mismatches_do_not_call_false_het(engine, beam):
    if engine == "rust" and not rust_priors_available():
        pytest.skip("native model-priors extension unavailable")
    # Independent fragments overlap a locally constant copying state. The
    # three wrong ALT observations have Phred 8, 10 and 12, respectively.
    q = np.tile(np.array([0., 1.], dtype=np.float32), (17, 1))
    order = np.arange(len(q))[::-1]
    obs = (order, order, np.r_[np.zeros(14, dtype=int), np.ones(3, dtype=int)][order])
    qual = np.r_[np.full(14, 40), [8, 10, 12]][order]
    depth = np.ones(len(q))
    alt = np.bincount(obs[1], weights=obs[2], minlength=len(q))
    inference = ChunkInference(InferenceOptions(engine=engine, beam_max_states=beam, beam_mass=1.0), 4, .01, .05)
    ordered = tuple(row[::-1] for row in obs)
    fixed = inference.call_sample(alt, depth, q, q, np.zeros(len(q)), obs=ordered)
    variable = inference.call_sample(alt, depth, q, q, np.zeros(len(q)), obs=obs, qual=qual)
    assert fixed[0].argmax() == 1
    assert variable[0].argmax() == 0
    assert variable[0, 0] > fixed[0, 0] + .3
    np.testing.assert_array_equal(variable, inference.call_sample(alt, depth, q, q, np.zeros(len(q)), obs=ordered, qual=qual[::-1]))
    with pytest.raises(ValueError, match="one Phred"):
        inference.call_sample(alt, depth, q, q, np.zeros(len(q)), obs=obs, qual=qual[:-1])


@pytest.mark.skipif(not rust_priors_available(), reason="native model-priors extension unavailable")
def test_extended_exact_and_full_beam_agree_on_calls_anchors_and_em():
    rng = np.random.default_rng(19027)
    h, p, size = 5, 4, 23
    q = rng.choice([.03, .5, .97], (size, h)).astype(np.float32)
    rho = np.r_[0., rng.uniform(.02, .9, size - 1)].astype(np.float32)
    frag = np.repeat(np.arange(size - 1), 2)
    loc = (np.arange(size - 1)[:, None] + [0, 1]).ravel()
    alleles, qual = rng.integers(0, 2, len(loc)), rng.integers(7, 43, len(loc))
    alt = np.bincount(loc, weights=alleles, minlength=size)
    depth = np.bincount(loc, minlength=size)
    obs = frag, loc, alleles
    flags = dict(alpha_ibd=.53, qual=qual, unif=.2)
    anchor_sites = (0, 11, size - 1)
    native = RustHMM(h, p)
    exact, weights = native.call_reads(*obs, alt, depth, q, q, rho, anchor_sites=anchor_sites, **flags)
    n_exact, d_exact = native.em_reads(*obs, q, rho, **flags)
    for beam in (call_chunk_pruned, call_rust_beam):
        anchors = dict.fromkeys(anchor_sites)
        post, num, den = beam(alt, depth, q, rho, p, beam_mass=1, obs=obs, collect_em=True,
                              state_posteriors=anchors, **flags)
        np.testing.assert_allclose(post, exact, atol=1e-6)
        np.testing.assert_allclose(num, n_exact, atol=3e-6)
        np.testing.assert_allclose(den, d_exact, atol=3e-6)
        for t, target in zip(anchor_sites, weights):
            states, row = anchors[t]
            np.testing.assert_allclose(row[np.lexsort(states.T[::-1])], target, atol=1e-6)
    for engine in ('python', 'rust'):
        inf = ChunkInference(InferenceOptions(engine=engine), p, .01, .2)
        num, den = inf.em(alt[:, None], depth[:, None], q, rho, observations=[(*obs, qual)], alpha_ibd=.53)
        np.testing.assert_allclose(num, n_exact, atol=3e-6)
        np.testing.assert_allclose(den, d_exact, atol=3e-6)
        post = inf.call_sites(alt[:, None], depth[:, None], q, rho, alpha_ibd=.53)
        np.testing.assert_allclose(post, native.call_site(alt[:, None], depth[:, None], q, rho, alpha_ibd=.53, unif=.2), atol=1e-6)
    # Ambiguous observations signal earlier pure-prior states via the
    # backward pass, and exact resets recover the same prior at every site.
    post, anchors = native.call_site(np.zeros((size, 1)), np.zeros((size, 1)), q, np.ones(size),
                                     alpha_ibd=.85, unif=1, anchor_sites=anchor_sites)
    expected = compute_state_prior(native.states, h, .85)
    np.testing.assert_allclose(anchors[0], np.broadcast_to(expected, anchors[0].shape), atol=1e-7)
    np.testing.assert_allclose(post.sum(axis=1), 1, atol=1e-7)


def test_local_ld_rates_help_on_a_simulated_chromosome():
    rng = np.random.default_rng(125094)
    n, h, p, samples = 660, 8, 4, 24
    pos = np.arange(1, n + 1) * 1000
    center = (pos >= 180_000) & (pos < 480_000)
    sites = Sites(["chr1"], np.zeros(n, dtype=int), pos, [], [], [], [("chr1", 0, n)])
    drift = np.where(center, .002, .22)
    flips = rng.random((n, h)) < drift[:, None]
    flips[0] = rng.random(h) < .5
    panel = np.logical_xor.accumulate(flips, axis=0).astype(np.float32)
    local_lam = estimate_local_lam_from_panel(sites, panel, window_bp=120_000)
    assert np.median(local_lam[center]) < np.median(local_lam[~center]) * .6
    np.testing.assert_array_equal(estimate_local_lam_from_panel(sites, np.zeros_like(panel)), np.full(n, 1e-4))
    rho_fixed = compute_rho(pos)
    rho_local = compute_rho(pos, local_lam=local_lam)
    rho_true = compute_rho(pos, local_lam=np.where(center, .25e-4, 2.2e-4))
    states, nt = build_states(h, p)
    neighbor = nt.T.tocsr()
    path = np.empty((n, samples), dtype=int)
    path[0] = rng.integers(len(states), size=samples)
    for t in range(1, n):
        path[t] = path[t - 1]
        for i in np.flatnonzero(rng.random(samples) < rho_true[t]):
            row = neighbor[path[t, i]].indices
            path[t, i] = rng.integers(len(states)) if rng.random() < .05 else rng.choice(row)
    truth = panel[np.arange(n)[:, None, None], states[path]].sum(axis=2).astype(int)
    depth = rng.poisson(1.5, size=truth.shape)
    alt = rng.binomial(depth, .01 + .98 * truth / p)
    inf = ChunkInference(InferenceOptions(engine="python"), p, .01, .05)
    fixed = inf.call_sites(alt, depth, panel, rho_fixed)
    local = inf.call_sites(alt, depth, panel, rho_local)
    fixed_loss, local_loss = (_sample_log_loss(post, truth) for post in (fixed, local))
    assert (fixed_loss - local_loss).mean() > .003
    assert wilcoxon(fixed_loss - local_loss, alternative="greater").pvalue < .01


def _sample_log_loss(post, truth):
    matched = np.take_along_axis(post, truth[:, None, :], axis=1)[:, 0, :]
    return -np.log(np.maximum(matched, 1e-12)).mean(axis=0)


@pytest.mark.skipif(not rust_priors_available(), reason="native model-priors extension unavailable")
def test_sparse_native_beam_batches_qualities_without_cross_sample_mixing():
    rng = np.random.default_rng(11)
    q = rng.integers(0, 2, size=(9, 24)).astype(np.float32)
    rho = compute_rho(np.arange(len(q)) * 200)
    frag = np.repeat(np.arange(len(q) - 1), 2)
    loc = (np.arange(len(q) - 1)[:, None] + [0, 1]).ravel()
    allele = rng.integers(0, 2, len(loc))
    qual = rng.integers(7, 41, len(loc))
    alt = np.bincount(loc, weights=allele, minlength=len(q))
    depth = np.bincount(loc, minlength=len(q))
    obs = frag, loc, allele
    flags = dict(alpha_ibd=.71, beam_max_states=32, beam_mass=1.)
    stats = [{}, {}]
    combined = call_rust_beam(np.column_stack((alt, alt)), np.column_stack((depth, depth)), q, rho, 6,
                              obs=[obs, obs], qual=[qual, None], threads=2, stats=stats, **flags)
    assert stats[0]["total_states"] > 200_000 and stats[0]["peak_states"] <= 32
    for i, quality in enumerate((qual, None)):
        separate = call_rust_beam(alt, depth, q, rho, 6, obs=obs, qual=quality, **flags)
        np.testing.assert_array_equal(combined[:, :, i], separate)
    assert np.max(np.abs(combined[:, :, 0] - combined[:, :, 1])) > 1e-3


@pytest.mark.parametrize("ploidy", [4, 6])
def test_estimate_alpha_on_disjoint_polyploid_dosages(ploidy):
    rng = np.random.default_rng(944 + ploidy)
    n, h = 6000, 6
    panel = (rng.random((n, h)) < .45).astype(np.float32)
    # Simulate two related gametes. Each gamete can carry a duplicated
    # copy, and selfing can transmit the same gamete twice.
    g = ploidy // 2
    first, second = rng.integers(h, size=(2, n, g))
    for gamete in (first, second):
        duplicate = rng.random(n) < .4
        gamete[duplicate, 1] = gamete[duplicate, 0]
    selfed = rng.random(n) < .75
    second[selfed] = first[selfed]
    truth = panel[np.arange(n)[:, None], np.column_stack((first, second))].sum(axis=1).astype(int)
    alpha = estimate_alpha_ibd(truth[::2], panel[::2], ploidy)
    one_hot = np.eye(ploidy + 1)[truth[::2]]
    assert alpha == pytest.approx(estimate_alpha_ibd(one_hot, panel[::2], ploidy))
    assert alpha > .07
    # Each row represents an independent locus. Entire copy states refresh
    # between rows, so no genotype from the calibration fold enters inference.
    panel, truth = panel[1::2], truth[1::2]
    depth = rng.poisson(2, size=(len(panel), 1))
    alt = rng.binomial(depth, (.01 + .98 * truth / ploidy)[:, None])
    inf = ChunkInference(InferenceOptions(engine="python"), ploidy, .01, 1.)
    fixed = inf.call_sites(alt, depth, panel, np.ones(len(panel)))[:, :, 0]
    learned = inf.call_sites(alt, depth, panel, np.ones(len(panel)), alpha_ibd=alpha)[:, :, 0]
    assert _sample_log_loss(learned[:, :, None], truth[:, None])[0] < _sample_log_loss(fixed[:, :, None], truth[:, None])[0]
    for d in (0, 2, ploidy):
        y = truth == d
        assert np.square(learned[:, d] - y).mean() < np.square(fixed[:, d] - y).mean()
        assert np.mean(learned[y].argmax(axis=1) == d) > np.mean(fixed[y].argmax(axis=1) == d)
    assert (learned.argmax(axis=1) == truth).mean() > (fixed.argmax(axis=1) == truth).mean()
