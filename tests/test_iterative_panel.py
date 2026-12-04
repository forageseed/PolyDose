"""Exercise donor phasing, strict exclusion and dynamic calling on both engines."""
from time import perf_counter

import numpy as np
import pytest

from polydose._inference import ChunkInference, InferenceOptions
from polydose.hmm import compute_rho, prepare_panel_arrays
from polydose.iterative_panel import (
    DynamicCohortPanel,
    PhasedHaplotypes,
    PhasingOptions,
    extract_phased_haplotypes,
    iterative_dynamic_call,
    select_dynamic_window_haplotypes,
)
from polydose.panel_select import select_chunk_haplotypes


def test_phase_updates_novel_allele_with_fragment_flanks():
    panel = np.array([
        [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0],
        [1, 0, 0, 0], [np.nan] * 4, [0, 0, 0, 0],
    ], dtype=np.float32)
    anchors = {i: (np.array([[0, 1, 2, 3]]), np.array([1.0])) for i in (0, 5)}
    frag = np.repeat(np.arange(16), 4)
    site = np.tile(np.arange(4), 16)
    allele = np.repeat(np.arange(16) < 5, 4).astype(np.uint8)
    alt = np.bincount(site, weights=allele, minlength=len(panel))
    dp = np.bincount(site, minlength=len(panel))
    alt[-1] = dp[-1] = 1

    donor = extract_phased_haplotypes("donor", panel, anchors, alt, dp, 4, observations=(frag, site, allele))
    assert donor.sample_id == "donor" and donor.sources == {"donor"}
    assert donor.quality.shape == (4,) and np.all((0 <= donor.quality) & (donor.quality <= 1))
    assert donor.probabilities[2, 0] > 0.95
    assert np.max(donor.probabilities[2, 1:]) < 0.15
    np.testing.assert_array_equal(donor.probabilities[4], 0.5)
    np.testing.assert_array_equal(donor.probabilities[5], 0)

    unlinked = extract_phased_haplotypes("donor", panel, anchors, alt, dp, 4)
    assert np.all((unlinked.probabilities[2] > 0.15) & (unlinked.probabilities[2] < 0.5))
    unchanged = extract_phased_haplotypes(
        "donor", panel, anchors, alt, dp, 4, options=PhasingOptions(strategy="posterior_only", low_confidence="nan"),
    )
    np.testing.assert_array_equal(unchanged.probabilities[2], 0)
    assert np.isnan(unchanged.probabilities[4]).all()


def test_repeated_copies_keep_track_labels_when_one_copy_switches():
    panel = np.tile(np.array([0.0, 0.25, 0.75, 1.0], dtype=np.float32), (7, 1))
    states = np.array([[0, 0, 2, 3], [0, 1, 1, 3]])
    post = {0: (states, np.array([1.0, 0.0])), 6: (states, np.array([0.0, 1.0]))}
    haps = extract_phased_haplotypes("D", panel, post, np.zeros(7), np.zeros(7), 4).probabilities
    np.testing.assert_array_equal(haps[:4], np.tile(panel[0, states[0]], (4, 1)))
    np.testing.assert_array_equal(haps[4:], np.tile(panel[0, states[1]], (3, 1)))


def test_leave_one_out_precedes_compression_and_ancestry_is_excluded():
    rng = np.random.default_rng(63)
    ref = rng.integers(0, 2, (80, 4)).astype(np.float32)
    own = rng.integers(0, 2, (80, 4)).astype(np.float32)
    proxy = rng.integers(0, 2, (80, 4)).astype(np.float32)
    peer = own.copy()  # A distinct owner must survive exact deduplication.
    near = peer.copy()
    near[30, 0] = 1 - near[30, 0]
    independent = [PhasedHaplotypes("peer", peer, np.full(4, 0.8)), PhasedHaplotypes("near", near, np.full(4, 0.7))]
    contaminated = [PhasedHaplotypes("target", own, np.ones(4)), PhasedHaplotypes("proxy", proxy, np.ones(4),
                                                                               frozenset({"target"}))]
    bank = DynamicCohortPanel(ref, [*contaminated, *independent])
    unpolluted = DynamicCohortPanel(ref, independent)
    dp = np.full(len(ref), 4)
    alt = peer.sum(axis=1)
    for tolerance in (0.0, 0.02):
        expected, _ = select_dynamic_window_haplotypes(
            unpolluted, alt, dp, 4, "target", coarse_k=8, max_panel_haps=6, near_hamming=tolerance,
        )
        result, chosen = select_dynamic_window_haplotypes(
            bank, alt, dp, 4, "target", coarse_k=8, max_panel_haps=6, near_hamming=tolerance,
        )
        np.testing.assert_array_equal(result, expected)
        assert all(bank.owners[i] not in {"target", "proxy"} for i in chosen)
        assert all("target" not in bank.sources[i] for i in chosen)
    assert any(bank.owners[i] == "peer" for i in bank.available_indices("target"))


def _sample_fragments(copies, rng, mean_depth):
    frag, site, allele = [], [], []
    read_id = 0
    starts = range(0, len(copies), 4)
    group_depth = rng.multinomial(mean_depth * len(starts), np.full(len(starts), 1 / len(starts)))
    for start, count in zip(starts, group_depth):
        end = min(start + 4, len(copies))
        for _ in range(count):
            hap = int(rng.integers(copies.shape[1]))
            frag.extend([read_id] * (end - start))
            site.extend(range(start, end))
            allele.extend(copies[start:end, hap])
            read_id += 1
    obs = (np.array(frag, dtype=np.uint64), np.array(site, dtype=np.int64), np.array(allele, dtype=np.uint8))
    return (np.bincount(obs[1], weights=obs[2], minlength=len(copies)),
            np.bincount(obs[1], minlength=len(copies)), obs)


@pytest.mark.parametrize("ploidy,backend", [(4, "rust"), (6, "beam-rust")])
def test_native_dynamic_call_recovers_shared_recombinant(ploidy, backend):
    rng = np.random.default_rng(505)
    n = 128
    ref = rng.integers(0, 2, (n, 16)).astype(np.float32)
    novel = np.arange(n) % 4 < 2
    ref[novel] = 0
    recombinant = np.r_[ref[:n // 2, 0], ref[n // 2:, 1]]
    recombinant[novel] = 1
    truth_copies = np.column_stack((recombinant, ref[:, 2:ploidy + 1]))
    truth = truth_copies.sum(axis=1)
    samples = ("target", "donor1", "donor2", "donor3")
    inputs = {
        sample: _sample_fragments(truth_copies, rng, 2 if i == 0 else 32) for i, sample in enumerate(samples)
    }

    def load(sample, lo, hi):
        frag, site, allele = inputs[sample][2]
        keep = (site >= lo) & (site < hi)
        return frag[keep], site[keep] - lo, allele[keep]

    options = InferenceOptions(engine="rust", beam_max_states=768 if ploidy == 6 else None)
    chunk, = iterative_dynamic_call(
        np.arange(n) * 40, ref, np.column_stack([x[0] for x in inputs.values()]),
        np.column_stack([x[1] for x in inputs.values()]), samples, ploidy=ploidy,
        target_sample_ids=("target",), observation_loader=load, inference_options=options, workers=2,
        phasing_options=PhasingOptions(anchor_stride=4),
    )
    first, second = chunk.rounds
    observed = [x.posterior[:, :, 0].argmax(axis=1) for x in chunk.rounds]
    het = (truth > 0) & (truth < ploidy)
    hard_accuracy = [float(np.mean(x == truth)) for x in observed]
    het_accuracy = [float(np.mean(x[het] == truth[het])) for x in observed]
    print(f"{ploidy}x {backend}, hard {hard_accuracy}, het {het_accuracy}, mean DP {inputs['target'][1].mean():.3f}")
    assert first.selections[0].backend == second.selections[0].backend == backend
    assert hard_accuracy[1] - hard_accuracy[0] >= 0.15
    assert het_accuracy[1] - het_accuracy[0] >= 0.15
    assert second.panel_haplotypes == ref.shape[1] + len(samples) * ploidy
    selection, = second.selections
    assert any(owner and owner.startswith("donor") for owner in selection.owners)
    assert "target" not in selection.owners and all("target" not in row for row in selection.sources)
    for result in chunk.rounds:
        np.testing.assert_allclose(result.posterior.sum(axis=1), 1, atol=1e-5)


def test_streaming_extra_rounds_and_independent_target_output_order():
    rng = np.random.default_rng(123)
    ref = rng.integers(0, 2, (17, 5)).astype(np.float32)
    samples = ("a", "b", "c", "d", "e")
    depth = np.full((len(ref), len(samples)), 8)
    alt = rng.binomial(depth, 0.6)
    results = list(iterative_dynamic_call(
        np.arange(len(ref)), ref, alt, depth, samples,
        donor_sample_ids=samples[:-1], target_sample_ids=("e", "a"), ploidy=4, iterations=4,
        chunk_size=6, overlap=2, lam=0, max_panel_haps=6, inference_options=InferenceOptions(engine="rust"),
    ))
    assert [(x.start, x.end, x.extended_start, x.extended_end) for x in results] == [
        (0, 6, 0, 8), (6, 12, 4, 14), (12, 17, 10, 17),
    ]
    for chunk in results:
        assert chunk.target_sample_ids == ("e", "a")
        assert len(chunk.rounds) == 4
        assert chunk.rounds[2].panel_haplotypes > chunk.rounds[1].panel_haplotypes
        for result in chunk.rounds:
            assert result.posterior.shape == (chunk.end - chunk.start, 5, 2)
            for target, selection in zip(chunk.target_sample_ids, result.selections):
                assert selection.target_sample_id == target
                assert target not in selection.owners
                assert all(target not in reads for reads in selection.sources)


def test_empty_donor_pool_matches_fixed_panel():
    reference = np.array([[1.0], [np.nan], [0.0]], dtype=np.float32)
    depth = np.array([[1], [0], [1]])
    chunk, = iterative_dynamic_call(np.array([1, 2, 3]), reference, depth, depth, ("a",), donor_sample_ids=())
    np.testing.assert_array_equal(chunk.rounds[0].posterior, chunk.rounds[1].posterior)


@pytest.mark.parametrize("h", [200, 1020])
def test_large_panel_candidates_match_direct_selection_accuracy(h):
    rng = np.random.default_rng(215)
    n = 480
    panel = rng.integers(0, 2, (n, h)).astype(np.float32)
    ploidy = 4
    bank = DynamicCohortPanel(panel[:, :16], [
        PhasedHaplotypes(f"d{i}", panel[:, i:i + 4], np.ones(4)) for i in range(16, h, 4)
    ])
    truth = panel[:, [5, 39, 87, 157]].sum(axis=1)
    dp = (rng.random(n) < 0.58).astype(np.float32) * 4
    alt = dp * truth / ploidy
    q, indices = select_dynamic_window_haplotypes(bank, alt, dp, ploidy, "held_out")
    assert len(indices) == 16 and len(bank.available_indices("held_out")) == h
    assert {5, 39, 87, 157} <= set(indices)
    if h != 200:
        return

    direct, _ = select_chunk_haplotypes(panel, alt, dp, ploidy, 16)
    engine = ChunkInference(InferenceOptions(engine="rust"), ploidy, 0.01, 0.05)
    rho = compute_rho(np.arange(n) * 20)
    calls = []
    for subset in (q, direct):
        xr, xs = prepare_panel_arrays(None, subset)
        calls.append(engine.call_sample(alt, dp, xr, xs, rho).argmax(axis=1))
    het = (truth > 0) & (truth < ploidy)
    accuracy = [np.mean(call == truth) for call in calls]
    het_accuracy = [np.mean(call[het] == truth[het]) for call in calls]
    assert accuracy[0] >= accuracy[1] - 0.02
    assert het_accuracy[0] >= het_accuracy[1] - 0.02
    staged_time, direct_time = [], []
    for _ in range(7):
        start = perf_counter()
        select_dynamic_window_haplotypes(bank, alt, dp, ploidy, "held_out")
        staged_time.append(perf_counter() - start)
        start = perf_counter()
        select_chunk_haplotypes(panel, alt, dp, ploidy, 16)
        direct_time.append(perf_counter() - start)
    staged_ms, direct_ms = 1000 * np.median((staged_time, direct_time), axis=1)
    print(f"H=200 staged {staged_ms:.3f} ms, direct {direct_ms:.3f} ms, hard {accuracy}, het {het_accuracy}")
    assert staged_ms < 100
