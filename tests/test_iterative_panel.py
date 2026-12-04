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


def test_zero_depth_preserves_copy_and_allele_consensus():
    panel = np.array([[0, 0, 0, 1, 0], [0, 0, 0, 1, 1], [0, 0, 0, 1, 0]])
    states = np.array([[0, 1, 2, 3], [0, 1, 2, 4]])
    anchors = {0: (states, np.array([0.9, 0.1])),
               1: (states, np.array([0.6, 0.4])),
               2: (states, np.array([0.6, 0.4]))}
    depth = np.zeros(3)
    soft = extract_phased_haplotypes("donor", panel, anchors, depth, depth, 4).probabilities
    np.testing.assert_allclose(soft, [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 0.6]], atol=1e-6)
    masked = extract_phased_haplotypes(
        "donor", panel, anchors, depth, depth, 4, options=PhasingOptions(low_confidence="nan"),
    ).probabilities
    np.testing.assert_array_equal(masked[:2], soft[:2])
    assert np.isnan(masked[2, 3]) and np.count_nonzero(np.isnan(masked)) == 1


def test_hmm_dosage_is_allocated_once_to_the_copies():
    panel = np.array([[0, 0, 0, 0], [1, 0, 0, 0]])
    state = (np.array([[0, 1, 2, 3]]), np.array([1.0]))
    # The dosage posterior features a new allele at site 0 and an extra ALT
    # copy at site 1. A second count update would change the allocated dosage.
    dosage = np.array([[0, 0, 1, 0, 0], [0, 0.1, 0.9, 0, 0]])
    q = extract_phased_haplotypes(
        "donor", panel, {0: state, 1: state}, [3, 6], [12, 12], 4, dosage_posterior=dosage,
    ).probabilities
    np.testing.assert_allclose(q[0], 0.5)
    np.testing.assert_allclose(q.sum(axis=1), [2, 1.9], atol=2e-5)
    assert q[1, 0] > 0.95


@pytest.mark.parametrize("dense", [1, 2])
def test_anchor_stride_follows_local_donor_depth(monkeypatch, dense):
    recorded = {}
    original = ChunkInference.call_sample

    def traced(self, alt, depth, *args, state_posteriors=None, **kwargs):
        if state_posteriors is not None:
            recorded[int(depth[0])] = tuple(state_posteriors)
        return original(self, alt, depth, *args, state_posteriors=state_posteriors, **kwargs)

    monkeypatch.setattr(ChunkInference, "call_sample", traced)
    ref = np.tile([[0, 1]], (10, 1))
    dp = np.tile([2, 12], (10, 1))
    chunk, = iterative_dynamic_call(
        np.arange(10), ref, dp // 2, dp, ("target", "deep"), ploidy=2,
        target_sample_ids=("target",), inference_options=InferenceOptions(engine="python"),
        phasing_options=PhasingOptions(dense_anchor_stride=dense),
    )
    assert recorded[2] == (0, 8, 9)
    assert recorded[12] == tuple(dict.fromkeys((*range(0, len(ref), dense), len(ref) - 1)))
    assert chunk.rounds[-1].selections[0].target_sample_id == "target"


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


def test_reserved_columns_are_best_base_matches_and_donors_fill_spare_slots():
    rng = np.random.default_rng(68)
    ref = rng.integers(0, 2, (95, 7)).astype(np.float32)
    peer = rng.integers(0, 2, (95, 8)).astype(np.float32)
    dp = np.full(len(ref), 8)
    alt = 2 * (ref[:, 2] + ref[:, 3] + peer[:, 4] + peer[:, 7])
    _, best = select_chunk_haplotypes(ref, alt, dp, 4, 3)
    bank = DynamicCohortPanel(ref, [
        PhasedHaplotypes("target", peer[:, :4], np.ones(4)),
        PhasedHaplotypes("proxy", peer[:, 4:], np.ones(4), frozenset({"target"})),
        PhasedHaplotypes("peer", peer, np.ones(8)),
    ])
    q, chosen = select_dynamic_window_haplotypes(
        bank, alt, dp, 4, "target", coarse_k=8, max_panel_haps=6, reserve_base_haps=3, near_hamming=0.01,
    )
    np.testing.assert_array_equal(chosen[chosen < ref.shape[1]], best)
    np.testing.assert_array_equal(q, bank.probabilities[:, chosen])
    assert [bank.owners[i] for i in chosen] == [None] * 3 + ["peer"] * 3
    assert all("target" not in bank.sources[i] for i in chosen)
    no_donors = DynamicCohortPanel(ref)
    _, picked = select_dynamic_window_haplotypes(
        no_donors, alt, dp, 4, "target", max_panel_haps=6, reserve_base_haps=3,
    )
    assert len(picked) == 6 and set(best) <= set(picked)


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


@pytest.mark.parametrize("cap", [16, 20, 24])
def test_learned_panel_base_uses_frozen_emissions_and_respects_slots(cap):
    rng = np.random.default_rng(158)
    n = 32
    reference = rng.integers(0, 2, (n, 16)).astype(np.float32)
    reference[1::4, 5] = np.nan
    q = rng.uniform(0.04, 0.96, (n, 20)).astype(np.float32)
    positions = np.arange(n) * 75
    samples = ("target", "peer1", "peer2")
    dp = np.tile([3, 12, 18], (n, 1))
    alt = rng.binomial(dp, rng.random((n, 3)))
    options = InferenceOptions(engine="rust")
    chunk, = iterative_dynamic_call(
        positions, reference, alt, dp, samples,
        learned_panel=q, base_source_ids=("train", "peer1"),
        max_panel_haps=cap, reserve_base_haps=cap - 4,
        target_sample_ids=("target",), inference_options=options,
    )
    xr, xs = prepare_panel_arrays(q, reference)
    engine = ChunkInference(options, 4, 0.01, 0.05)
    expected = engine.call_sample(alt[:, 0], dp[:, 0], xr, xs, compute_rho(positions))
    first, second = chunk.rounds
    np.testing.assert_array_equal(first.posterior[:, :, 0], expected)
    audit, = second.selections
    assert len(audit.indices) == cap and audit.owners.count(None) == cap - 4
    assert audit.backend == ("beam-rust" if cap == 24 else "rust")
    assert all("train" in source and "target" not in source for source in audit.sources)
    assert "target" not in audit.owners
    np.testing.assert_allclose(second.posterior.sum(axis=1), 1, atol=1e-5)


def test_learned_only_base_and_target_training_source_rejection():
    dp = np.full((3, 1), 4)
    q = np.array([[0.1, 0.85], [0.6, 0.35], [0.25, 0.75]])
    alt = dp // 2
    positions = np.arange(3)
    chunk, = iterative_dynamic_call(
        positions, None, alt, dp, ("target",), learned_panel=q, iterations=1, base_source_ids=("train",),
    )
    expected = ChunkInference(InferenceOptions(), 4, 0.01, 0.05).call_sample(
        alt[:, 0], dp[:, 0], q, q, compute_rho(positions),
    )
    np.testing.assert_array_equal(chunk.rounds[0].posterior[:, :, 0], expected)
    with pytest.raises(ValueError, match="training sources overlap"):
        list(iterative_dynamic_call(positions, None, alt, dp, ("target",), learned_panel=q, base_source_ids=("target",)))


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
