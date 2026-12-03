"""Synthetic breakpoint, SV carrier learning and joint VCF checks."""

from __future__ import annotations

import dataclasses
import gzip
import itertools
from pathlib import Path

import numpy as np
import pytest

from polydose import cohort
from polydose._hmm_rust import RustHMM
from polydose._inference import InferenceOptions
from polydose.cli import main
from polydose.panel import Sites
from polydose.sv import fit_sv_carriers, infer_sv_dosage, load_sv_counts, load_sv_sites, scan_sv_sample


_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_SUBSTITUTION = str.maketrans("ACGT", "CGTA")


def _reverse_complement(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _mutate_half(seq: str, positions: tuple[int, ...]) -> str:
    out = list(seq)
    for pos in positions:
        out[pos] = out[pos].translate(_SUBSTITUTION)
    return "".join(out)


def _write_fastq(path: Path, reads: list[tuple[str, str, str | None]]) -> None:
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="ascii", newline="\n") as fh:
        for name, seq, qual in reads:
            qual = "I" * len(seq) if qual is None else qual
            fh.write(f"@{name}\n{seq}\n+\n{qual}\n")


def _fixtures(tmp_path: Path, *, ambiguous: bool = False):
    rng = np.random.default_rng(1003)
    alphabet = np.array(list("ACGT"))
    ref = "".join(rng.choice(alphabet, 1600))
    insert = "".join(rng.choice(alphabet, 59))
    fa = tmp_path / "ref.fa"
    # Wrap to exercise anchor extraction across lines and both contig coordinates.
    fa.write_text(">chr1 metadata\n" + "\n".join(ref[i : i + 57] for i in range(0, len(ref), 57)) + "\n", encoding="ascii")
    dpos, dend, ipos = 240, 295, 720
    left = ref[dpos - 15 : dpos + 15]
    right = ref[dend - 15 : dend + 15]
    del_alt = ref[dpos - 15 : dpos] + ref[dend : dend + 15]
    ins_ref = ref[ipos - 15 : ipos + 15]
    ins_alt = ref[ipos - 15 : ipos] + insert[:15]

    path = tmp_path / "sv.tsv"
    rows = [
        ("del1", "chr1", dpos, dend, "DEL", dpos - dend, left, right, del_alt),
        ("ins1", "chr1", ipos, ipos, "INS", len(insert), ins_ref, ins_ref, ins_alt),
    ]
    if ambiguous:
        a_pos = 1210
        a_ref = ref[a_pos - 15 : a_pos + 15]
        a_alt = _mutate_half(a_ref, (19, 24))
        rows.append(("ambiguous", "chr1", a_pos, a_pos, "INS", 58, a_ref, a_ref, a_alt))
    with path.open("w", encoding="ascii", newline="\n") as fh:
        fh.write("id\tchrom\tpos\tend\tsvtype\tsvlen\tref_left\tref_right\talt_junction\n")
        for row in rows:
            fh.write("\t".join(map(str, row)) + "\n")
    return ref, fa, path, load_sv_sites(path, fa)


def test_kwin_sv_breakpoint_tolerance_and_mates(tmp_path: Path) -> None:
    ref, fa, path, sv_sites = _fixtures(tmp_path, ambiguous=True)
    deletion, insertion, ambiguous = sv_sites
    assert deletion.ref == ref[deletion.pos - 1]
    assert insertion.ref == ref[insertion.pos - 1]

    r1, r2 = tmp_path / "mates_1.fq", tmp_path / "mates_2.fq.gz"
    _write_fastq(
        r1,
        [
            ("left0/1", deletion.ref_left, None),
            ("left1/1", _mutate_half(deletion.ref_left, (17, 25)), None),
            ("right/1", deletion.ref_right, None),
            ("alt/1", _reverse_complement(_mutate_half(deletion.alt_junction, (2, 6))), None),
            ("conflict/1", deletion.ref_left, None),
            ("too_many_mismatches/1", _mutate_half(deletion.alt_junction, (3, 6, 9)), None),
            ("low_quality/1", deletion.alt_junction, "!" * 30),
            ("ins_ref/1", insertion.ref_left, None),
            ("ins_alt/1", _reverse_complement(insertion.alt_junction), None),
            ("ambiguous/1", ambiguous.alt_junction, None),
        ],
    )
    _write_fastq(
        r2,
        [
            ("right/2", _reverse_complement(deletion.ref_right), None),
            ("left0/2", deletion.ref_left, None),
            ("conflict/2", deletion.alt_junction, None),
            ("ins_alt/2", insertion.alt_junction, None),
            ("ins_ref/2", _reverse_complement(insertion.ref_left), None),
        ],
    )
    counts = scan_sv_sample("sample", [r1, r2], sv_sites, tmp_path / "cache", kwin_threads=2)
    raw_ref, alt = load_sv_counts(counts, sv_sites)
    corrected_ref, _ = load_sv_counts(counts, sv_sites, effective=True)
    np.testing.assert_array_equal(raw_ref, [2, 1, 0])
    np.testing.assert_array_equal(alt, [1, 1, 0])
    np.testing.assert_array_equal(corrected_ref, [1.5, 1, 0])
    assert scan_sv_sample("sample", [], sv_sites, counts.parent) == counts
    changed = [dataclasses.replace(deletion, alt_junction=_mutate_half(deletion.alt_junction, (4,))), insertion, ambiguous]
    with pytest.raises(ValueError, match="breakpoint definitions differ"):
        load_sv_counts(counts, changed)


def test_sv_carrier_modes_and_repeated_copies() -> None:
    states = np.array([[0, 0, 1, 2], [1, 2, 2, 2]], dtype=np.int16)
    priors = [(states, np.array([0.8, 0.2])), (states[:1], np.ones(1))]
    carrier = np.array([0.0, np.nan, 1.0])
    counts = (np.array([0, 1]), np.array([9, 8]))
    base = fit_sv_carriers(priors, carrier, *counts, mode="none")
    q = fit_sv_carriers(priors, carrier, *counts, mode="unknown")
    np.testing.assert_array_equal(base, [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(q[[0, 2]], [0.0, 1.0])
    assert q[1] > base[1]
    all_q = fit_sv_carriers(priors, carrier, *counts, mode="all")
    assert all_q[0] > 0.5
    ride = infer_sv_dosage(priors, base, *counts, use_reads=False)
    np.testing.assert_allclose(ride[-1], [0, 0.5, 0.5, 0, 0], atol=1e-7)

    # Check a single EM iteration against explicit copy assignments.
    small = np.array([0.31, 0.42, 0.76])
    evidence_num = np.zeros(3)
    evidence_den = np.zeros(3)
    for state, weight in zip(*priors[0]):
        prob = small[state]
        for binary in itertools.product((0, 1), repeat=4):
            values = np.array(binary)
            dosage = values.sum()
            f = 0.01 + 0.98 * dosage / 4
            joint = weight * np.prod(np.where(values, prob, 1 - prob)) * f**9
            np.add.at(evidence_den, state, joint)
            np.add.at(evidence_num, state, joint * values)
    one_step = fit_sv_carriers(priors[:1], small, counts[0][:1], counts[1][:1], mode="all", iters=1)
    np.testing.assert_allclose(one_step, evidence_num / evidence_den, atol=5e-8)


def test_sv_em_recovers_noisy_carriers_on_held_out_samples() -> None:
    rng = np.random.default_rng(69120)
    haps, ploidy, n_train, n_test, n_variants = 6, 4, 88, 120, 12
    n_samples = n_train + n_test
    states = np.array(list(itertools.combinations_with_replacement(range(haps), ploidy)), dtype=np.int16)
    copies = rng.integers(haps, size=(n_samples, ploidy))
    snp_panel = rng.integers(2, size=(112, haps))
    actual_snp_doses = snp_panel[:, copies].sum(axis=2).T
    possible_snp_doses = snp_panel[:, states].sum(axis=2)
    dp = rng.poisson(2.0, actual_snp_doses.shape)
    alt = rng.binomial(dp, 0.01 + 0.98 * actual_snp_doses / ploidy)
    fractions = 0.01 + 0.98 * possible_snp_doses / ploidy
    # This is the exact SNP HMM state posterior for a constant copying path (rho = 0).
    log_prior = alt @ np.log(fractions) + (dp - alt) @ np.log1p(-fractions)
    state_weights = np.exp(log_prior - log_prior.max(axis=1, keepdims=True))
    state_priors = [(states, weight) for weight in state_weights]

    carrier = np.zeros((n_variants, haps), dtype=np.int8)
    for j in range(n_variants):
        carrier[j, rng.choice(haps, size=2 + j % 3, replace=False)] = 1
    panel = carrier.copy()
    errors = rng.choice(panel.size, size=round(0.15 * panel.size), replace=False)
    panel.flat[errors] ^= 1

    truth = carrier[:, copies].sum(axis=2)
    depth = rng.poisson(2.0, truth.shape)
    obs_alt = rng.binomial(depth, 0.01 + 0.98 * truth / ploidy)
    obs_ref = depth - obs_alt
    dosage_frac = 0.01 + 0.98 * np.arange(ploidy + 1) / ploidy
    guesses = np.empty((n_variants, n_test), dtype=np.int8)
    per_site = np.empty_like(guesses)
    actual = truth[:, n_train:]
    learned = np.empty_like(carrier)
    for j in range(n_variants):
        q = fit_sv_carriers(
            state_priors[:n_train], panel[j], obs_ref[j, :n_train], obs_alt[j, :n_train],
            mode="all", iters=25,
        )
        learned[j] = q > 0.5
        post = infer_sv_dosage(state_priors[n_train:], q, obs_ref[j, n_train:], obs_alt[j, n_train:])
        np.testing.assert_allclose(post.sum(axis=1), 1.0, atol=2e-7)
        guesses[j] = post.argmax(axis=1)
        # Give the per-site baseline a smoothed dosage prior from independent training truth.
        dosage_prior = np.bincount(truth[j, :n_train], minlength=5) + 0.5
        score = (
            np.log(dosage_prior)
            + obs_alt[j, n_train:, None] * np.log(dosage_frac)
            + obs_ref[j, n_train:, None] * np.log1p(-dosage_frac)
        )
        per_site[j] = score.argmax(axis=1)

    assert np.mean(learned.flat[errors] == carrier.flat[errors]) >= 0.9
    # Rows alternate DEL and INS. Both types must benefit under identical coverage.
    for rows in (slice(0, None, 2), slice(1, None, 2)):
        true = actual[rows]
        hard = guesses[rows] == true
        baseline = per_site[rows] == true
        het = (true > 0) & (true < ploidy)
        assert hard.mean() > baseline.mean() + 0.12
        assert hard[het].mean() >= 1.5 * baseline[het].mean()


@pytest.mark.parametrize("site_only", [False, True])
def test_snp_sv_run_writes_joint_vcf(tmp_path: Path, monkeypatch, capsys, site_only: bool) -> None:
    ref, fa, path, sv_sites = _fixtures(tmp_path)
    snps = [(p, ref[p - 1], ref[p - 1].translate(_SUBSTITUTION)) for p in (175, 210, 365, 525, 620, 800, 930, 1140)]
    snp_sites = tmp_path / "sites.tsv"
    snp_sites.write_text("".join(f"chr1\t{pos}\t{a}\t{b}\n" for pos, a, b in snps), encoding="ascii")
    snp_panel = tmp_path / "panel.tsv"
    snp_panel.write_text(
        "snp\th0\th1\th2\th3\n"
        + "".join(f"chr1_{pos}\t0\t1\t{i % 2}\t{(i // 2) % 2}\n" for i, (pos, _, _) in enumerate(snps)),
        encoding="ascii",
    )
    sv_panel = tmp_path / "sv_panel.tsv"
    sv_panel.write_text("sv\th1\th0\th3\th2\ndel1\t1\t0\t1\tNA\nins1\t0\t1\t0\t1\n", encoding="ascii")
    reads = [(f"snp{i}", ref[pos - 36 : pos + 36], None) for i, (pos, _, _) in enumerate(snps)]
    for site in sv_sites:
        reads.extend(((f"{site.id}/1", site.alt_junction, None), (f"{site.id}_ref", site.ref_left, None)))
    fq = tmp_path / "reads.fq.gz"
    _write_fastq(fq, reads)
    args = [
        "run", "--ref", str(fa), "--sites", str(snp_sites), "--panel", str(snp_panel),
        "--fq", str(fq), "--sample", "sample", "--work-dir", str(tmp_path / "work"),
        "--em-mode", "fixed", "--sv-sites", str(path), "--sv-panel", str(sv_panel), "--sv-em", "all",
        "--threads", "1", "--jobs", "1", "--kwin-threads", "2", "--chunk-size", "3", "--overlap", "1",
    ]
    if site_only:
        args.append("--no-obs")
    native_method = "call_site" if site_only else "call_reads"
    call_native = getattr(RustHMM, native_method)
    native_anchors = []

    def track_anchors(self, *args, **kwargs):
        if kwargs.get("anchor_sites"):
            native_anchors.extend(kwargs["anchor_sites"])
        return call_native(self, *args, **kwargs)

    monkeypatch.setattr(RustHMM, native_method, track_anchors)
    outputs = []
    for engine in ("rust", "python"):
        vcf = tmp_path / f"joint-{engine}.vcf.gz"
        main([*args, "--hmm-engine", engine, "--out", str(vcf)])
        assert f"sv_anchor_backend={engine}" in capsys.readouterr().out
        with gzip.open(vcf, "rt", encoding="utf-8") as fh:
            outputs.append(fh.read().splitlines())
    assert len(native_anchors) == 2
    lines, python_lines = outputs
    assert lines == python_lines

    assert lines[0] == "##fileformat=VCFv4.2"
    for key in ("SVTYPE", "END", "SVLEN"):
        assert any(line.startswith(f"##INFO=<ID={key},") for line in lines)
    records = [line.split("\t") for line in lines if not line.startswith("#")]
    assert len(records) == len(snps) + len(sv_sites)
    assert [int(row[1]) for row in records] == sorted(int(row[1]) for row in records)
    for row in records:
        assert row[8] == "GT:DS:GP:MP:AD:DP"
        gt, _, gps, _, ad, dp = row[9].split(":")
        assert len(gt.split("/")) == 4
        assert abs(sum(map(float, gps.split(","))) - 1) < 5e-4
        assert sum(map(int, ad.split(","))) == int(dp)
        if row[4] not in ("<DEL>", "<INS>"):
            continue
        site, = (site for site in sv_sites if site.id == row[2])
        assert row[3:5] == [site.ref, f"<{site.svtype}>"]
        info = dict(item.split("=") for item in row[7].split(";"))
        assert info.keys() >= {"SVTYPE", "END", "SVLEN", "NS", "DP", "AC", "AN", "AF", "DR2"}
        assert info["SVTYPE"] == site.svtype
        assert int(info["END"]) == site.end
        assert int(info["SVLEN"]) == site.svlen
        assert int(info["DP"]) == int(dp) == 2
        assert ad == "1,1"


def test_joint_call_splits_only_cores_that_exceed_unique_anchor_budget(tmp_path: Path, monkeypatch, capsys) -> None:
    n_sites, samples, haps = 26_000, 18, 20
    pos = np.arange(n_sites) * 20 + 1
    sites = Sites(["chr1"], np.zeros(n_sites, dtype=np.int32), pos, ["A"] * n_sites, ["G"] * n_sites,
                  [f"chr1_{p}" for p in pos], [("chr1", 0, n_sites)])
    _, _, _, (deletion, _) = _fixtures(tmp_path)
    # The first SNP core has over 100 SVs concentrated at three SNPs. The
    # second core has 205 distinct anchors and must be split.
    positions = [500, 9_500] + [23_000] * 137 + list(range(25_000, 25_820, 4))
    variants = [
        dataclasses.replace(deletion, pos=int(pos[anchor]), end=int(pos[anchor]) - deletion.svlen, id=f"sv{i}")
        for i, anchor in enumerate(positions)
    ]
    names = [f"sample{i}" for i in range(samples)]
    cache = {name: (tmp_path / f"{name}.counts.npz", None) for name in names}
    planned = []

    def record_batch(task):
        assert len(task.sample_indices) == samples
        ext_s0, ext_s1 = task.extended
        core_s0, core_s1 = task.core
        assert 0 <= ext_s0 <= core_s0 < core_s1 <= ext_s1 <= n_sites
        planned.append((task.core, tuple(ext_s0 + t for t in task.state_sites)))
        return []

    class Writer:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def write_mixed_chunk(self, *_):
            pass

    # Isolate the real coordinator's plan without computing 26,000 SNP posteriors.
    monkeypatch.setattr(cohort, "StreamingVcfWriter", Writer)
    monkeypatch.setattr(cohort, "_run_call_batch", record_batch)
    monkeypatch.setattr(cohort, "_call_sv_chunk", lambda *args: (None, None, None))
    cohort.joint_call_cohort(
        sites, names, cache, tmp_path / "plan.vcf.gz", panel_mat=np.zeros((n_sites, haps), dtype=np.float32),
        batch_size=samples, nproc=1, work_dir=tmp_path, inference_options=InferenceOptions(engine="rust"),
        sv_sites=variants, sv_counts_paths=[tmp_path / "sv.counts.npz"] * samples,
    )
    assert planned[0] == ((0, 25_000), (500, 9_500, 23_000))
    assert [len(anchors) for _, anchors in planned] == [3, 100, 100, 5]
    assert [a for _, anchors in planned for a in anchors] == sorted(set(positions))
    assert [stop for (_, stop), _ in planned] == [start for (start, _), _ in planned[1:]] + [n_sites]
    assert "chunk_size=25000" in (log := capsys.readouterr().out)
    assert "sv_anchor_limit=100" in log
    assert "peak_sv_anchors_per_chunk=100" in log
