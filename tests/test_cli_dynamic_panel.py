"""Exercise the opt-in dynamic panel through the public CLI."""
from __future__ import annotations

from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from polydose import cli, cohort


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "tiny_tetraploid"


@pytest.fixture
def cached(tmp_path):
    sites, reference, panel, learned, sheet = (
        tmp_path / name for name in ("sites.tsv", "ref.fa", "panel.tsv", "learned.q.tsv", "samples.tsv")
    )
    coords = [(chrom, pos) for chrom in ("chr2", "chr1") for pos in range(20, 100, 10)]
    sites.write_text("".join(f"{chrom}\t{pos}\tA\tC\n" for chrom, pos in coords), encoding="ascii")
    reference.write_text("".join(f">{chrom}\n{'A' * 110}\n" for chrom in ("chr2", "chr1")), encoding="ascii")
    rows = [(f"{chrom}_{pos}", [0, 1, i % 2, (i // 3) % 2]) for i, (chrom, pos) in enumerate(coords)]
    panel.write_text("snp\th1\th2\th3\th4\n" + "".join(
        f"{sid}\t" + "\t".join(map(str, alleles)) + "\n" for sid, alleles in rows
    ), encoding="ascii")
    learned.write_text("snp\th1\th2\th3\th4\tfree1\tfree2\n" + "".join(
        f"{sid}\t" + "\t".join(map(str, [*alleles, 0.15 + i % 3 / 4, 0.9 - i % 4 / 5])) + "\n"
        for i, (sid, alleles) in enumerate(rows)
    ), encoding="ascii")
    sheet.write_text("sample\nzeta\nalpha\n", encoding="ascii")
    cache = tmp_path / "cache"
    cache.mkdir()
    for j, name in enumerate(("zeta", "alpha", "donor")):
        alt = np.array([(i + j) % 5 for i in range(len(coords))], dtype=np.uint32)
        ref = 7 - alt
        ref[3], alt[3] = 64, 16
        np.savez(cache / f"{name}.counts.npz", ref=ref, alt=alt)
        (cache / f"{name}.done").write_text(f"sites={len(coords)}\n", encoding="ascii")
    np.savez(cache / "zeta.obs.npz", frag=[10, 10, 20, 20], site=[0, 1, 8, 9], allele=[0, 1, 1, 0],
             qual=[20, 40, 30, 25])
    training, donors = tmp_path / "training.txt", tmp_path / "donors.txt"
    training.write_text("training-a\ndonor\n", encoding="ascii")
    donors.write_text("donor\nzeta\nalpha\n", encoding="ascii")
    args = [
        "call", "--sites", str(sites), "--ref", str(reference), "--samplesheet", str(sheet),
        "--cache-dir", str(cache), "--panel", str(panel), "--threads", "1",
        "--chunk-size", "5", "--overlap", "1", "--hmm-engine", "python",
    ]
    return args, cache, learned, training, donors, coords


def _read_vcf(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    header = next(line for line in lines if line.startswith("#CHROM")).split("\t")
    return lines, header[9:], [line.split("\t") for line in lines if not line.startswith("#")]


def _assert_calls(path, coords, cache, samples):
    _, names, rows = _read_vcf(path)
    assert names == samples
    assert [(r[0], int(r[1])) for r in rows] == coords
    assert all(r[8] == "GT:DS:GP:MP:AD:DP" for r in rows)
    for j, name in enumerate(names):
        with np.load(cache / f"{name}.counts.npz") as counts:
            expected = list(zip(counts["ref"], counts["alt"]))
        for row, (ref, alt) in zip(rows, expected):
            gt, ds, gp, mp, ad, dp = row[9 + j].split(":")
            assert len(gt.split("/")) == 4
            assert 0 <= float(ds) <= 4 and 0 <= float(mp) <= 1
            assert len(gp.split(",")) == 5 and sum(map(float, gp.split(","))) == pytest.approx(1, abs=0.001)
            assert ad == f"{ref},{alt}" and int(dp) == int(ref) + int(alt)
    return rows


@pytest.mark.parametrize("base", ["assembly", "frozen", "learned-only"])
def test_call_dynamic_base_options_and_audit(tmp_path, cached, base):
    args, cache, learned, training, donors, coords = cached
    if base != "assembly":
        args = [*args, "--panel-base-q", str(learned), "--panel-base-source-list", str(training),
                "--panel-donor-list", str(donors), "--max-panel-haps", "5", "--reserve-base-haps", "3"]
    if base == "learned-only":
        index = args.index("--panel")
        del args[index:index + 2]
    out, meta, summary, log = (tmp_path / name for name in ("result.vcf", "run.json", "run.txt", "run.log"))
    cli.main([*args, "--iterative-panel", "--out", str(out), "--summary-json", str(meta),
              "--summary-txt", str(summary), "--log-file", str(log)])
    _assert_calls(out, coords, cache, ["zeta", "alpha"])
    result = json.loads(meta.read_text(encoding="utf-8"))["dynamic_panel"]
    assert result["learned_base"] == (base != "assembly")
    assert result["base_sources_declared"] == (base != "assembly")
    assert result["base_sources"] == (0 if base == "assembly" else 2)
    assert result["donors"] == (2 if base == "assembly" else 3)
    assert result["max_panel_haps"] == (16 if base == "assembly" else 5)
    assert result["reserve_base_haps"] == (0 if base == "assembly" else 3)
    assert [r["round"] for r in result["rounds"]] == [1, 2]
    assert result["rounds"][0]["candidate_haps_min"] == (4 if base == "assembly" else 6)
    for round_ in result["rounds"]:
        assert round_["leakage"] == 0
        assert round_["audited_target_windows"] == 8
        assert round_["audited_columns"] > 0 and 0 <= round_["uncovered_fraction"] <= 1
        assert round_["target_cells"] == len(coords) * 2
    if base != "assembly":
        assert result["rounds"][-1]["audited_columns"] == 5 * 8
    assert "0 LOO leaks" in summary.read_text(encoding="utf-8")
    assert "leakage=0" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("suffix", [".vcf", ".vcf.gz"])
def test_dynamic_call_qc_preserves_ad_and_dosage(tmp_path, cached, suffix):
    args, cache, _, _, _, coords = cached
    raw, annotated = tmp_path / "raw.vcf", tmp_path / f"qc{suffix}"
    qc_dir = tmp_path / "qc-reports"
    cli.main([*args, "--iterative-panel", "--out", str(raw)])
    cli.main([*args, "--iterative-panel", "--cohort-qc", "--out", str(annotated), "--qc-summary-dir", str(qc_dir)])
    before = _read_vcf(raw)[2]
    after = _assert_calls(annotated, coords, cache, ["zeta", "alpha"])
    assert [row[8:] for row in before] == [row[8:] for row in after]
    assert all("DR2=" in row[7] and "NORM_DP=" in row[7] for row in after)
    assert "CollapsedRepeat" in after[3][6].split(";")
    assert any(line.startswith("##FILTER=") for line in _read_vcf(annotated)[0])
    assert (qc_dir / "qc_summary.tsv").is_file() and (qc_dir / "qc_summary.txt").is_file()


def _tiny_args():
    return [
        "--sites", str(EXAMPLE / "sites.tsv"), "--ref", str(EXAMPLE / "ref.fa"),
        "--samplesheet", str(EXAMPLE / "samples.tsv"), "--panel", str(EXAMPLE / "panel.tsv"),
        "--threads", "2",
    ]


def test_run_dynamic_panel_with_bundled_fastq(tmp_path):
    work, out, summary = tmp_path / "work", tmp_path / "run.vcf", tmp_path / "run.json"
    cli.main(["run", *_tiny_args(), "--work-dir", str(work), "--jobs", "1", "--kwin-threads", "1",
              "--dynamic-panel", "--max-panel-haps", "6", "--reserve-base-haps", "3", "--out", str(out),
              "--summary-json", str(summary)])
    coords = [(c, int(p)) for c, p, *_ in (line.split() for line in (EXAMPLE / "sites.tsv").read_text().splitlines())]
    samples = [f"sample_{i:02}" for i in range(1, 5)]
    _assert_calls(out, coords, work / "cache", samples)
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert result["fragment_samples"] == 4
    assert result["dynamic_panel"]["rounds"][-1]["audited_target_windows"] == 8
    assert result["dynamic_panel"]["rounds"][-1]["leakage"] == 0
    assert all((work / "cache" / f"{name}.obs.npz").is_file() for name in samples)


def test_default_run_and_call_use_original_path(tmp_path, monkeypatch):
    def unexpected(*unused, **kwargs):
        pytest.fail("A default command entered the dynamic adapter")

    monkeypatch.setattr(cli, "call_dynamic_cohort", unexpected)
    work, run_out, call_out = tmp_path / "work", tmp_path / "run.vcf", tmp_path / "call.vcf"
    cli.main(["run", *_tiny_args(), "--work-dir", str(work), "--jobs", "1", "--kwin-threads", "1",
              "--out", str(run_out)])
    cli.main(["call", *_tiny_args(), "--cache-dir", str(work / "cache"), "--out", str(call_out)])
    assert run_out.read_bytes() == call_out.read_bytes()


def test_dynamic_one_pass_does_not_load_donors(tmp_path, cached):
    args, _, _, _, donors, _ = cached
    args = [*args, "--site-only"]
    donors.write_text("uncached-donor\n", encoding="ascii")
    fixed, dynamic = tmp_path / "fixed.vcf", tmp_path / "dynamic.vcf"
    cli.main([*args, "--out", str(fixed)])
    cli.main([*args, "--iterative-panel", "--panel-iterations", "1", "--panel-donor-list", str(donors),
              "--out", str(dynamic)])
    assert fixed.read_bytes() == dynamic.read_bytes()


def test_training_overlap_is_rejected_before_cache_setup(tmp_path, cached, monkeypatch):
    args, _, learned, training, _, _ = cached
    training.write_text("training-a\nzeta\n", encoding="ascii")
    monkeypatch.setattr(cli, "prepare_sample_caches", lambda *a, **k: pytest.fail("Scanned an invalid request"))
    out = tmp_path / "rejected.vcf"
    with pytest.raises(SystemExit, match="overlap the target samples: zeta"):
        cli.main([*args, "--iterative-panel", "--panel-base-q", str(learned),
                  "--panel-base-source-list", str(training), "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("flags, message", [
    (["--resume"], "support --resume"),
    (["--sv-sites", "sv.tsv"], "support --sv-sites"),
    (["--sv-panel", "carriers.tsv"], "support --sv-panel"),
    (["--sv-em", "all"], "support --sv-em"),
    (["--q", "learned.tsv"], "Use --panel-base-q"),
    (["--base-qualities"], "support --base-qualities"),
    (["--soft-depth"], "support --soft-depth"),
    (["--genetic-map", "map.tsv"], "support --genetic-map"),
    (["--local-lam"], "support --local-lam"),
    (["--alpha-ibd", "0.15"], "support --alpha-ibd"),
    (["--estimate-alpha-ibd"], "support --estimate-alpha-ibd"),
    (["--estimate-emission"], "support --estimate-emission"),
    (["--estimate-copy-mismatch"], "support --estimate-copy-mismatch"),
    (["--panel-iterations", "0"], "--panel-iterations"),
    (["--max-panel-haps", "0"], "--max-panel-haps"),
    (["--max-panel-haps", "3", "--reserve-base-haps", "4"], "--reserve-base-haps"),
    (["--panel-anchor-stride", "0"], "anchor stride"),
    (["--panel-dense-anchor-stride", "0"], "dense_anchor_stride"),
])
def test_dynamic_call_rejects_unsupported_inputs(tmp_path, cached, monkeypatch, flags, message):
    args, *_ = cached
    monkeypatch.setattr(cli, "prepare_sample_caches", lambda *a, **k: pytest.fail("Scanned an invalid request"))
    out = tmp_path / "rejected.vcf"
    with pytest.raises(SystemExit, match=message):
        cli.main([*args, "--iterative-panel", *flags, "--out", str(out)])
    assert not out.exists()


@pytest.mark.parametrize("flag", ["augment", "relearn", "denovo", "resume"])
def test_dynamic_run_rejects_joint_training(tmp_path, flag, monkeypatch):
    monkeypatch.setattr(cli, "prepare_sample_caches", lambda *a, **k: pytest.fail("Scanned an invalid request"))
    work, out = tmp_path / "work", tmp_path / "out.vcf"
    opts = ["--resume-em"] if flag == "resume" else ["--em-mode", flag]
    with pytest.raises(SystemExit, match="cannot run or resume joint EM"):
        cli.main(["run", *_tiny_args(), "--dynamic-panel", *opts, "--work-dir", str(work), "--out", str(out)])
    assert not work.exists() and not out.exists()


def test_learned_columns_must_match_frozen_base(tmp_path, cached):
    args, _, learned, training, _, _ = cached
    text = learned.read_text(encoding="ascii").replace("h1\th2\th3\th4", "h2\th1\th3\th4")
    learned.write_text(text, encoding="ascii")
    with pytest.raises(SystemExit, match="same order"):
        cli.main([*args, "--iterative-panel", "--panel-base-q", str(learned), "--panel-base-source-list",
                  str(training), "--out", str(tmp_path / "invalid.vcf")])


@pytest.mark.parametrize("indirect", [False, True])
def test_dynamic_route_rejects_audited_leakage_before_replacing_vcf(tmp_path, cached, monkeypatch, indirect):
    args, *_ = cached
    actual = cohort.iterative_dynamic_call

    def contaminated(*args, **kwargs):
        chunk = next(actual(*args, **kwargs))
        final = chunk.rounds[-1]
        audit = final.selections[0]
        target = audit.target_sample_id
        if indirect:
            audit = replace(audit, sources=(frozenset({target}), *audit.sources[1:]))
        else:
            audit = replace(audit, owners=(target, *audit.owners[1:]))
        yield replace(chunk, rounds=(*chunk.rounds[:-1], replace(final, selections=(audit, *final.selections[1:]))))

    monkeypatch.setattr(cohort, "iterative_dynamic_call", contaminated)
    out = tmp_path / "prior.vcf"
    out.write_bytes(b"prior output")
    with pytest.raises(AssertionError, match="Target-derived haplotype"):
        cli.main([*args, "--iterative-panel", "--out", str(out)])
    assert out.read_bytes() == b"prior output"
