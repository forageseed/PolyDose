"""Phase-block-aware panels from whatshap polyphase / flopp style long-read phasing."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from polydose._inference import ChunkInference, InferenceOptions
from polydose.hmm import compute_rho, prepare_panel_arrays
from polydose.longread_panel import (
    apply_phase_block_breaks_to_rho,
    flopp_to_phased_vcf,
    load_phase_blocks,
    phase_break_counts,
    phased_vcf_to_panel,
    read_flopp_haplotypes,
)
from polydose.panel import load_panel_matrix, load_sites

HEADER = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t"


def _write_vcf(path: Path, samples: list[str], records: list[tuple[int, list[str]]], fmt: str = "GT:PS") -> Path:
    lines = [f"chr1\t{pos}\t.\tA\tG\t.\tPASS\t.\t{fmt}\t" + "\t".join(fields) for pos, fields in records]
    path.write_text(HEADER + "\t".join(samples) + "\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return path


def _load(prefix: Path):
    sites = load_sites(f"{prefix}.sites.tsv")
    mat, names = load_panel_matrix(f"{prefix}.panel.tsv", sites)
    return sites, mat, names


def _het_pattern(ploidy: int, i: int) -> list[int]:
    """A heterozygous allele vector that differs between consecutive sites."""
    row = [0] * ploidy
    for j in range(1 + i % (ploidy - 1)):
        row[(i + 2 * j) % ploidy] = 1
    if sum(row) == ploidy:
        row[0] = 0
    return row


def _polyphase_records(ploidy: int) -> tuple[list[tuple[int, list[str]]], dict[int, list[int]]]:
    """One sample: a long block, unphased sites, a two-site noise block, a second long block."""
    records: list[tuple[int, list[str]]] = []
    phased: dict[int, list[int]] = {}
    for i in range(8):
        pos = 1000 + 400 * i
        phased[pos] = _het_pattern(ploidy, i)
        records.append((pos, ["|".join(map(str, phased[pos])) + ":1000"]))
    het = [0] * (ploidy - 2) + [1, 1]
    records.append((5000, ["/".join(map(str, het)) + ":."]))                       # unphased het
    records.append((5100, ["/".join(map(str, [0] + [1] * (ploidy - 1))) + ":."]))   # unphased het
    records.append((5200, ["/".join(["1"] * ploidy) + ":."]))                      # unphased hom alt
    records.append((5300, ["/".join(["0"] * ploidy) + ":."]))                      # unphased hom ref
    records.append((6000, ["|".join(map(str, _het_pattern(ploidy, 1))) + ":6000"]))  # noise block
    records.append((6050, ["|".join(map(str, _het_pattern(ploidy, 2))) + ":6000"]))
    for i in range(6):
        pos = 8000 + 400 * i
        phased[pos] = _het_pattern(ploidy, i + 3)
        records.append((pos, ["|".join(map(str, phased[pos])) + ":8000"]))
    return records, phased


@pytest.mark.parametrize("ploidy", [4, 6])
def test_polyphase_vcf_masks_unphased_het_and_short_blocks(tmp_path: Path, ploidy: int) -> None:
    records, phased = _polyphase_records(ploidy)
    vcf = _write_vcf(tmp_path / "p.vcf", ["S1"], records)
    stats = phased_vcf_to_panel(vcf, tmp_path / "out", keep_monomorphic=True)
    sites, mat, names = _load(tmp_path / "out")

    assert names == [f"S1_h{i}" for i in range(1, ploidy + 1)]
    by_pos = {int(p): mat[i] for i, p in enumerate(sites.pos)}
    for pos, alleles in phased.items():
        np.testing.assert_array_equal(by_pos[pos], np.array(alleles, dtype=np.float32))
    # Unphased heterozygous genotypes must never contribute a phase.
    assert np.isnan(by_pos[5000]).all() and np.isnan(by_pos[5100]).all()
    np.testing.assert_array_equal(by_pos[5200], np.ones(ploidy, dtype=np.float32))
    np.testing.assert_array_equal(by_pos[5300], np.zeros(ploidy, dtype=np.float32))
    # The two-site block is noise at the default thresholds.
    assert np.isnan(by_pos[6000]).all() and np.isnan(by_pos[6050]).all()

    meta = stats["phase_blocks"]["samples"]["S1"]
    assert meta["ploidy"] == ploidy
    assert (meta["blocks_total"], meta["blocks_kept"]) == (3, 2)
    assert meta["unphased_het_masked"] == 2
    assert meta["short_block_het_masked"] == 2
    assert meta["het_sites"] == 18 and meta["phased_het_sites_kept"] == 14
    assert meta["block_n50_bp"] == 2801

    on_disk = load_phase_blocks(tmp_path / "out.phase_blocks.json")
    assert on_disk["breaks"] == stats["phase_blocks"]["breaks"]
    (brk,) = on_disk["breaks"]
    assert (brk["pos"], brk["prev_ps"], brk["ps"]) == (8000, "1000", "8000")
    assert sites.pos[brk["site_index"]] == 8000 and sites.ids[brk["site_index"]] == brk["site_id"]
    table = (tmp_path / "out.phase_blocks.tsv").read_text(encoding="utf-8").splitlines()
    assert table[0].split("\t")[:3] == ["sample", "chrom", "ps"] and len(table) == 4
    assert [row.split("\t")[-1] for row in table[1:]] == ["PASS", "few_sites", "PASS"]


def test_default_drops_sites_without_a_known_alt_and_thresholds_are_tunable(tmp_path: Path) -> None:
    records, _ = _polyphase_records(4)
    vcf = _write_vcf(tmp_path / "p.vcf", ["S1"], records)
    phased_vcf_to_panel(vcf, tmp_path / "strict")
    sites, mat, _ = _load(tmp_path / "strict")
    assert not {5000, 5100, 5300, 6000, 6050} & set(map(int, sites.pos))
    assert not np.isnan(mat).any()

    stats = phased_vcf_to_panel(vcf, tmp_path / "loose", min_block_sites=2, min_block_bp=50)
    sites, mat, _ = _load(tmp_path / "loose")
    assert {6000, 6050} <= set(map(int, sites.pos))
    assert stats["phase_blocks"]["samples"]["S1"]["blocks_kept"] == 3
    assert len(stats["phase_blocks"]["breaks"]) == 2

    stats = phased_vcf_to_panel(vcf, tmp_path / "span", min_block_sites=1, min_block_bp=3000, keep_monomorphic=True)
    assert stats["phase_blocks"]["samples"]["S1"]["blocks_kept"] == 0
    assert [b["filter"] for b in stats["phase_blocks"]["blocks"]] == ["short_span"] * 3


def test_bar_genotype_without_ps_is_unphased_unless_trusted(tmp_path: Path) -> None:
    records = [(1000 + 300 * i, ["|".join(map(str, _het_pattern(4, i)))]) for i in range(6)]
    vcf = _write_vcf(tmp_path / "nops.vcf", ["S1"], records, fmt="GT")
    stats = phased_vcf_to_panel(vcf, tmp_path / "mask", keep_monomorphic=True)
    _, mat, _ = _load(tmp_path / "mask")
    assert np.isnan(mat).all()
    assert stats["phase_blocks"]["samples"]["S1"]["phased_without_ps_masked"] == 6

    stats = phased_vcf_to_panel(vcf, tmp_path / "chrom", missing_ps="chrom")
    _, mat, _ = _load(tmp_path / "chrom")
    assert not np.isnan(mat).any()
    assert stats["phase_blocks"]["samples"]["S1"]["blocks_kept"] == 1 and not stats["phase_blocks"]["breaks"]


def test_merged_samples_keep_independent_blocks(tmp_path: Path) -> None:
    records = []
    for i in range(12):
        a = "|".join(map(str, _het_pattern(4, i))) + (":1000" if i < 6 else ":3400")
        b = "|".join(map(str, _het_pattern(6, i + 1))) + (":1000" if i < 9 else ":4600")
        records.append((1000 + 400 * i, [a, b]))
    records.append((9000, ["0/1/1/1:.", "1/1/1/1/1/1:."]))
    records.append((9100, ["./././.:.", "0|0|0|0|1|1:4600"]))
    vcf = _write_vcf(tmp_path / "m.vcf", ["A4", "B6"], records)
    stats = phased_vcf_to_panel(vcf, tmp_path / "m", min_block_sites=3, min_block_bp=500)
    sites, mat, names = _load(tmp_path / "m")
    assert names == [f"A4_h{i}" for i in range(1, 5)] + [f"B6_h{i}" for i in range(1, 7)]
    row = mat[list(sites.pos).index(9000)]
    assert np.isnan(row[:4]).all() and (row[4:] == 1.0).all()
    row = mat[list(sites.pos).index(9100)]
    assert np.isnan(row[:4]).all() and row[4:].tolist() == [0, 0, 0, 0, 1, 1]
    breaks = {(b["sample"], b["pos"]) for b in stats["phase_blocks"]["breaks"]}
    assert breaks == {("A4", 3400), ("B6", 4600)}
    counts = phase_break_counts(sites, stats["phase_blocks"])
    assert counts.sum() == 2 and counts[list(sites.pos).index(3400)] == 1

    only_b = phased_vcf_to_panel(vcf, tmp_path / "b", samples="B6", min_block_sites=3, min_block_bp=500)
    assert only_b["haplotypes"] == 6 and list(only_b["phase_blocks"]["samples"]) == ["B6"]


def test_flopp_contig_wide_block_with_na_support_and_homozygous_rows(tmp_path: Path) -> None:
    """flopp 0.2 as run on HiFi: one block per contig, bare NA support, homozygous rows inside."""
    rows = [(1000 + 300 * i, _het_pattern(4, i)) for i in range(6)]
    rows += [(3000, [1, 1, 1, 1]), (3100, [0, 0, 0, 0])]
    rows += [(40000 + 300 * i, _het_pattern(4, i + 1)) for i in range(6)]
    lines = ["**chr1**"]
    for n, (pos, alleles) in enumerate(rows, 1):
        shown = ["-1" if (n == 2 and j == 0) else str(a) for j, a in enumerate(alleles)]
        support = ["NA" if s == "-1" else f"{s}:9" for s in shown]
        lines.append(f"{n}:{pos}\t" + "\t".join(shown) + "\t" + "\t".join(support) + "\t")
    lines.append("*****")
    flopp = tmp_path / "real.txt"
    flopp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert read_flopp_haplotypes(flopp)["chr1"][0][1][1][0] is None

    records = [(pos, ["/".join(map(str, sorted(a))) + ":."]) for pos, a in rows]
    vcf = _write_vcf(tmp_path / "geno.vcf", ["S1"], records)
    stats = phased_vcf_to_panel(vcf, tmp_path / "p", flopp_haplotypes={"S1": flopp},
                                flopp_max_gap_bp=20000, keep_monomorphic=True)
    meta = stats["phase_blocks"]
    assert meta["samples"]["S1"]["het_sites"] == 12            # homozygous rows are not heterozygous
    assert meta["samples"]["S1"]["flopp_genotype_mismatch"] == 0   # an unsupported copy is not a mismatch
    assert [(b["start_bp"], b["n_het_sites"]) for b in meta["blocks"]] == [(1000, 6), (40000, 6)]
    assert [b["pos"] for b in meta["breaks"]] == [40000]
    sites, mat, _ = _load(tmp_path / "p")
    by_pos = {int(p): mat[i] for i, p in enumerate(sites.pos)}
    assert (by_pos[3000] == 1).all() and (by_pos[3100] == 0).all()
    assert np.isnan(by_pos[1300][0]) and not np.isnan(by_pos[1300][1:]).any()


def _write_flopp(path: Path, blocks: list[list[tuple[int, list[int]]]]) -> Path:
    lines: list[str] = []
    n = 0
    for block in blocks:
        lines.append("**chr1**")
        for pos, alleles in block:
            n += 1
            support = "\t".join("0:3|1:2" for _ in alleles)
            lines.append(f"{n}:{pos}\t" + "\t".join(map(str, alleles)) + "\t" + support)
        lines.append("*****")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("ploidy", [4, 6])
def test_flopp_haplotypes_overlay_and_vcf_round_trip(tmp_path: Path, ploidy: int) -> None:
    first = [(1000 + 300 * i, _het_pattern(ploidy, i)) for i in range(7)]
    second = [(20000 + 300 * i, _het_pattern(ploidy, i + 2)) for i in range(6)]
    partial = (22000, [-1] + [1] + [0] * (ploidy - 2))
    flopp = _write_flopp(tmp_path / "hap.txt", [first, second + [partial]])
    parsed = read_flopp_haplotypes(flopp)
    assert [len(b) for b in parsed["chr1"]] == [7, 7] and parsed["chr1"][1][-1][1][0] is None

    # The genotype VCF given to flopp is unphased; one het site is absent from flopp's output.
    records = [(pos, ["/".join(map(str, sorted(a))) + ":."]) for pos, a in first + second]
    records.append((22000, ["/".join(map(str, [0] * (ploidy - 1) + [1])) + ":."]))
    records.append((23000, ["/".join(map(str, [0] * (ploidy - 1) + [1])) + ":."]))
    records.append((23100, ["/".join(["1"] * ploidy) + ":."]))
    vcf = _write_vcf(tmp_path / "geno.vcf", ["S1"], sorted(records))

    stats = phased_vcf_to_panel(vcf, tmp_path / "overlay", flopp_haplotypes={"S1": flopp}, keep_monomorphic=True)
    sites, mat, _ = _load(tmp_path / "overlay")
    by_pos = {int(p): mat[i] for i, p in enumerate(sites.pos)}
    for pos, alleles in first + second:
        np.testing.assert_array_equal(by_pos[pos], np.array(alleles, dtype=np.float32))
    assert np.isnan(by_pos[22000][0]) and by_pos[22000][1] == 1.0   # unsupported copy stays unknown
    assert np.isnan(by_pos[23000]).all()                             # het that flopp did not phase
    assert (by_pos[23100] == 1.0).all()
    meta = stats["phase_blocks"]
    assert meta["samples"]["S1"]["blocks_kept"] == 2 and meta["samples"]["S1"]["unphased_het_masked"] == 1
    assert [(b["pos"], b["ps"]) for b in meta["breaks"]] == [(20000, "20000")]

    # A flopp file with a single contig-wide block is split where no read can link the variants.
    joined = _write_flopp(tmp_path / "joined.txt", [first + second])
    assert len(phased_vcf_to_panel(vcf, tmp_path / "j0", flopp_haplotypes={"S1": joined})["phase_blocks"]["breaks"]) == 0
    split = phased_vcf_to_panel(vcf, tmp_path / "j1", flopp_haplotypes={"S1": joined}, flopp_max_gap_bp=10000)
    assert [b["pos"] for b in split["phase_blocks"]["breaks"]] == [20000]

    converted = tmp_path / "flopp.phased.vcf"
    conv = flopp_to_phased_vcf(flopp, vcf, converted)
    assert conv == {"records": len(records), "phased": 13, "incomplete": 1}
    phased_vcf_to_panel(converted, tmp_path / "via_vcf", keep_monomorphic=True)
    _, mat_vcf, _ = _load(tmp_path / "via_vcf")
    keep = sites.pos != 22000   # the incomplete site falls back to its unphased genotype in a VCF
    np.testing.assert_array_equal(np.isnan(mat_vcf[keep]), np.isnan(mat[keep]))
    np.testing.assert_array_equal(np.nan_to_num(mat_vcf[keep], nan=-1), np.nan_to_num(mat[keep], nan=-1))


def _simulate_block_panel(tmp_path: Path, seed: int, n_samples: int = 3, ploidy: int = 4,
                          n_sites: int = 600, block: int = 40):
    """True haplotypes of `n_samples` polyploids, written with labels re-drawn in every phase block."""
    rng = np.random.default_rng(seed)
    truth = (rng.random((n_sites, n_samples * ploidy)) < 0.3).astype(int)
    pos = 1000 + 100 * np.arange(n_sites)
    starts = [
        sorted({0, *rng.choice(np.arange(10, n_sites - 10), size=n_sites // block, replace=False).tolist()})
        for _ in range(n_samples)
    ]
    perms: dict[tuple[int, int], np.ndarray] = {}
    records = []
    for t in range(n_sites):
        fields = []
        for s in range(n_samples):
            b = max(x for x in starts[s] if x <= t)
            order = perms.setdefault((s, b), rng.permutation(ploidy))
            alleles = truth[t, s * ploidy:(s + 1) * ploidy][order]
            phased = 0 < alleles.sum() < ploidy
            fields.append(("|" if phased else "/").join(map(str, alleles)) + (f":{pos[b]}" if phased else ":."))
        records.append((int(pos[t]), fields))
    vcf = _write_vcf(tmp_path / f"sim{seed}.vcf", [f"S{i}" for i in range(n_samples)], records)
    stats = phased_vcf_to_panel(vcf, tmp_path / f"sim{seed}", keep_monomorphic=True, min_block_sites=1, min_block_bp=0)
    return rng, truth, stats


def test_break_aware_rho_beats_ignoring_label_swaps(tmp_path: Path) -> None:
    ploidy = 4
    inference = ChunkInference(InferenceOptions(engine="python"), ploidy, 0.01, 0.05)
    accuracy = {"base": [], "break": []}
    error = {"base": [], "break": []}
    for seed in range(3):
        rng, truth, stats = _simulate_block_panel(tmp_path, seed)
        sites, mat, _ = _load(tmp_path / f"sim{seed}")
        _, xs = prepare_panel_arrays(None, mat)
        # The target carries two haplotypes of S0 and one each of S1 and S2, with no recombination.
        dosage = truth[:, [0, 1, ploidy + 2, 2 * ploidy + 3]].sum(1)
        depth = rng.poisson(2.0, len(sites)).astype(np.float32)
        alt = rng.binomial(depth.astype(int), np.clip(dosage / ploidy, 0.01, 0.99)).astype(np.float32)
        base = compute_rho(sites.pos)
        aware = apply_phase_block_breaks_to_rho(sites, base, stats["phase_blocks"])
        breaks = phase_break_counts(sites, stats["phase_blocks"]) > 0
        assert breaks.sum() >= 30
        assert (aware[breaks] > base[breaks] + 0.05).all() and (aware[~breaks] == base[~breaks]).all()
        assert aware[0] == base[0] and aware.dtype == np.float32
        for name, rho in (("base", base), ("break", aware)):
            post = inference.call_sites(alt[:, None], depth[:, None], xs, rho)[:, :, 0]
            accuracy[name].append(float((post.argmax(1) == dosage).mean()))
            error[name].append(float(np.abs(post @ np.arange(ploidy + 1) - dosage).mean()))
    assert np.mean(accuracy["break"]) > np.mean(accuracy["base"]) + 0.01
    assert np.mean(error["break"]) < np.mean(error["base"]) - 0.005


def test_break_rho_maps_by_position_and_accepts_the_json_path(tmp_path: Path) -> None:
    records, _ = _polyphase_records(4)
    vcf = _write_vcf(tmp_path / "p.vcf", ["S1"], records)
    stats = phased_vcf_to_panel(vcf, tmp_path / "out", keep_monomorphic=True)
    sites = load_sites(tmp_path / "out.sites.tsv")
    base = compute_rho(sites.pos)
    aware = apply_phase_block_breaks_to_rho(sites, base, tmp_path / "out.phase_blocks.json", break_rho=0.25)
    hit = np.flatnonzero(aware != base)
    assert [int(sites.pos[i]) for i in hit] == [8000]
    np.testing.assert_array_equal(apply_phase_block_breaks_to_rho(sites, base, stats["phase_blocks"], 0.0), base)

    # A target site list that lacks the break site itself still gets the boost at the next site.
    subset = tmp_path / "subset.sites.tsv"
    subset.write_text("".join(f"chr1\t{p}\tA\tG\n" for p in (1000, 2600, 8400, 9200)), encoding="utf-8")
    sub = load_sites(subset)
    moved = apply_phase_block_breaks_to_rho(sub, compute_rho(sub.pos), stats["phase_blocks"])
    assert [int(sub.pos[i]) for i in np.flatnonzero(moved != compute_rho(sub.pos))] == [8400]
    with pytest.raises(ValueError):
        apply_phase_block_breaks_to_rho(sites, base[:-1], stats["phase_blocks"])
    with pytest.raises(ValueError):
        apply_phase_block_breaks_to_rho(sites, base, stats["phase_blocks"], break_rho=1.5)


def test_hexaploid_panel_runs_through_chunk_inference(tmp_path: Path) -> None:
    ploidy = 6
    rng, truth, stats = _simulate_block_panel(tmp_path, 11, n_samples=1, ploidy=ploidy, n_sites=160, block=40)
    sites, mat, names = _load(tmp_path / "sim11")
    assert mat.shape == (160, ploidy) and len(names) == ploidy
    _, xs = prepare_panel_arrays(None, mat)
    dosage = truth.sum(1)   # the panel sample itself: the dosage does not depend on the copy labels
    depth = rng.poisson(6.0, len(sites)).astype(np.float32)
    alt = rng.binomial(depth.astype(int), np.clip(dosage / ploidy, 0.01, 0.99)).astype(np.float32)
    rho = apply_phase_block_breaks_to_rho(sites, compute_rho(sites.pos), stats["phase_blocks"])
    post = ChunkInference(InferenceOptions(engine="python"), ploidy, 0.01, 0.05).call_sites(
        alt[:, None], depth[:, None], xs, rho
    )[:, :, 0]
    assert post.shape == (160, ploidy + 1)
    np.testing.assert_allclose(post.sum(1), 1.0, atol=1e-4)
    assert (post.argmax(1) == dosage).mean() > 0.9
    assert json.loads((tmp_path / "sim11.phase_blocks.json").read_text(encoding="utf-8"))["version"] == 1
