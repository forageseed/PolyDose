"""Tests for multi-chromosome Rust `kwin` indexing, decoy filtering, and paired-end FASTQ counting."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np

from polydose.kwin_runner import build_decoy_cache, find_kwin_binary, scan_sample_fastq
from polydose.panel import load_sites

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _rand_seq(rng: np.random.Generator, length: int) -> str:
    bases = np.array(["A", "C", "G", "T"])
    return "".join(bases[rng.integers(0, 4, size=length)])


def _alt_base(ref: str) -> str:
    return {"A": "G", "C": "T", "G": "A", "T": "C"}[ref]


def _write_fq_gz(path: Path, records: list[tuple[str, str]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as fh:
        for name, seq in records:
            qual = "I" * len(seq)
            fh.write(f"@{name}\n{seq}\n+\n{qual}\n")


def test_kwin_multichrom_and_decoy(tmp_path: Path) -> None:
    # Ensure binary exists (built via cargo build --release)
    kwin_bin = find_kwin_binary()
    assert kwin_bin.is_file()

    rng = np.random.default_rng(42)
    chr1 = _rand_seq(rng, 2200)
    chr2 = _rand_seq(rng, 2200)
    ref_seqs = {"chr1": chr1, "chr2": chr2}

    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(f">chr1\n{chr1}\n>chr2\n{chr2}\n", encoding="utf-8")

    # Sites across both chromosomes: avoid ends and keep one region (chr1:1600..1900) duplicated in decoy
    pos1 = [300, 340, 800, 840, 1750]
    pos2 = [400, 440, 1200, 1240]
    sites_tsv = tmp_path / "sites.tsv"
    site_rows = []
    for p in pos1:
        r = chr1[p - 1]
        site_rows.append(("chr1", p, r, _alt_base(r)))
    for p in pos2:
        r = chr2[p - 1]
        site_rows.append(("chr2", p, r, _alt_base(r)))
    sites_tsv.write_text(
        "".join(f"{c}\t{p}\t{r}\t{a}\n" for c, p, r, a in site_rows),
        encoding="utf-8",
    )
    sites = load_sites(sites_tsv)
    assert len(sites) == 9
    assert sites.chroms == ["chr1", "chr2"]

    # Panel with 4 haplotypes: h1 carries ALT on chr1:300,340; h2 carries ALT on chr2:400,440
    panel_tsv = tmp_path / "panel.tsv"
    lines = ["snp\th1\th2\th3\th4"]
    for c, p, _, _ in site_rows:
        sid = f"{c}_{p}"
        if c == "chr1" and p in (300, 340):
            vals = ["1.0", "0.0", "0.0", "0.0"]
        elif c == "chr2" and p in (400, 440):
            vals = ["0.0", "1.0", "0.0", "0.0"]
        else:
            vals = ["0.0", "0.0", "0.0", "0.0"]
        lines.append(sid + "\t" + "\t".join(vals))
    panel_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Paralogous sequence carries the fixed paralog base at chr1:1750, and decoy FASTA exposes it
    # on a non-homologous contig (`chrUn_paralog`). Decoy filtering removes those k-mers so paralog reads
    # cannot place at chr1:1750.
    c1_para = list(chr1)
    c1_para[1749] = _alt_base(c1_para[1749])
    c1_para_s = "".join(c1_para)
    paralog_seq = _rand_seq(rng, 200) + c1_para_s[1600:1900] + _rand_seq(rng, 200)
    decoy_fa = tmp_path / "decoy.fa"
    decoy_fa.write_text(
        f">chr1_hap1\n{chr1}\n>chr2_hap1\n{chr2}\n>chrUn_paralog\n{paralog_seq}\n",
        encoding="utf-8",
    )
    decoy_bin = build_decoy_cache(
        ref_fa=ref_fa,
        sites_tsv=sites_tsv,
        decoy_fastas=[decoy_fa],
        cache_path=tmp_path / "decoy.bin",
        panel_tsv=panel_tsv,
        threads=2,
    )
    assert decoy_bin.is_file()

    # Build haplotype sequences carrying ALT at chr1:300,340 (hap1) and chr2:400,440 (hap2)
    c1_alt = list(chr1)
    for p in (300, 340):
        c1_alt[p - 1] = _alt_base(c1_alt[p - 1])
    c1_alt_s = "".join(c1_alt)

    c2_alt = list(chr2)
    for p in (400, 440):
        c2_alt[p - 1] = _alt_base(c2_alt[p - 1])
    c2_alt_s = "".join(c2_alt)

    r1_recs: list[tuple[str, str]] = []
    r2_recs: list[tuple[str, str]] = []

    # Paired-end read spanning chr1:300 and chr1:340 (ALT on both)
    r1_recs.append(("frag_c1_alt/1", c1_alt_s[260:380]))
    r2_recs.append(("frag_c1_alt/2", _revcomp(c1_alt_s[270:390])))

    # Paired-end read spanning chr1:800 and chr1:840 (REF on both)
    r1_recs.append(("frag_c1_ref/1", chr1[760:880]))
    r2_recs.append(("frag_c1_ref/2", _revcomp(chr1[770:890])))

    # Paired-end read spanning chr2:400 and chr2:440 (ALT on both)
    r1_recs.append(("frag_c2_alt/1", c2_alt_s[360:480]))
    r2_recs.append(("frag_c2_alt/2", _revcomp(c2_alt_s[370:490])))

    # Paired-end read on chr2:1200,1240 (REF)
    r1_recs.append(("frag_c2_ref/1", chr2[1160:1280]))
    r2_recs.append(("frag_c2_ref/2", _revcomp(chr2[1170:1290])))

    # Paralog read from chrUn_paralog (should be dropped by decoy filter!)
    r1_recs.append(("frag_para/1", c1_para_s[1700:1820]))
    r2_recs.append(("frag_para/2", _revcomp(c1_para_s[1710:1830])))

    fq1 = tmp_path / "s1_R1.fq.gz"
    fq2 = tmp_path / "s1_R2.fq.gz"
    _write_fq_gz(fq1, r1_recs)
    _write_fq_gz(fq2, r2_recs)

    counts_npz, obs_npz = scan_sample_fastq(
        sample="s1",
        fq_paths=[fq1, fq2],
        ref_fa=ref_fa,
        sites=sites,
        cache_dir=tmp_path / "cache",
        panel_tsv=panel_tsv,
        decoy_cache=decoy_bin,
        kwin_threads=2,
        keep_obs=True,
    )
    assert obs_npz is not None and counts_npz.is_file() and obs_npz.is_file()

    with np.load(counts_npz) as c:
        ref_c = c["ref"]
        alt_c = c["alt"]

    # Sites order: chr1(300,340,800,840,1750), chr2(400,440,1200,1240)
    # Mate pairs count ONCE per site!
    assert list(ref_c) == [0, 0, 1, 1, 0, 0, 0, 1, 1]
    assert list(alt_c) == [1, 1, 0, 0, 0, 1, 1, 0, 0]

    with np.load(obs_npz) as o:
        frag = o["frag"]
        site_i = o["site"]
        allele = o["allele"]

    assert len(frag) == 8
    # Expect 4 fragments x 2 sites each, spanning both chr1 (indices 0..3) and chr2 (indices 5..8)
    unique_frags, counts = np.unique(frag, return_counts=True)
    assert len(unique_frags) == 4
    assert all(cnt == 2 for cnt in counts)
    assert set(site_i.tolist()) == {0, 1, 2, 3, 5, 6, 7, 8}
    for si, al in zip(site_i, allele):
        if si in (0, 1, 5, 6):
            assert al == 1
        else:
            assert al == 0


def test_kwin_extends_unambiguous_anchors_without_replacing_near_mate(tmp_path: Path) -> None:
    rng = np.random.default_rng(367)
    chromosome = _rand_seq(rng, 1500)
    starts = (200, 860)
    target_offset = 105
    clean, other = (chromosome[start : start + 150] for start in starts)

    def divergent(read: str, alt: bool = True) -> str:
        bases = list(read)
        # Private variants break every 25-mer near the target. Only the prefix
        # of the read supplies the two disjoint anchors on the correct diagonal.
        for offset in (84, 106, 128):
            bases[offset] = _alt_base(bases[offset])
        if alt:
            bases[target_offset] = _alt_base(bases[target_offset])
        return "".join(bases)

    extended = divergent(clean)
    conflicting = divergent(clean, alt=False)
    bad_bridge = list(extended)
    for offset in (79, 80, 81):
        bad_bridge[offset] = _alt_base(bad_bridge[offset])
    competing = divergent(other)
    # The private variants in this tail allow it to carry unique chr2 anchors
    # even though it was generated from a different chr1 locus.
    suffix_start = 250
    chr2 = (
        _rand_seq(rng, suffix_start)
        + competing[115:]
        + _rand_seq(rng, 515)
    )
    ref_fa = tmp_path / "ref.fa"
    ref_fa.write_text(f">chr1\n{chromosome}\n>chr2\n{chr2}\n", encoding="ascii")
    site_rows = [
        ("chr1", begin + target_offset + 1, chromosome[begin + target_offset])
        for begin in starts
    ] + [("chr2", 390, chr2[389])]
    sites_tsv = tmp_path / "sites.tsv"
    sites_tsv.write_text(
        "".join(f"{chrom}\t{pos}\t{ref}\t{_alt_base(ref)}\n" for chrom, pos, ref in site_rows),
        encoding="ascii",
    )
    reads = tmp_path / "reads.fq.gz"
    _write_fq_gz(
        reads,
        [
            ("extended/1", extended),
            ("extended/2", _revcomp(extended)),
            ("near-priority/1", extended),
            ("near-priority/2", _revcomp(clean)),
            ("contradictory/1", extended),
            ("contradictory/2", _revcomp(conflicting)),
            ("bridge-mismatches", "".join(bad_bridge)),
            ("only-overlapping-anchors", extended[40:]),
            ("different-diagonal", competing),
        ],
    )
    counts, observations = scan_sample_fastq(
        sample="test",
        fq_paths=[reads],
        ref_fa=ref_fa,
        sites=load_sites(sites_tsv),
        cache_dir=tmp_path / "cache",
        kwin_threads=2,
    )
    with np.load(counts) as result:
        np.testing.assert_array_equal(result["ref"], [1, 0, 0])
        np.testing.assert_array_equal(result["alt"], [1, 0, 0])
    assert observations is not None
    with np.load(observations) as result:
        assert len(np.unique(result["frag"])) == 2
        np.testing.assert_array_equal(result["site"], [0, 0])
        np.testing.assert_array_equal(np.sort(result["allele"]), [0, 1])
