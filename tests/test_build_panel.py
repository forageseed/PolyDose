"""Assembly panel projection and breakpoint windows without a minimap2 dependency."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from polydose import build_panel
from polydose.panel import load_panel_matrix, load_sites
from polydose.sv import load_sv_panel, load_sv_sites


def _different(base: str, n: int = 0) -> str:
    return "ACGT".replace(base, "")[n]


def _paf(
    ref: str, *, snps=(), deletions=(), insertions=(), start=0, end=None, strand="+",
    chrom="chr1", name="query", mapq=60, primary="P", long=False,
) -> str:
    """Describe a chosen synthetic alignment in target order."""
    end = len(ref) if end is None else end
    events = sorted(
        [(p, p + 1, "*" + ref[p].lower() + alt.lower(), 1) for p, alt in snps]
        + [(lo, hi, "-" + ref[lo:hi].lower(), 0) for lo, hi in deletions]
        + [(p, p, "+" + text.lower(), len(text)) for p, text in insertions]
    )
    cs = []
    offset = start
    matches = query = block = 0
    for lo, hi, token, query_bases in [*events, (end, end, "", 0)]:
        assert start <= offset <= lo <= hi <= end
        delta = lo - offset
        if delta:
            cs.append("=" + ref[offset:lo] if long else ":" + str(delta))
        cs.append(token)
        matches += delta
        query += delta + query_bases
        block += delta + max(hi - lo, query_bases)
        offset = hi
    fields = (
        name, query + 9, 3, query + 3, strand, chrom, len(ref), start, end,
        matches, block, mapq, "tp:A:" + primary, "cs:Z:" + "".join(cs),
    )
    return "\t".join(map(str, fields)) + "\n"


def _write_pafs(work: Path, records: dict[str, str]) -> dict[str, Path]:
    paths = {}
    for name, values in records.items():
        path = work / f"{name}.paf"
        path.write_text(values, encoding="ascii")
        paths[name] = path
    return paths


def _reference(tmp_path: Path) -> tuple[Path, str]:
    ref = "".join(np.random.default_rng(2322).choice(list("ACGT"), size=650))
    fa = tmp_path / "reference.fa.gz"
    with gzip.open(fa, "wt", encoding="ascii") as fh:
        fh.write(">chr1 metadata\n" + "\n".join(ref[i:i + 37] for i in range(0, len(ref), 37)) + "\n")
    return fa, ref


def test_four_haplotype_projection_and_missing_evidence(tmp_path: Path) -> None:
    fa, ref = _reference(tmp_path)
    alleles = {p: _different(ref[p]) for p in (32, 115, 180, 225, 330, 400)}
    pafs = _write_pafs(tmp_path, {
        "one": _paf(ref) + _paf(ref, snps=[(80, _different(ref[80]))], primary="S"),
        "two": _paf(ref, snps=list(alleles.items())),
        "three": (
            _paf(ref, snps=[(115, alleles[115]), (180, _different(ref[180], 1)),
                            (330, alleles[330]), (400, "N")], start=100, end=430, strand="-", long=True)
            + _paf(ref, start=285, end=385, name="overlap")
        ),
        "four": (
            _paf(ref, deletions=[(190, 265)])
            + _paf(ref, snps=[(53, _different(ref[53]))], mapq=2, name="low-mapq")
            + _paf(ref, snps=[(60, _different(ref[60]))], start=50, end=75, name="short")
        ),
    })
    result = build_panel.build_panel_from_pafs(fa, pafs, tmp_path / "panel", min_aln_len=95, include_sv=False)
    sites = load_sites(result["sites_path"])
    values, names = load_panel_matrix(result["panel_path"], sites)
    assert names == list(pafs)
    assert sites.pos.tolist() == [33, 116, 226, 331, 401]
    assert sites.alt == [alleles[i - 1] for i in sites.pos]
    np.testing.assert_array_equal(
        values,
        [[0, 1, np.nan, 0], [0, 1, 1, 0], [0, 1, 0, np.nan],
         [0, 1, np.nan, 0], [0, 1, np.nan, 0]],
    )
    assert result["snp_multiallelic_dropped"] == 1
    assert result["snp_na_cells"] == 4
    assert result["alignments_kept"] == 5
    assert result["sv_panel_path"] is None and not (tmp_path / "panel.sv_panel.tsv").exists()

    region = build_panel.build_panel_from_pafs(
        fa, pafs, tmp_path / "region", min_aln_len=95, include_sv=False, region="chr1:116-331",
    )
    assert load_sites(region["sites_path"]).pos.tolist() == [116, 226, 331]


def test_del_and_reverse_strand_ins_breakpoints_roundtrip(tmp_path: Path) -> None:
    fa, ref = _reference(tmp_path)
    inserted = ("ACTGCGTTTACCGGA" * 5)[:63]
    dpos, dend, ipos = 145, 205, 380
    pafs = _write_pafs(tmp_path, {
        "h1": _paf(ref),
        "h2": _paf(ref, snps=[(80, _different(ref[80]))], deletions=[(dpos, dend)]),
        "h3": _paf(ref, insertions=[(ipos, inserted)], strand="-", long=True),
        "h4": _paf(ref, insertions=[(ipos, "ACGT" * 3)], start=210, end=570),
    })
    result = build_panel.build_panel_from_pafs(fa, pafs, tmp_path / "mixed", min_aln_len=100)
    sites = load_sites(result["sites_path"])
    _, names = load_panel_matrix(result["panel_path"], sites)
    variants = load_sv_sites(result["sv_sites_path"], fa)
    assert variants == load_sv_sites(result["sv_sites_path"], None)
    values = load_sv_panel(result["sv_panel_path"], variants, names)
    np.testing.assert_array_equal(values, [[0, 1, 0, np.nan], [0, 0, 1, np.nan]])
    deletion, insertion = variants
    assert (deletion.pos, deletion.end, deletion.svtype, deletion.svlen) == (dpos, dend, "DEL", dpos - dend)
    assert (insertion.pos, insertion.end, insertion.svtype, insertion.svlen) == (ipos, ipos, "INS", len(inserted))
    assert (deletion.ref, insertion.ref) == (ref[dpos - 1], ref[ipos - 1])
    assert deletion.ref_left == ref[dpos - 15:dpos + 15]
    assert deletion.ref_right == ref[dend - 15:dend + 15]
    assert deletion.alt_junction == ref[dpos - 15:dpos] + ref[dend:dend + 15]
    assert insertion.ref_left == insertion.ref_right == ref[ipos - 15:ipos + 15]
    assert insertion.alt_junction == ref[ipos - 15:ipos] + inserted[:15]
    assert result["sv_sites_written"] == 2


@pytest.mark.parametrize("include_sv", [False, True])
def test_reusing_prefix_without_sv_preserves_previous_panel(tmp_path: Path, include_sv: bool) -> None:
    fa, ref = _reference(tmp_path)
    pafs = _write_pafs(tmp_path, {
        "h1": _paf(ref),
        "h2": _paf(ref, snps=[(80, _different(ref[80]))], deletions=[(145, 205)]),
    })
    prefix = tmp_path / "existing"
    result = build_panel.build_panel_from_pafs(fa, pafs, prefix, min_aln_len=100)
    assert result["sv_sites_written"] == 1
    outputs = [Path(result[key]) for key in ("sites_path", "panel_path", "sv_sites_path", "sv_panel_path")]
    committed = [path.read_bytes() for path in outputs]
    pafs["h2"].write_text(_paf(ref, snps=[(230, _different(ref[230]))]), encoding="ascii")

    with pytest.raises(FileExistsError, match="already has SV tables"):
        build_panel.build_panel_from_pafs(fa, pafs, prefix, min_aln_len=100, include_sv=include_sv)

    assert [path.read_bytes() for path in outputs] == committed


def test_cs_operations_and_incomplete_paf(tmp_path: Path) -> None:
    assert list(build_panel.parse_cs_tag(":10=ACGT*ag+ct-ag~gt25ag")) == [
        (":", 10), ("=", b"ACGT"), ("*", b"AG"), ("+", b"CT"), ("-", b"AG"), ("~", 25),
    ]
    with pytest.raises(ValueError, match="Invalid cs"):
        list(build_panel.parse_cs_tag(":10!"))
    fa, ref = _reference(tmp_path)
    pafs = _write_pafs(tmp_path, {"bad": _paf(ref).replace("cs:Z:", "md:Z:")})
    with pytest.raises(ValueError, match="lacks the cs:Z tag"):
        build_panel.build_panel_from_pafs(fa, pafs, tmp_path / "bad", min_aln_len=100)
    assert not (tmp_path / "bad.panel.tsv").exists()
    pafs["bad"].write_text(_paf(ref).replace(":650", ":649"), encoding="ascii")
    with pytest.raises(ValueError, match="consumption"):
        build_panel.build_panel_from_pafs(fa, pafs, tmp_path / "bad", min_aln_len=100)


def test_assembly_entrypoint_shares_one_index_and_validates_paths(tmp_path: Path, monkeypatch) -> None:
    fa, ref = _reference(tmp_path)
    haps = [tmp_path / "hap1.fa", tmp_path / "hap2.fasta.gz"]
    for hap in haps:
        hap.touch()
    work = tmp_path / "scratch"
    commands = []

    def run(command, *, check, stdout, stderr):
        commands.append(command)
        if "-d" not in command:
            snps = [(57, _different(ref[57]))] if command[-1].endswith("hap2.fasta.gz") else []
            assert "--cs=short" in command and "--secondary=no" in command
            stdout.write(_paf(ref, snps=snps).encode("ascii"))

    monkeypatch.setattr(build_panel.shutil, "which", lambda _: "minimap2")
    monkeypatch.setattr(build_panel.subprocess, "run", run)
    result = build_panel.build_panel_from_assemblies(fa, haps, tmp_path / "out", work_dir=work, min_aln_len=100)
    sites = load_sites(result["sites_path"])
    matrix, names = load_panel_matrix(result["panel_path"], sites)
    assert names == ["hap1", "hap2"] and sites.pos.tolist() == [58]
    np.testing.assert_array_equal(matrix, [[0, 1]])
    assert len(commands) == 3 and "-d" in commands[0] and commands[0][-2] == commands[1][-2] == commands[2][-2]
    assert result["sv_sites_path"] is None and not list(work.iterdir())
    monkeypatch.setattr(build_panel.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="minimap2 executable not found"):
        build_panel.build_panel_from_assemblies(fa, haps, tmp_path / "error")
