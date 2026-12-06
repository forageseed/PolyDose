"""CLI integration through the shipped panel, discovery, EM and call entry points."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from polydose import cli, cohort, discover
from polydose._inference import ChunkInference
from polydose.panel import load_panel_matrix, load_sites
from polydose.sv import load_sv_panel, load_sv_sites


def test_build_panel_cli_loads_paf_snp_and_sv(tmp_path):
    ref = "".join(np.random.default_rng(12).choice(list("ACGT"), size=240))
    fasta = tmp_path / "ref.fa"
    fasta.write_text(f">chr1\n{ref}\n", encoding="ascii")
    alt = "C" if ref[60] != "C" else "A"
    cs = f":60*{ref[60].lower()}{alt.lower()}:49-{ref[110:162].lower()}:78"
    first, second = tmp_path / "first.paf", tmp_path / "second.paf"
    first.write_text("q1\t240\t0\t240\t+\tchr1\t240\t0\t240\t240\t240\t60\tcs:Z::240\n", encoding="ascii")
    second.write_text(f"q2\t188\t0\t188\t+\tchr1\t240\t0\t240\t187\t240\t60\tcs:Z:{cs}\n", encoding="ascii")
    prefix, meta, summary = tmp_path / "panel", tmp_path / "panel.json", tmp_path / "panel.txt"
    cli.main([
        "build-panel", "--ref", str(fasta), "--pafs", f"h1={first}", f"h2={second}",
        "--min-aln-len", "100", "--region", "chr1:1-240", "--out", str(prefix),
        "--summary-json", str(meta), "--summary-txt", str(summary), "--log-file", str(tmp_path / "build.log"),
    ])
    sites = load_sites(prefix.with_suffix(".sites.tsv"))
    matrix, names = load_panel_matrix(prefix.with_suffix(".panel.tsv"), sites)
    variants = load_sv_sites(prefix.with_suffix(".sv_sites.tsv"), fasta)
    assert sites.pos.tolist() == [61] and sites.alt == [alt]
    assert names == ["h1", "h2"] and matrix.tolist() == [[0, 1]]
    assert len(variants) == 1 and variants[0].svtype == "DEL"
    assert load_sv_panel(prefix.with_suffix(".sv_panel.tsv"), variants, names).tolist() == [[0, 1]]
    payload = json.loads(meta.read_text(encoding="utf-8"))
    assert payload["sites_written"] == payload["sv_sites_written"] == 1
    assert "SV Sites" in summary.read_text(encoding="utf-8")
    assert "cmd=build-panel" in (tmp_path / "build.log").read_text(encoding="utf-8")


def _write_pileup(path):
    data = (
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=200>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts1\ts2\n"
        "chr1\t10\t.\tA\tC\t.\t.\tDP=16\tAD:DP\t6,2:8\t6,2:8\n"
        "chr1\t12\t.\tA\tG\t.\t.\tDP=16\tAD:DP\t4,4:8\t8,0:8\n"
    )
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="ascii") as stream:
            stream.write(data)
    else:
        path.write_text(data, encoding="ascii")


def test_discover_cli_filters_vcf(tmp_path):
    vcf, out = tmp_path / "pileup.vcf", tmp_path / "sites.tsv"
    _write_pileup(vcf)
    summary, log = tmp_path / "sites.txt", tmp_path / "discover.log"
    cli.main(["discover", "--vcf", str(vcf), "--out", str(out), "--summary-txt", str(summary), "--log-file", str(log)])
    assert load_sites(out).pos.tolist() == [10]
    assert summary.is_file()
    assert "cmd=discover" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["bams", "samplesheet"])
def test_discover_cli_cohort_inputs(tmp_path, monkeypatch, mode):
    # Exercise the cohort/VCF code together and replace only external executables.
    ref, out = tmp_path / "ref.fa", tmp_path / "sites.tsv"
    ref.write_text(">chr1\n" + "A" * 200 + "\n", encoding="ascii")
    Path(f"{ref}.fai").write_text("chr1\t200\t6\t200\t201\n", encoding="ascii")
    inputs = []
    if mode == "bams":
        for sample in ("s1", "s2"):
            bam = tmp_path / f"{sample}.bam"
            bam.touch()
            Path(f"{bam}.bai").touch()
            inputs.append(str(bam))
    else:
        sheet = tmp_path / "samples.tsv"
        for sample in ("s1", "s2"):
            (tmp_path / f"{sample}.fq").touch()
        sheet.write_text("sample\tfq1\ns1\ts1.fq\ns2\ts2.fq\n", encoding="ascii")
        inputs.append(str(sheet))

    aligned = []
    commands = []

    def align(command, bam, samtools):
        assert command[:5] == ["minimap2", "-ax", "sr", "-t", "2"]
        assert samtools == "samtools"
        aligned.append(Path(command[-1]).name)
        bam.touch()

    def run(command):
        commands.append(command)
        if command[:2] == ["bcftools", "mpileup"]:
            assert command[command.index("-q") + 1] == "21"
            assert command[command.index("-Q") + 1] == "22"
            assert command[command.index("-r") + 1] == "chr1:1-20"
            assert command[command.index("--threads") + 1] == "2"
            assert all(Path(x).is_file() for x in command[-2:])
            _write_pileup(Path(command[command.index("-o") + 1]))
        elif command[:2] == ["samtools", "index"]:
            Path(f"{command[-1]}.bai").touch()
        else:
            assert command[:3] == ["minimap2", "-x", "sr"]

    monkeypatch.setattr(discover, "_tool", lambda name: name)
    monkeypatch.setattr(discover, "_align_to_bam", align)
    monkeypatch.setattr(discover, "_run", run)
    cli.main([
        "discover", f"--{mode}", *inputs, "--ref", str(ref), "--out", str(out), "--aligner", "minimap2",
        "--threads", "3", "--min-mapq", "21", "--min-baseq", "22", "--region", "chr1:1-20",
        "--work-dir", str(tmp_path / "scratch"),
    ])
    assert load_sites(out).pos.tolist() == [10]
    assert sum(command[0] == "bcftools" for command in commands) == 1
    assert aligned == (["s1.fq", "s2.fq"] if mode == "samplesheet" else [])


@pytest.fixture
def cached_reads(tmp_path):
    sites, ref, sheet = (tmp_path / name for name in ("sites.tsv", "ref.fa", "samples.tsv"))
    sites.write_text("chr1\t40\tA\tC\nchr1\t100\tA\tG\nchr1\t160\tA\tT\n", encoding="ascii")
    ref.write_text(">chr1\n" + "A" * 220 + "\n", encoding="ascii")
    sheet.write_text("sample\ns1\n", encoding="ascii")
    cache = tmp_path / "cache"
    cache.mkdir()
    counts, obs = cache / "s1.counts.npz", cache / "s1.obs.npz"
    np.savez(counts, ref=np.array([2, 1, 2], dtype=np.uint32), alt=np.array([1, 2, 1], dtype=np.uint32))
    np.savez(obs, frag=np.repeat(np.arange(3, dtype=np.uint64), 3),
             site=np.tile(np.arange(3, dtype=np.uint32), 3), allele=np.array([0, 1, 0, 0, 1, 0, 1, 0, 1], np.uint8))
    (cache / "s1.done").write_text("sites=3\n", encoding="ascii")
    return sites, ref, sheet, counts, obs


@pytest.mark.parametrize("has_obs", [True, False])
def test_learn_cli_dispatches_em_from_cache(tmp_path, monkeypatch, cached_reads, has_obs):
    sites, _, sheet, counts, obs = cached_reads
    if not has_obs:
        obs.unlink()
        sheet.write_text("sample\tfq1\ns1\tarchived.fq\n", encoding="ascii")
        monkeypatch.setattr(cohort, "scan_cohort_fastq", lambda **unused: pytest.fail("rescanned a count-only cache"))
    seen = []
    em_reads = ChunkInference._em_reads

    def record(self, observations, panel, rho, read_err):
        seen.append(read_err)
        return em_reads(self, observations, panel, rho, read_err)

    monkeypatch.setattr(ChunkInference, "_em_reads", record)
    q, summary = tmp_path / "learned.tsv", tmp_path / "learn.json"
    cli.main([
        "learn", "--sites", str(sites), "--samplesheet", str(sheet), "--cache-dir", str(counts.parent),
        "--mode", "denovo", "--em-fragments", "--k-founders", "2", "--iters", "1", "--out", str(q),
        "--read-err", "0.13", "--threads", "1", "--hmm-engine", "python", "--summary-json", str(summary),
    ])
    assert seen == ([0.13] if has_obs else [])
    assert load_panel_matrix(q, load_sites(sites))[0].shape == (3, 2)
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert result["fragment_samples"] == int(has_obs)
    assert result["params"]["read_err"] == 0.13


def test_run_cli_passes_read_err_and_reuses_call(tmp_path, monkeypatch, cached_reads):
    sites, ref, _, counts, obs = cached_reads
    calls = []
    em_reads = ChunkInference._em_reads

    def record(self, observations, panel, rho, read_err):
        calls.append(read_err)
        return em_reads(self, observations, panel, rho, read_err)

    monkeypatch.setattr(ChunkInference, "_em_reads", record)
    work, vcf, summary = tmp_path / "run", tmp_path / "run.vcf", tmp_path / "run.json"
    args = [
        "run", "--ref", str(ref), "--sites", str(sites), "--counts", str(counts), "--obs", str(obs),
        "--sample", "s1", "--work-dir", str(work), "--out", str(vcf), "--em-mode", "denovo", "--em-fragments",
        "--k-founders", "2", "--em-iters", "1", "--read-err", "0.17", "--threads", "1",
        "--hmm-engine", "auto", "--resume", "--summary-json", str(summary),
    ]
    cli.main(args)
    assert calls == [0.17]
    assert (work / "panel_learned.q.tsv").is_file()
    assert (work / "call_ckpt" / "manifest.json").is_file()
    before = vcf.read_bytes()
    monkeypatch.setattr(cohort, "_run_call_batch", lambda _: pytest.fail("replayed an already committed call chunk"))
    cli.main(args)
    assert vcf.read_bytes() == before
    assert calls == [0.17, 0.17]
    assert json.loads(summary.read_text(encoding="utf-8"))["checkpoint"]["reused_chunks"] == 1


def test_call_cli_resumes_mixed_chunks_without_recomputation(tmp_path, monkeypatch, cached_reads):
    sites, _, sheet, counts, _ = cached_reads
    panel, sv_sites, sv_panel = (tmp_path / name for name in ("panel.tsv", "sv.tsv", "sv-panel.tsv"))
    panel.write_text("snp\th1\th2\nchr1_40\t0\t1\nchr1_100\t0\t1\nchr1_160\t0\t1\n", encoding="ascii")
    sv_sites.write_text(
        "id\tchrom\tpos\tend\tsvtype\tsvlen\tref\tref_left\tref_right\talt_junction\n"
        f"sv1\tchr1\t45\t95\tDEL\t-50\tA\t{'A' * 30}\t{'C' * 30}\t{'G' * 30}\n", encoding="ascii",
    )
    sv_panel.write_text("id\th1\th2\nsv1\t0\t1\n", encoding="ascii")
    np.savez(counts.parent / "s1.sv.counts.npz", ids=np.array(["sv1"]), ref=np.array([2]), alt=np.array([1]))
    args = [
        "call", "--sites", str(sites), "--samplesheet", str(sheet), "--cache-dir", str(counts.parent),
        "--panel", str(panel), "--sv-sites", str(sv_sites), "--sv-panel", str(sv_panel),
        "--sv-em", "all", "--chunk-size", "1", "--threads", "1", "--hmm-engine", "python",
    ]
    baseline, resumed = tmp_path / "baseline.vcf.gz", tmp_path / "resumed.vcf.gz"
    base_summary, summary, txt = tmp_path / "base.json", tmp_path / "resume.json", tmp_path / "resume.txt"
    cli.main([*args, "--out", str(baseline), "--summary-json", str(base_summary)])
    expected = gzip.decompress(baseline.read_bytes())
    assert b"\tsv1\tA\t<DEL>\t" in expected
    resumed_args = [*args, "--out", str(resumed), "--resume", "--summary-json", str(summary), "--summary-txt", str(txt)]
    real_batch = cohort._run_call_batch

    def interrupt(task):
        if task.core[0] > 0:
            raise KeyboardInterrupt
        return real_batch(task)

    monkeypatch.setattr(cohort, "_run_call_batch", interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.main(resumed_args)
    state = counts.parent / "call_ckpt"
    assert len(list(state.glob("chunk-00000000.*.vcfbody"))) == 1
    assert not resumed.exists()
    visited = []

    def record(task):
        visited.append(task.core)
        return real_batch(task)

    monkeypatch.setattr(cohort, "_run_call_batch", record)
    monkeypatch.setattr(cohort, "_call_sv_chunk", lambda *unused: pytest.fail("recomputed SVs in a committed chunk"))
    cli.main(resumed_args)
    assert visited == [(1, 2), (2, 3)]
    assert gzip.decompress(resumed.read_bytes()) == expected
    payload = json.loads(summary.read_text(encoding="utf-8"))
    assert payload["checkpoint"]["reused_chunks"] == 1 and payload["checkpoint"]["new_chunks"] == 2
    assert payload["qc"] == json.loads(base_summary.read_text(encoding="utf-8"))["qc"]
    assert "Reused Chunks" in txt.read_text(encoding="utf-8")

    visited.clear()
    index = Path(f"{resumed}.tbi")
    index.write_bytes(b"old index")
    cli.main(resumed_args)
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert result["checkpoint"]["reused_chunks"] == 3 and result["checkpoint"]["new_chunks"] == 0
    assert result["timings_s"]["new_compute"] == 0 and visited == []
    assert gzip.decompress(resumed.read_bytes()) == expected
    if shutil.which("bgzip") and (tabix := shutil.which("tabix")):
        assert "sv1" in subprocess.check_output([tabix, str(resumed), "chr1:45-60"], text=True)
    else:
        assert not index.exists()

    committed = sorted(state.glob("chunk-*.vcfbody"))
    fingerprints = {p.name: p.read_bytes() for p in committed}
    with pytest.raises(ValueError, match="Checkpoint fingerprint.*call_ckpt"):
        cli.main([*resumed_args, "--read-err", "0.20"])
    assert {p.name: p.read_bytes() for p in committed} == fingerprints
    assert not visited and gzip.decompress(resumed.read_bytes()) == expected


_PS_HEADER = (
    "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=220>\n"
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
)
_PS_FORMAT = '##FORMAT=<ID=PS,Number=1,Type=Integer,Description="Phase set">\n'


def _block_phased_vcf(path, *, declare_ps=True):
    """Two 4x samples on the cached_reads sites; s_a breaks its phase between 40 and 100."""
    rows = [
        (40, "C", "0|0|1|1:40", "0|1|0|1:40"),
        (100, "G", "1|0|1|0:100", "1|1|0|0:40"),
        (160, "T", "0|1|1|0:100", "0|0|1|1:40"),
    ]
    header = _PS_HEADER + (_PS_FORMAT if declare_ps else "")
    body = "".join(f"chr1\t{pos}\t.\tA\t{alt}\t.\tPASS\t.\tGT:PS\t{a}\t{b}\n" for pos, alt, a, b in rows)
    path.write_text(header + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts_a\ts_b\n" + body, encoding="ascii")
    return path


def test_panel_cli_routes_block_phased_vcfs_and_keeps_graph_vcfs_unchanged(tmp_path):
    from polydose.longread_panel import load_phase_blocks
    from polydose.panel import vcf_to_panel

    small = ["--min-block-sites", "1", "--min-block-bp", "0"]
    vcf = _block_phased_vcf(tmp_path / "phased.vcf")
    cli.main(["panel", str(vcf), str(tmp_path / "blocks"), *small])
    meta = load_phase_blocks(tmp_path / "blocks.phase_blocks.json")
    assert [(b["sample"], b["pos"]) for b in meta["breaks"]] == [("s_a", 100)]
    assert (tmp_path / "blocks.phase_blocks.tsv").is_file()
    _, names = load_panel_matrix(tmp_path / "blocks.panel.tsv", load_sites(tmp_path / "blocks.sites.tsv"))
    assert len(names) == 8

    plain = _block_phased_vcf(tmp_path / "plain.vcf", declare_ps=False)
    for source, out, extra in ((plain, "auto", []), (vcf, "off", ["--phase-blocks", "off"])):
        cli.main(["panel", str(source), str(tmp_path / out), *extra])
        vcf_to_panel(source, tmp_path / f"{out}.ref")
        for suffix in (".panel.tsv", ".sites.tsv"):
            assert (tmp_path / f"{out}{suffix}").read_bytes() == (tmp_path / f"{out}.ref{suffix}").read_bytes()
        assert not (tmp_path / f"{out}.phase_blocks.json").exists()
    with pytest.raises(SystemExit, match="SAMPLE=HAP"):
        cli.main(["panel", str(vcf), str(tmp_path / "bad"), "--flopp", "s_a"])


def test_call_cli_break_rho_is_opt_in_and_fingerprinted(tmp_path, monkeypatch, cached_reads):
    from polydose.hmm import compute_rho

    sites_path, _, sheet, counts, _ = cached_reads
    vcf = _block_phased_vcf(tmp_path / "phased.vcf")
    cli.main(["panel", str(vcf), str(tmp_path / "lr"), "--min-block-sites", "1", "--min-block-bp", "0"])
    profiles = []
    real_rho = cohort._cohort_rho

    def record(*args, **kwargs):
        profiles.append(real_rho(*args, **kwargs))
        return profiles[-1]

    monkeypatch.setattr(cohort, "_cohort_rho", record)
    args = [
        "call", "--sites", str(sites_path), "--samplesheet", str(sheet), "--cache-dir", str(counts.parent),
        "--panel", str(tmp_path / "lr.panel.tsv"), "--threads", "1", "--hmm-engine", "python", "--resume",
    ]
    cli.main([*args, "--out", str(tmp_path / "base.vcf.gz")])
    cli.main([*args, "--out", str(tmp_path / "zero.vcf.gz"), "--break-rho", "0"])
    assert profiles[:2] == [None, None]
    assert (tmp_path / "base.vcf.gz").read_bytes() == (tmp_path / "zero.vcf.gz").read_bytes()

    with pytest.raises(ValueError, match="Checkpoint fingerprint"):
        cli.main([*args, "--out", str(tmp_path / "break.vcf.gz"), "--break-rho", "0.25"])
    base = compute_rho(load_sites(sites_path).pos)
    boosted = profiles[-1]
    assert boosted[0] == base[0] and boosted[2] == pytest.approx(base[2])
    assert boosted[1] > base[1] + 0.05

    bare = tmp_path / "bare.panel.tsv"
    shutil.copyfile(tmp_path / "lr.panel.tsv", bare)
    with pytest.raises(SystemExit, match="--break-rho needs"):
        cli.main([*args[:8], str(bare), *args[9:], "--out", str(tmp_path / "x.vcf"), "--break-rho", "0.25"])
