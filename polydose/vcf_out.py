"""Streaming VCF 4.2 writer with polyploid FORMAT fields and cohort INFO metrics."""
from __future__ import annotations

import gzip
import io
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence, TextIO

import numpy as np

from . import __version__
from .panel import Sites
from .sv import SvSite, sv_vcf_info


def format_gt_table(ploidy: int) -> list[str]:
    """Precompute unphased polyploid GT strings for dosages 0..ploidy."""
    return ["/".join(["0"] * (ploidy - d) + ["1"] * d) for d in range(ploidy + 1)]


def compute_site_info(
    post_chunk: np.ndarray,
    depth_chunk: np.ndarray,
    ploidy: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-sample (geno, ds, mp) and per-site cohort INFO metrics for one chunk."""
    dosages = np.arange(ploidy + 1, dtype=np.float32)[None, :, None]
    geno = post_chunk.argmax(axis=1).astype(np.int32)
    mp = post_chunk.max(axis=1)
    ds = (post_chunk * dosages).sum(axis=1)
    e_d2 = (post_chunk * (dosages * dosages)).sum(axis=1)
    var_d = np.maximum(e_d2 - ds * ds, 0.0)

    ns = (depth_chunk > 0).sum(axis=1, dtype=np.int64)
    tot_dp = depth_chunk.sum(axis=1, dtype=np.int64)
    ac = geno.sum(axis=1, dtype=np.int64)
    af = np.clip(ds.mean(axis=1) / float(ploidy), 0.0, 1.0)
    denom = float(ploidy) * af * (1.0 - af)
    mean_var = var_d.mean(axis=1)
    dr2 = np.where(denom > 1e-8, 1.0 - mean_var / np.maximum(denom, 1e-8), 0.0)
    dr2 = np.clip(dr2, 0.0, 1.0)
    return geno, ds, mp, ns, tot_dp, ac, af, dr2, depth_chunk


class VcfFormatter:
    """Format one header or write SNP and SV rows to a caller-owned text stream."""

    def __init__(self, sites: Sites, sample_names: Sequence[str], ploidy: int) -> None:
        self.sites = sites
        self.sample_names = list(sample_names)
        self.ploidy = ploidy
        self.gt_table = format_gt_table(ploidy)
        self.an = len(self.sample_names) * ploidy

    def header(self, contig_lengths: dict[str, int] | None, include_sv: bool) -> str:
        lines = [
            "##fileformat=VCFv4.2",
            f"##source=PolyDose_v{__version__}",
            f"##ploidy={self.ploidy}",
        ]
        for cname in self.sites.chroms:
            if contig_lengths and cname in contig_lengths:
                lines.append(f"##contig=<ID={cname},length={contig_lengths[cname]}>")
            else:
                lines.append(f"##contig=<ID={cname}>")
        if include_sv:
            lines.extend([
                '##ALT=<ID=DEL,Description="Deletion">',
                '##ALT=<ID=INS,Description="Insertion">',
                '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Structural variant type">',
                '##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the variant">',
                '##INFO=<ID=SVLEN,Number=.,Type=Integer,Description="Length difference between REF and ALT">',
            ])
        lines.extend(
            [
                '##INFO=<ID=NS,Number=1,Type=Integer,Description="Number of samples with data (DP > 0)">',
                '##INFO=<ID=DP,Number=1,Type=Integer,Description="Total read depth across cohort">',
                '##INFO=<ID=AC,Number=A,Type=Integer,Description="Total number of ALT alleles in called genotypes">',
                '##INFO=<ID=AN,Number=1,Type=Integer,Description="Total number of alleles in called genotypes">',
                '##INFO=<ID=AF,Number=A,Type=Float,Description="Estimated ALT allele frequency from posterior mean dosage">',
                '##INFO=<ID=DR2,Number=1,Type=Float,Description="Dosage R-squared imputation quality metric">',
                '##FORMAT=<ID=GT,Number=1,Type=String,Description="Called polyploid genotype">',
                '##FORMAT=<ID=DS,Number=1,Type=Float,Description="Posterior mean allele dosage">',
                '##FORMAT=<ID=GP,Number=G,Type=Float,Description="Posterior genotype probabilities for dosages 0..P">',
                '##FORMAT=<ID=MP,Number=1,Type=Float,Description="Maximum posterior genotype probability">',
                '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths for REF and ALT alleles">',
                '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Sample read depth at site">',
                "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(self.sample_names),
            ]
        )
        return "\n".join(lines) + "\n"

    def write_snps(
        self,
        sink: TextIO,
        s0: int,
        s1: int,
        post_chunk: np.ndarray,
        ref_chunk: np.ndarray,
        alt_chunk: np.ndarray,
    ) -> None:
        """Write VCF lines for site slice [s0, s1)."""
        self._write_records(sink, self._snp_records(s0, s1), post_chunk, ref_chunk, alt_chunk)

    def _snp_records(self, start: int, stop: int) -> Iterable[tuple[str, int, str, str, str, str]]:
        for i in range(start, stop):
            yield (
                self.sites.chroms[int(self.sites.chrom_idx[i])], int(self.sites.pos[i]),
                self.sites.ids[i], self.sites.ref[i], self.sites.alt[i], "",
            )

    def write_snps_and_svs(
        self,
        sink: TextIO,
        s0: int,
        s1: int,
        post_chunk: np.ndarray,
        ref_chunk: np.ndarray,
        alt_chunk: np.ndarray,
        sv_sites: Sequence[SvSite],
        sv_post: np.ndarray,
        sv_ref: np.ndarray,
        sv_alt: np.ndarray,
    ) -> None:
        """Merge the SNP rows and attached SV rows inside one chromosome window."""
        records = list(self._snp_records(s0, s1))
        records.extend(
            (s.chrom, s.pos, s.id, s.ref, f"<{s.svtype}>", sv_vcf_info(s)) for s in sv_sites
        )
        order = sorted(range(len(records)), key=lambda i: records[i][1])
        self._write_records(
            sink,
            (records[i] for i in order),
            np.concatenate((post_chunk, sv_post))[order],
            np.concatenate((ref_chunk, sv_ref))[order],
            np.concatenate((alt_chunk, sv_alt))[order],
        )

    def _write_records(
        self,
        sink: TextIO,
        records: Iterable[tuple[str, int, str, str, str, str]],
        post_chunk: np.ndarray,
        ref_chunk: np.ndarray,
        alt_chunk: np.ndarray,
    ) -> None:
        if not len(post_chunk):
            return
        dp_chunk = ref_chunk.astype(np.int64) + alt_chunk.astype(np.int64)
        geno, ds, mp, ns, tot_dp, ac, af, dr2, dp = compute_site_info(post_chunk, dp_chunk, self.ploidy)

        gt_table = self.gt_table
        n_samp = len(self.sample_names)
        p_plus_1 = self.ploidy + 1
        an = self.an

        buf: list[str] = []
        for local_i, (chrom, pos1, sid, ref, alt, extra_info) in enumerate(records):
            info = (
                f"NS={int(ns[local_i])};DP={int(tot_dp[local_i])};AC={int(ac[local_i])};"
                f"AN={an};AF={float(af[local_i]):.4f};DR2={float(dr2[local_i]):.4f}"
            )
            if extra_info:
                info += f";{extra_info}"
            prefix = f"{chrom}\t{pos1}\t{sid}\t{ref}\t{alt}\t.\tPASS\t{info}\tGT:DS:GP:MP:AD:DP"

            cells: list[str] = []
            for j in range(n_samp):
                gt = gt_table[int(geno[local_i, j])]
                ds_v = float(ds[local_i, j])
                mp_v = float(mp[local_i, j])
                gp_s = ",".join(f"{float(post_chunk[local_i, d, j]):.4f}" for d in range(p_plus_1))
                rc = int(ref_chunk[local_i, j])
                ac_s = int(alt_chunk[local_i, j])
                dp_s = int(dp[local_i, j])
                cells.append(f"{gt}:{ds_v:.3f}:{gp_s}:{mp_v:.4f}:{rc},{ac_s}:{dp_s}")

            buf.append(prefix + "\t" + "\t".join(cells))
            if len(buf) >= 256:
                sink.write("\n".join(buf) + "\n")
                buf.clear()
        if buf:
            sink.write("\n".join(buf) + "\n")


class StreamingVcfWriter(VcfFormatter):
    """Chunk-streaming VCF 4.2 writer supporting plain `.vcf` and bgzip/gzip `.vcf.gz`."""

    def __init__(
        self,
        out_path: str | Path,
        sites: Sites,
        sample_names: Sequence[str],
        ploidy: int = 4,
        contig_lengths: dict[str, int] | None = None,
        threads: int = 2,
        include_sv: bool = False,
    ) -> None:
        super().__init__(sites, sample_names, ploidy)
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.out_path.with_name(self.out_path.name + ".tmp")
        self._proc: subprocess.Popen[bytes] | None = None
        self._raw_fh = None
        self._text_fh = None
        self._used_bgzip = False
        self._closed = False

        is_gz = str(self.out_path).endswith(".gz")
        bgzip_bin = shutil.which("bgzip") if is_gz else None
        if is_gz and bgzip_bin:
            self._raw_fh = open(self.tmp_path, "wb")
            cmd = [bgzip_bin, "-c"]
            if threads > 1:
                cmd.extend(["-@", str(threads)])
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=self._raw_fh)
            assert self._proc.stdin is not None
            self._used_bgzip = True
            self._text_fh = io.TextIOWrapper(self._proc.stdin, encoding="utf-8", newline="\n")
        elif is_gz:
            self._text_fh = gzip.open(self.tmp_path, "wt", encoding="utf-8", newline="\n")
        else:
            self._text_fh = open(self.tmp_path, "w", encoding="utf-8", newline="\n")

        self._text_fh.write(self.header(contig_lengths, include_sv))

    def write_chunk(
        self, s0: int, s1: int, post_chunk: np.ndarray, ref_chunk: np.ndarray, alt_chunk: np.ndarray,
    ) -> None:
        assert self._text_fh is not None
        self.write_snps(self._text_fh, s0, s1, post_chunk, ref_chunk, alt_chunk)

    def write_mixed_chunk(
        self, s0: int, s1: int, post_chunk: np.ndarray, ref_chunk: np.ndarray, alt_chunk: np.ndarray,
        sv_sites: Sequence[SvSite], sv_post: np.ndarray, sv_ref: np.ndarray, sv_alt: np.ndarray,
    ) -> None:
        assert self._text_fh is not None
        self.write_snps_and_svs(
            self._text_fh, s0, s1, post_chunk, ref_chunk, alt_chunk, sv_sites, sv_post, sv_ref, sv_alt,
        )

    def close(self) -> Path:
        if self._closed:
            return self.out_path
        self._closed = True
        try:
            if self._text_fh is not None:
                self._text_fh.flush()
                self._text_fh.close()
                self._text_fh = None
            if self._proc is not None:
                rc = self._proc.wait()
                if rc != 0:
                    raise RuntimeError(f"bgzip failed with exit code {rc}")
                self._proc = None
            if self._raw_fh is not None:
                self._raw_fh.close()
                self._raw_fh = None
            os.replace(self.tmp_path, self.out_path)
        except BaseException:
            if self.tmp_path.exists():
                self.tmp_path.unlink()
            raise

        if self._used_bgzip:
            tabix_bin = shutil.which("tabix")
            if tabix_bin:
                subprocess.run([tabix_bin, "-f", "-p", "vcf", str(self.out_path)], check=False)
        return self.out_path

    def __enter__(self) -> StreamingVcfWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            if self._text_fh is not None:
                try:
                    self._text_fh.close()
                except OSError:
                    pass
            if self._proc is not None:
                try:
                    self._proc.kill()
                    self._proc.wait()
                except OSError:
                    pass
            if self._raw_fh is not None:
                try:
                    self._raw_fh.close()
                except OSError:
                    pass
            if self.tmp_path.exists():
                self.tmp_path.unlink()
        else:
            self.close()
