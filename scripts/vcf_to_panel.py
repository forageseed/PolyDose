#!/usr/bin/env python3
"""Read a PolyDose reference panel from a phased VCF.

Works with VCFs from pangenome graphs (PGGB + `vg deconstruct`, Minigraph-Cactus) and with any other phased VCF.
Each phased allele of each sample becomes one panel haplotype (columns <sample>_h1 .. <sample>_hP; ploidy is read per
sample from its genotypes, so haploid, diploid and polyploid samples can be mixed).

Output
  <out>.panel.tsv   SNP x haplotype, 0 = REF, 1 = ALT, NA = missing     (first column: <chrom>_<pos>)
  <out>.sites.tsv   chrom, pos, ref, alt (no header)

usage: vcf_to_panel.py <in.vcf[.gz]> <out prefix> [--region CHROM[:START-END]] [--samples a,b,c] [--sites sites.tsv]
                       [--keep-nested] [--keep-monomorphic]
"""
import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from polydose.panel import gt_alleles, vcf_to_panel  # noqa: E402, F401


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vcf")
    ap.add_argument("out")
    ap.add_argument("--region")
    ap.add_argument("--samples")
    ap.add_argument("--sites")
    ap.add_argument("--keep-nested", action="store_true")
    ap.add_argument("--keep-monomorphic", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv if argv is not None else sys.argv[1:])
    vcf_to_panel(
        vcf_path=a.vcf,
        out_prefix=a.out,
        region=a.region,
        samples=a.samples,
        sites_filter=a.sites,
        keep_nested=a.keep_nested,
        keep_monomorphic=a.keep_monomorphic,
    )


if __name__ == "__main__":
    main()
