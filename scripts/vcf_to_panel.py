#!/usr/bin/env python3
"""Read a PolyDose reference panel from a phased VCF.

Works with VCFs from pangenome graphs (PGGB + `vg deconstruct`, Minigraph-Cactus) and with any other phased VCF.
Each phased allele of each sample becomes one panel haplotype (columns <sample>_h1 .. <sample>_hP; ploidy is read per
sample from its genotypes, so haploid, diploid and polyploid samples can be mixed).

Output
  <out>.panel.tsv   SNP x haplotype, 0 = REF, 1 = ALT, NA = missing     (first column: <chrom>_<pos>)
  <out>.sites.tsv   chrom, pos, ref, alt (no header)

Rules
  - only SNPs are used (REF and ALT one base each). A multi-allelic record gives one site per SNP ALT; a haplotype
    carrying another ALT of the same record is NA at that site.
  - '.' alleles are NA. An unphased genotype ('/') is used only if all its alleles are equal, otherwise NA.
  - records nested inside another graph bubble (INFO LV > 0, as written by vg deconstruct) are skipped unless
    --keep-nested, because the same variant is already represented by its top-level record.
  - two records for the same site (same chrom, pos, ref, alt) are merged; conflicting alleles become NA.
  - sites where no haplotype carries ALT are dropped unless --keep-monomorphic.

usage: vcf_to_panel.py <in.vcf[.gz]> <out prefix> [--region CHROM[:START-END]] [--samples a,b,c] [--sites sites.tsv]
                       [--keep-nested] [--keep-monomorphic]
"""
import sys, gzip, argparse


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vcf"); ap.add_argument("out")
    ap.add_argument("--region"); ap.add_argument("--samples"); ap.add_argument("--sites")
    ap.add_argument("--keep-nested", action="store_true"); ap.add_argument("--keep-monomorphic", action="store_true")
    return ap.parse_args(argv)


def gt_alleles(gt):
    """alleles of one genotype string as a list of int or None; None for every copy if unphased and not all equal"""
    g = gt.split(":", 1)[0]
    phased = "/" not in g
    al = [None if x in (".", "") else int(x) for x in g.replace("/", "|").split("|")]
    if not phased and len(set(al)) > 1:
        return [None] * len(al)
    return al


def main(argv=None):
    a = parse_args(argv if argv is not None else sys.argv[1:])
    chrom = start = end = None
    if a.region:
        chrom = a.region.split(":")[0]
        if ":" in a.region:
            s, e = a.region.split(":")[1].replace(",", "").split("-"); start, end = int(s), int(e)
    keep_sites = None
    if a.sites:
        keep_sites = set()
        for l in open(a.sites):
            t = l.split()
            if len(t) >= 4: keep_sites.add((t[0], int(t[1]), t[2].upper(), t[3].upper()))
    op = gzip.open if a.vcf.endswith(".gz") else open
    cols = None; ploidy = {}; rows = {}; order = []
    n = dict(records=0, nested=0, not_snp=0, conflict=0)
    with op(a.vcf, "rt") as f:
        for l in f:
            if l.startswith("##"): continue
            t = l.rstrip("\n").split("\t")
            if l.startswith("#"):
                names = t[9:]; want = a.samples.split(",") if a.samples else names
                missing = [s for s in want if s not in names]
                if missing: sys.exit("samples not in the VCF: " + ",".join(missing))
                cols = [(s, 9 + names.index(s)) for s in want]; continue
            if chrom is not None and (t[0] != chrom or (start is not None and not start <= int(t[1]) <= end)): continue
            n["records"] += 1
            if not a.keep_nested and any(x.startswith("LV=") and x != "LV=0" for x in t[7].split(";")):
                n["nested"] += 1; continue
            ref = t[3].upper(); alts = t[4].upper().split(",")
            if t[8].split(":")[0] != "GT": sys.exit("GT must be the first FORMAT field: " + l[:80])
            gts = [gt_alleles(t[i]) for _, i in cols]
            for (s, _), g in zip(cols, gts):
                if ploidy.setdefault(s, len(g)) != len(g): sys.exit(f"ploidy of {s} changes at {t[0]}:{t[1]}")
            for ai, alt in enumerate(alts, 1):
                if len(ref) != 1 or len(alt) != 1 or alt not in "ACGT" or ref not in "ACGT":
                    n["not_snp"] += 1; continue
                key = (t[0], int(t[1]), ref, alt)
                if keep_sites is not None and key not in keep_sites: continue
                row = [None if x is None else (1 if x == ai else (0 if x == 0 else None)) for g in gts for x in g]
                if key in rows:                                   # same site written twice: merge, conflicts -> NA
                    old = rows[key]
                    for j, (p, q) in enumerate(zip(old, row)):
                        if p is None: old[j] = q
                        elif q is not None and q != p: old[j] = -1; n["conflict"] += 1
                else:
                    rows[key] = row; order.append(key)
    if cols is None: sys.exit("no #CHROM header line")
    hap = [f"{s}_h{i}" for s, _ in cols for i in range(1, ploidy.get(s, 1) + 1)]
    order.sort(key=lambda k: (k[0], k[1], k[3])); kept = mono = 0; seen = set()
    with open(a.out + ".panel.tsv", "w") as fp, open(a.out + ".sites.tsv", "w") as fs:
        fp.write("snp\t" + "\t".join(hap) + "\n")
        for key in order:
            row = [None if x == -1 else x for x in rows[key]]
            if not a.keep_monomorphic and not any(x == 1 for x in row): mono += 1; continue
            sid = f"{key[0]}_{key[1]}"
            if sid in seen: sid += "_" + key[3]                     # second SNP ALT at the same position
            seen.add(sid); kept += 1
            fp.write(sid + "\t" + "\t".join("NA" if x is None else f"{x:.1f}" for x in row) + "\n")
            fs.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{key[3]}\n")
    print(f"records read {n['records']}  nested skipped {n['nested']}  non-SNP alleles skipped {n['not_snp']}  conflicting alleles set to NA {n['conflict']}  "
          f"no ALT in panel, dropped {mono}  sites written {kept}  haplotypes {len(hap)} ({', '.join(f'{s}:{ploidy.get(s, 1)}' for s, _ in cols)})")


if __name__ == "__main__":
    main()
