"""Edge cases of vcf_to_panel.py on a small hand-written VCF. Run: python test_vcf_to_panel.py"""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcf_to_panel as v

REC = [
    "chr1 100 . A G . . LV=0 GT 0|1|1|. 1|0 1",
    "chr1 200 . C T,G . . . GT 0|1|2|0 2|2 .",
    "chr1 300 . A AT . . . GT 0|1|0|0 0|0 0",
    "chr1 400 . G A . . LV=1 GT 1|1|1|1 1|1 1",
    "chr1 500 . T C . . . GT 0/0/1/1 1/1 0:35",
    "chr1 600 . T C . . . GT 0|0|0|0 0|0 0",
    "chr1 700 . G C . . . GT 1|0|0|0 .|. 0",
    "chr1 700 . G C . . . GT 0|0|0|0 1|0 0",
    "chr2 50 . G C . . . GT 1|0|0|0 0|0 0",
]
VCF = "##fileformat=VCFv4.2\n" + "\t".join("#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT tet dip hap".split()) + "\n" \
      + "".join("\t".join(r.split()) + "\n" for r in REC)


def run(extra=()):
    d = tempfile.mkdtemp(); p = os.path.join(d, "t.vcf")
    with open(p, "w") as f: f.write(VCF)
    v.main([p, os.path.join(d, "o"), *extra])
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(d, "o.panel.tsv"))]
    return rows[0], {r[0]: r[1:] for r in rows[1:]}, [l.split() for l in open(os.path.join(d, "o.sites.tsv"))]


h, P, S = run()
assert h == ["snp", "tet_h1", "tet_h2", "tet_h3", "tet_h4", "dip_h1", "dip_h2", "hap_h1"], h
assert P["chr1_100"] == ["0.0", "1.0", "1.0", "NA", "1.0", "0.0", "1.0"]
assert P["chr1_200"] == ["0.0", "NA", "1.0", "0.0", "1.0", "1.0", "NA"]          # ALT G sorts first; carriers of T are NA
assert P["chr1_200_T"] == ["0.0", "1.0", "NA", "0.0", "NA", "NA", "NA"]          # ALT T at the same position
assert "chr1_300" not in P and "chr1_400" not in P and "chr1_600" not in P         # indel, nested, monomorphic
assert P["chr1_500"] == ["NA", "NA", "NA", "NA", "1.0", "1.0", "0.0"]            # unphased het -> NA, unphased hom kept
assert P["chr1_700"] == ["NA", "0.0", "0.0", "0.0", "1.0", "0.0", "0.0"]         # duplicate record: fill, conflict -> NA
assert ["chr1", "200", "C", "G"] in S and len(S) == len(P) == 6, (len(S), len(P))
_, P2, _ = run(["--keep-nested", "--keep-monomorphic", "--region", "chr1:1-650", "--samples", "hap,dip"])
assert set(P2) == {"chr1_100", "chr1_200", "chr1_200_T", "chr1_400", "chr1_500", "chr1_600"}, set(P2)
assert P2["chr1_100"] == ["1.0", "1.0", "0.0"]
print("all vcf_to_panel checks passed")
