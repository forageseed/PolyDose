//! kwin: alignment-free allele counts at known biallelic SNPs (multi-chromosome).
//!
//! Index: canonical k-mers from +-FLANK windows around the sites, kept only if they occur once in the
//! whole reference (so a read from a paralogous copy elsewhere cannot anchor here). Non-reference k-mers
//! carrying known variants or panel haplotype alleles are kept only if they do not occur in the reference.
//! Optional decoy genomes (`KWIN_DECOY` / `KWIN_DECOY_CACHE`) further drop k-mers found on non-homologous
//! contigs of panel assemblies.
//!
//! Read: anchor k-mers vote for (strand, diagonal); best diagonals with >= MIN_HITS total votes and
//! >= KWIN_GROUP_HITS group votes place the read ungapped; each covered site is judged locally (+-KWIN_LW bp)
//! on that diagonal. Base quality >= MINQ adds one ref or alt count; mate pairs count once per site.
//! A single diagonal supported by disjoint anchors can extend to a site without a nearby seed when
//! the intervening sequence also passes the local mismatch check.
//!
//! usage: kwin <ref.fa> <sites.tsv: chrom pos ref alt> [k=25] [flank=150] [max_mm=4] [min_hits=2] [minq=20] [threads=8]
//! reads: FASTQ on stdin (any mate order). output (stdout): chrom pos ref_count alt_count
use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufWriter, Read, Write};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Mutex};

mod sv;

const POS_MASK: u64 = (1u64 << 62) - 1;
const MULTI_POS: u64 = (1u64 << 62) - 1;
const FLAG_IS_REF: u64 = 1u64 << 62;
const FLAG_RFWD: u64 = 1u64 << 63;

/// Multiply-shift hasher for integer keys (faster than SipHash on billions of lookups).
#[derive(Default, Clone, Copy)]
struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64)
    }
    fn write_i64(&mut self, i: i64) {
        self.write_u64(i as u64)
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(i as u64)
    }
}
type FxB = std::hash::BuildHasherDefault<Fx>;
type FxMap<K, V> = HashMap<K, V, FxB>;
type FxSet<K> = HashSet<K, FxB>;

fn enc(b: u8) -> u64 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

fn read_fasta(path: &str) -> Vec<(String, Vec<u8>)> {
    let mut s = String::new();
    std::fs::File::open(path)
        .unwrap_or_else(|e| panic!("failed to open FASTA {path}: {e}"))
        .read_to_string(&mut s)
        .unwrap_or_else(|e| panic!("failed to read FASTA {path}: {e}"));
    let mut out = Vec::new();
    for rec in s.split('>').skip(1) {
        let mut it = rec.splitn(2, '\n');
        let name = it
            .next()
            .unwrap_or("")
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string();
        let seq: Vec<u8> = it
            .next()
            .unwrap_or("")
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .map(|b| b.to_ascii_uppercase())
            .collect();
        if !name.is_empty() {
            out.push((name, seq));
        }
    }
    out
}

/// Iterate (pos, canonical, is_forward) over ACGT-only k-mers.
fn kmers(seq: &[u8], k: usize, mut f: impl FnMut(usize, u64, bool)) {
    let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let (mut fw, mut rc, mut len) = (0u64, 0u64, 0usize);
    for (i, &b) in seq.iter().enumerate() {
        let c = enc(b);
        if c > 3 {
            len = 0;
            fw = 0;
            rc = 0;
            continue;
        }
        fw = ((fw << 2) | c) & mask;
        rc = (rc >> 2) | ((3 - c) << (2 * (k - 1)));
        len += 1;
        if len >= k {
            let p = i + 1 - k;
            if fw <= rc {
                f(p, fw, true)
            } else {
                f(p, rc, false)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Site {
    chrom_idx: usize,
    local_pos: usize,
    global_pos: usize,
    r: u8,
    a: u8,
}

#[inline]
fn chrom_of_pos(ranges: &[(usize, usize)], pos: usize) -> usize {
    ranges.partition_point(|&(_, end)| end <= pos)
}

#[inline]
fn is_homolog_name(seq_name: &str, chrom_lower: &str) -> bool {
    let n = seq_name.to_ascii_lowercase();
    n.starts_with(chrom_lower)
        && !n[chrom_lower.len()..]
            .chars()
            .next()
            .map_or(false, |c| c.is_ascii_digit())
}

fn parse_panel_sid(sid: &str) -> Option<(&str, usize, Option<u8>)> {
    let (prefix, last) = sid.rsplit_once('_')?;
    if let Ok(p) = last.parse::<usize>() {
        return Some((prefix, p, None));
    }
    if last.len() == 1 {
        let b = last.as_bytes()[0].to_ascii_uppercase();
        if matches!(b, b'A' | b'C' | b'G' | b'T') {
            let (chrom, pos_s) = prefix.rsplit_once('_')?;
            let p = pos_s.parse::<usize>().ok()?;
            return Some((chrom, p, Some(b)));
        }
    }
    None
}

fn is_alt_entry(val: &str) -> bool {
    let v = val.trim();
    if v == "1" || v == "1.0" {
        return true;
    }
    if v == "0" || v == "0.0" || v.eq_ignore_ascii_case("NA") || v == "." {
        return false;
    }
    if let Ok(x) = v.parse::<f32>() {
        return x >= 0.9;
    }
    false
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "sv") {
        if let Err(error) = sv::run(&args[2..]) {
            eprintln!("kwin sv: {error}");
            std::process::exit(1);
        }
        return;
    }
    let help = args.get(1).map_or(false, |s| s == "-h" || s == "--help");
    if help || args.len() < 3 {
        eprintln!("usage: kwin <ref.fa> <sites.tsv> [k=25] [flank=150] [max_mm=4] [min_hits=2] [minq=20] [threads=8] < reads.fq");
        std::process::exit(if help { 0 } else { 1 });
    }
    let num = |i: usize, d: usize| args.get(i).map(|s| s.parse().expect("invalid numeric arg")).unwrap_or(d);
    let (k, flank, max_mm, min_hits, minq, threads) = (
        num(3, 25),
        num(4, 150),
        num(5, 4),
        num(6, 2),
        num(7, 20) as u8,
        num(8, 8).max(1),
    );
    assert!((1..=31).contains(&k), "k must be in 1..=31");
    let lw: usize = std::env::var("KWIN_LW")
        .ok()
        .map(|s| s.parse().expect("KWIN_LW"))
        .unwrap_or(15);
    let t0 = std::time::Instant::now();

    // Parse sites across one or more chromosomes, preserving chromosome encounter order.
    let mut chrom_names: Vec<String> = Vec::new();
    let mut chrom_to_idx: HashMap<String, usize> = HashMap::new();
    let mut raw_sites: Vec<(usize, usize, u8, u8)> = Vec::new();
    for (lineno, line_res) in io::BufReader::new(
        std::fs::File::open(&args[2]).unwrap_or_else(|e| panic!("failed to open sites {}: {e}", &args[2])),
    )
    .lines()
    .enumerate()
    {
        let l = line_res.unwrap();
        let trimmed = l.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = trimmed.split_whitespace().collect();
        if f.len() < 4 {
            continue;
        }
        let Ok(pos1) = f[1].parse::<usize>() else {
            if lineno == 0 {
                continue;
            }
            panic!("invalid position on line {} of {}: {}", lineno + 1, &args[2], f[1]);
        };
        assert!(pos1 >= 1, "1-based position expected at line {}", lineno + 1);
        let c_idx = if let Some(&idx) = chrom_to_idx.get(f[0]) {
            idx
        } else {
            let idx = chrom_names.len();
            chrom_names.push(f[0].to_string());
            chrom_to_idx.insert(f[0].to_string(), idx);
            idx
        };
        raw_sites.push((
            c_idx,
            pos1 - 1,
            f[2].as_bytes()[0].to_ascii_uppercase(),
            f[3].as_bytes()[0].to_ascii_uppercase(),
        ));
    }
    assert!(!raw_sites.is_empty(), "no sites found in {}", &args[2]);

    let genome = read_fasta(&args[1]);
    let genome_map: HashMap<&str, usize> = genome
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (n.as_str(), i))
        .collect();

    // Concatenate site-bearing chromosomes separated by N-padding larger than any window/read.
    let pad = (2 * flank + k + 512).max(2048);
    let mut seq: Vec<u8> = Vec::new();
    let mut chrom_ranges: Vec<(usize, usize)> = Vec::with_capacity(chrom_names.len());
    for (ci, cname) in chrom_names.iter().enumerate() {
        let &gi = genome_map
            .get(cname.as_str())
            .unwrap_or_else(|| panic!("chrom '{cname}' in sites file not found in reference FASTA"));
        let start = seq.len();
        seq.extend_from_slice(&genome[gi].1);
        let end = seq.len();
        chrom_ranges.push((start, end));
        if ci + 1 < chrom_names.len() {
            seq.resize(end + pad, b'N');
        }
    }

    let mut sites: Vec<Site> = raw_sites
        .into_iter()
        .map(|(ci, local_pos, r, a)| {
            let (c_start, c_end) = chrom_ranges[ci];
            let gpos = c_start + local_pos;
            assert!(
                gpos < c_end,
                "site {}:{} exceeds chromosome length {}",
                chrom_names[ci],
                local_pos + 1,
                c_end - c_start
            );
            assert_eq!(
                seq[gpos],
                r,
                "ref base mismatch at {}:{} (expected {}, ref has {})",
                chrom_names[ci],
                local_pos + 1,
                r as char,
                seq[gpos] as char
            );
            Site {
                chrom_idx: ci,
                local_pos,
                global_pos: gpos,
                r,
                a,
            }
        })
        .collect();
    sites.sort_by_key(|s| (s.chrom_idx, s.local_pos, s.a));
    let site_pos: Vec<usize> = sites.iter().map(|s| s.global_pos).collect();

    // Known variants (KWIN_KNOWN: chrom pos ref alt) and panel haplotype alleles (KWIN_PANEL).
    let mut known: Vec<(usize, u8)> = sites.iter().map(|s| (s.global_pos, s.a)).collect();
    if let Ok(p) = std::env::var("KWIN_KNOWN") {
        for l in io::BufReader::new(std::fs::File::open(&p).expect("KWIN_KNOWN")).lines() {
            let l = l.unwrap();
            let f: Vec<&str> = l.split_whitespace().collect();
            if f.len() < 4 || f[2].len() != 1 || f[3].len() != 1 {
                continue;
            }
            let Some(&ci) = chrom_to_idx.get(f[0]) else {
                continue;
            };
            let Ok(pos1) = f[1].parse::<usize>() else {
                continue;
            };
            if pos1 == 0 {
                continue;
            }
            let (c_start, c_end) = chrom_ranges[ci];
            let gpos = c_start + (pos1 - 1);
            if gpos < c_end && seq[gpos] == f[2].as_bytes()[0].to_ascii_uppercase() {
                known.push((gpos, f[3].as_bytes()[0].to_ascii_uppercase()));
            }
        }
    }
    known.sort_unstable();
    known.dedup();
    let known_pos: Vec<usize> = known.iter().map(|x| x.0).collect();

    let mut panel: Vec<Vec<u8>> = Vec::new();
    if let Ok(p) = std::env::var("KWIN_PANEL") {
        let mut lines = io::BufReader::new(std::fs::File::open(&p).expect("KWIN_PANEL")).lines();
        if let Some(Ok(hdr)) = lines.next() {
            let nh = hdr.split_whitespace().count().saturating_sub(1);
            if nh > 0 {
                panel = vec![vec![0u8; known.len()]; nh];
                for l in lines {
                    let l = l.unwrap();
                    let f: Vec<&str> = l.split_whitespace().collect();
                    if f.len() < nh + 1 {
                        continue;
                    }
                    let Some((cname, pos1, alt_opt)) = parse_panel_sid(f[0]) else {
                        continue;
                    };
                    let Some(&ci) = chrom_to_idx.get(cname) else {
                        continue;
                    };
                    if pos1 == 0 {
                        continue;
                    }
                    let gpos = chrom_ranges[ci].0 + (pos1 - 1);
                    let mut i = known_pos.partition_point(|&kp| kp < gpos);
                    while i < known.len() && known[i].0 == gpos {
                        if alt_opt.map_or(true, |ab| ab == known[i].1) {
                            for h in 0..nh {
                                if is_alt_entry(f[h + 1]) {
                                    panel[h][i] = known[i].1;
                                }
                            }
                            if alt_opt.is_some() {
                                break;
                            }
                        }
                        i += 1;
                    }
                }
            }
        }
    }

    // Build window intervals per chromosome (never crossing chromosome boundaries).
    let mut ivs: Vec<(usize, usize, usize)> = Vec::new(); // (chrom_idx, lo, hi)
    for (ci, &(c_start, c_end)) in chrom_ranges.iter().enumerate() {
        let s_lo = sites.partition_point(|s| s.chrom_idx < ci);
        let s_hi = sites.partition_point(|s| s.chrom_idx <= ci);
        let mut lo_prev = c_start;
        for s in &sites[s_lo..s_hi] {
            let lo = s.global_pos.saturating_sub(flank).max(lo_prev);
            let hi = (s.global_pos + flank + 1).min(c_end);
            if let Some(last) = ivs.last_mut() {
                if last.0 == ci && lo <= last.2 {
                    last.2 = hi.max(last.2);
                    lo_prev = last.2;
                    continue;
                }
            }
            ivs.push((ci, lo, hi));
            lo_prev = hi;
        }
    }

    // Window k-mers -> packed u64: bits 0..62 = global pos (or MULTI_POS), bit 62 = is_ref, bit 63 = rfwd
    let mut idx: FxMap<u64, u64> = FxMap::default();
    let add = |idx: &mut FxMap<u64, u64>, w: &[u8], lo: usize, is_ref: bool| {
        kmers(w, k, |p, km, fwd| {
            let pos = (lo + p) as u64;
            let ref_flag = if is_ref { FLAG_IS_REF } else { 0 };
            let fwd_flag = if fwd { FLAG_RFWD } else { 0 };
            idx.entry(km)
                .and_modify(|v| {
                    if (*v & POS_MASK) != pos {
                        *v = (*v & !POS_MASK) | MULTI_POS;
                    }
                    *v |= ref_flag;
                })
                .or_insert(pos | fwd_flag | ref_flag);
        });
    };
    for &(_, lo, hi) in &ivs {
        add(&mut idx, &seq[lo..hi], lo, true);
    }
    for &(_, lo, hi) in &ivs {
        let a = known_pos.partition_point(|&p| p < lo);
        let b = known_pos.partition_point(|&p| p < hi);
        for h in 0..panel.len() {
            let mut w = seq[lo..hi].to_vec();
            let mut any = false;
            for i in a..b {
                if panel[h][i] != 0 {
                    w[known_pos[i] - lo] = panel[h][i];
                    any = true;
                }
            }
            if any {
                add(&mut idx, &w, lo, false);
            }
        }
        for i in a..b {
            let (p, alt) = known[i];
            let s0 = p.saturating_sub(k - 1).max(lo);
            let e0 = (p + k).min(hi);
            let mut w = seq[s0..e0].to_vec();
            w[p - s0] = alt;
            add(&mut idx, &w, s0, false);
        }
    }
    let n_win = idx.len();

    // Genome-wide uniqueness across the entire reference FASTA.
    let mut occ: FxMap<u64, u32> = idx.keys().map(|&km| (km, 0)).collect();
    for (_, s) in &genome {
        kmers(s, k, |_, km, _| {
            if let Some(c) = occ.get_mut(&km) {
                *c += 1;
            }
        });
    }
    idx.retain(|km, &mut v| {
        (v & POS_MASK) != MULTI_POS && occ[km] == if (v & FLAG_IS_REF) != 0 { 1 } else { 0 }
    });
    drop(occ);

    // Decoy genomes (KWIN_DECOY / KWIN_DECOY_CACHE)
    let n_ref_unique = idx.len();
    if let Ok(list) = std::env::var("KWIN_DECOY") {
        let cache = std::env::var("KWIN_DECOY_CACHE").ok();
        let bad: Vec<u64>;
        if cache.as_ref().map_or(false, |p| std::path::Path::new(p).exists()) {
            let mut b = Vec::new();
            std::fs::File::open(cache.as_ref().unwrap())
                .unwrap()
                .read_to_end(&mut b)
                .unwrap();
            bad = b
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
        } else {
            let files: Vec<&str> = list.split(',').filter(|s| !s.is_empty()).collect();
            let next = AtomicU64::new(0);
            let badm: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            let chrom_lower: Vec<String> = chrom_names.iter().map(|c| c.to_ascii_lowercase()).collect();
            std::thread::scope(|sc| {
                for _ in 0..threads.min(4) {
                    sc.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                        if i >= files.len() {
                            break;
                        }
                        let mut loc: Vec<u64> = Vec::new();
                        for (name, s) in read_fasta(files[i]) {
                            let hom: Vec<bool> = chrom_lower
                                .iter()
                                .map(|cl| is_homolog_name(&name, cl))
                                .collect();
                            kmers(&s, k, |_, km, _| {
                                if let Some(&v) = idx.get(&km) {
                                    let p = (v & POS_MASK) as usize;
                                    let kc = chrom_of_pos(&chrom_ranges, p);
                                    if !hom[kc] {
                                        loc.push(km);
                                    }
                                }
                            });
                        }
                        loc.sort_unstable();
                        loc.dedup();
                        badm.lock().unwrap().extend(loc);
                    });
                }
            });
            let mut b = badm.into_inner().unwrap();
            b.sort_unstable();
            b.dedup();
            bad = b;
            if let Some(p) = &cache {
                let mut w = BufWriter::new(std::fs::File::create(p).expect("KWIN_DECOY_CACHE"));
                for km in &bad {
                    w.write_all(&km.to_le_bytes()).unwrap();
                }
            }
        }
        for km in &bad {
            idx.remove(km);
        }
        eprintln!(
            "[kwin] decoy: dropped {} of {} k-mers, kept {} secs={:.1}",
            n_ref_unique - idx.len(),
            n_ref_unique,
            idx.len(),
            t0.elapsed().as_secs_f64()
        );
    }

    let read_mm: usize = std::env::var("KWIN_READ_MM")
        .ok()
        .map(|s| s.parse().expect("KWIN_READ_MM"))
        .unwrap_or(usize::MAX);
    let group_hits: usize = std::env::var("KWIN_GROUP_HITS")
        .ok()
        .map(|s| s.parse().expect("KWIN_GROUP_HITS"))
        .unwrap_or(1);
    eprintln!(
        "[kwin] chroms={} sites={} windows={} kmers={} unique={} index_secs={:.1}",
        chrom_names.len(),
        sites.len(),
        ivs.len(),
        n_win,
        idx.len(),
        t0.elapsed().as_secs_f64()
    );

    let ref_cnt: Vec<AtomicU32> = (0..sites.len()).map(|_| AtomicU32::new(0)).collect();
    let alt_cnt: Vec<AtomicU32> = (0..sites.len()).map(|_| AtomicU32::new(0)).collect();
    const SH: usize = 256;
    let seen: Vec<Mutex<FxSet<(u64, u32)>>> = (0..SH).map(|_| Mutex::new(FxSet::default())).collect();
    let (n_reads, n_placed, n_rej) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));

    let obs_path = std::env::var("KWIN_READS").ok().filter(|s| !s.is_empty());
    let want_obs = obs_path.is_some();
    let want_obs_qual = std::env::var_os("KWIN_READS_QUAL").is_some();
    let obs: Mutex<Vec<(u64, u32, u8, u8)>> = Mutex::new(Vec::new());
    let extended_obs: Mutex<Vec<(u64, u32, u8, u8)>> = Mutex::new(Vec::new());
    let comp = |b: u8| match b {
        b'A' => b'T',
        b'C' => b'G',
        b'G' => b'C',
        b'T' => b'A',
        _ => b'N',
    };

    let process = |name: &[u8], s: &[u8], q: &[u8]| {
        n_reads.fetch_add(1, Ordering::Relaxed);
        let l = s.len();
        if l < k || q.len() != l {
            return;
        }
        let mut groups: FxMap<(bool, i64), Vec<u64>> = FxMap::default();
        kmers(s, k, |i, km, fwd| {
            if let Some(&v) = idx.get(&km) {
                let rp = v & POS_MASK;
                let rfwd = (v & FLAG_RFWD) != 0;
                let same = fwd == rfwd;
                let diag = if same {
                    rp as i64 - i as i64
                } else {
                    rp as i64 - (l - k - i) as i64
                };
                groups.entry((same, diag)).or_default().push(rp);
            }
        });
        if groups.is_empty() {
            return;
        }
        let total: usize = groups.values().map(|v| v.len()).sum();
        if total < min_hits {
            return;
        }
        let mut gl: Vec<((bool, i64), Vec<u64>)> = groups.into_iter().collect();
        gl.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
        let fwd_seq: Vec<u8> = s.iter().map(|b| b.to_ascii_uppercase()).collect();
        let rev_seq: Vec<u8> = s.iter().rev().map(|b| comp(b.to_ascii_uppercase())).collect();
        let rev_q: Vec<u8> = q.iter().rev().cloned().collect();
        let mut h: u64 = 1469598103934665603;
        for &c in name {
            h = (h ^ c as u64).wrapping_mul(1099511628211);
        }
        let mut placed = false;
        let mut rejected = false;
        let mut my_obs = Vec::new();
        let mut my_extended_obs = Vec::new();
        for ((same, diag), hits) in &gl {
            if hits.len() < group_hits {
                continue;
            }
            let kc = chrom_of_pos(&chrom_ranges, hits[0] as usize);
            let (c_start, c_end) = chrom_ranges[kc];
            let (rs, rq) = if *same {
                (&fwd_seq, q)
            } else {
                (&rev_seq, &rev_q[..])
            };
            let start = (*diag).max(c_start as i64) as usize;
            let end = ((*diag + l as i64).min(c_end as i64)).max(c_start as i64) as usize;
            if end <= start {
                continue;
            }
            if read_mm < usize::MAX {
                let mut mm = 0usize;
                let mut ki = known_pos.partition_point(|&p| p < start);
                for rp in start..end {
                    let b = rs[(rp as i64 - diag) as usize];
                    if b == seq[rp] || b == b'N' {
                        continue;
                    }
                    while ki < known_pos.len() && known_pos[ki] < rp {
                        ki += 1;
                    }
                    let mut is_known_alt = false;
                    let mut kj = ki;
                    while kj < known_pos.len() && known_pos[kj] == rp {
                        if b == known[kj].1 {
                            is_known_alt = true;
                            break;
                        }
                        kj += 1;
                    }
                    if is_known_alt {
                        continue;
                    }
                    mm += 1;
                    if mm > read_mm {
                        break;
                    }
                }
                if mm > read_mm {
                    rejected = true;
                    continue;
                }
            }
            let lo = site_pos.partition_point(|&p| p < start);
            let hi = site_pos.partition_point(|&p| p < end);
            // On one diagonal, genomic seed starts are monotonic in read order. The two
            // extremes can only be disjoint if they cover at least k bases of separation.
            let can_extend = hits.len() == total
                && hits[0].abs_diff(hits[hits.len() - 1]) >= k as u64;
            for si in lo..hi {
                let sp = site_pos[si];
                let wlo = sp.saturating_sub(lw).max(start);
                let whi = (sp + lw + 1).min(end);
                let near_anchor = hits
                    .iter()
                    .any(|&a| (a as usize) < whi && a as usize + k > wlo);
                let (wlo, whi) = if near_anchor {
                    (wlo, whi)
                } else if can_extend {
                    // A seed-free gap must pass the same mismatch limit as the local window.
                    // Check the bridge to the closest trusted seed in addition to that window.
                    let (_, bounds) = hits
                        .iter()
                        .map(|&a| {
                            let a = a as usize;
                            let a_end = a + k;
                            if a_end <= wlo {
                                (wlo - a_end, (a_end, whi))
                            } else {
                                (a - whi, (wlo, a))
                            }
                        })
                        .min_by_key(|(gap, _)| *gap)
                        .unwrap();
                    bounds
                } else {
                    continue;
                };
                let mut mm = 0usize;
                let mut ki = known_pos.partition_point(|&p| p < wlo);
                for rp in wlo..whi {
                    if rp == sp {
                        continue;
                    }
                    let b = rs[(rp as i64 - diag) as usize];
                    while ki < known_pos.len() && known_pos[ki] < rp {
                        ki += 1;
                    }
                    let mut known_alt = false;
                    let mut kj = ki;
                    while kj < known_pos.len() && known_pos[kj] == rp {
                        if b == known[kj].1 {
                            known_alt = true;
                            break;
                        }
                        kj += 1;
                    }
                    if b != seq[rp] && b != b'N' && !known_alt {
                        mm += 1;
                    }
                }
                if mm > max_mm {
                    rejected = true;
                    continue;
                }
                let ri = (sp as i64 - diag) as usize;
                let phred = rq[ri].saturating_sub(33);
                if phred < minq {
                    continue;
                }
                let b = rs[ri];
                if b != sites[si].r && b != sites[si].a {
                    continue;
                }
                let observation = (h, si as u32, (b == sites[si].a) as u8, phred);
                if !near_anchor {
                    my_extended_obs.push(observation);
                    continue;
                }
                if !seen[(h as usize ^ si) % SH]
                    .lock()
                    .unwrap()
                    .insert((h, si as u32))
                {
                    continue;
                }
                placed = true;
                if b == sites[si].r {
                    ref_cnt[si].fetch_add(1, Ordering::Relaxed);
                } else {
                    alt_cnt[si].fetch_add(1, Ordering::Relaxed);
                }
                if want_obs {
                    my_obs.push(observation);
                }
            }
        }
        if placed {
            n_placed.fetch_add(1, Ordering::Relaxed);
        } else if rejected {
            n_rej.fetch_add(1, Ordering::Relaxed);
        }
        if !my_obs.is_empty() {
            obs.lock().unwrap().extend(my_obs);
        }
        if !my_extended_obs.is_empty() {
            extended_obs.lock().unwrap().extend(my_extended_obs);
        }
    };

    // Reader -> worker batches
    let (tx, rx) = mpsc::sync_channel::<Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>>(threads * 4);
    let rx = Mutex::new(rx);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let batch = {
                    let r = rx.lock().unwrap();
                    r.recv()
                };
                let Ok(batch) = batch else { break };
                for (n, s, q) in &batch {
                    process(n, s, q);
                }
            });
        }
        let stdin = io::stdin();
        let mut rd = io::BufReader::with_capacity(1 << 20, stdin.lock());
        let mut batch = Vec::with_capacity(4096);
        let mut lines = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        loop {
            loop {
                lines[0].clear();
                let n = rd.read_until(b'\n', &mut lines[0]).unwrap();
                if n == 0 {
                    lines[0].clear();
                    break;
                }
                while lines[0].last().map_or(false, |c| *c == b'\n' || *c == b'\r') {
                    lines[0].pop();
                }
                if !lines[0].is_empty() {
                    break;
                }
            }
            if lines[0].is_empty() {
                break;
            }
            let mut eof = false;
            for li in lines[1..].iter_mut() {
                li.clear();
                if rd.read_until(b'\n', li).unwrap() == 0 {
                    eof = true;
                    break;
                }
                while li.last().map_or(false, |c| *c == b'\n' || *c == b'\r') {
                    li.pop();
                }
            }
            if eof {
                break;
            }
            if lines[0][0] != b'@' {
                continue;
            }
            let name: Vec<u8> = lines[0][1..]
                .split(|c| *c == b' ' || *c == b'\t')
                .next()
                .unwrap_or(&[])
                .to_vec();
            let name = if name.ends_with(b"/1") || name.ends_with(b"/2") {
                name[..name.len() - 2].to_vec()
            } else {
                name
            };
            batch.push((
                name,
                std::mem::take(&mut lines[1]),
                std::mem::take(&mut lines[3]),
            ));
            if batch.len() == 4096 {
                tx.send(std::mem::replace(&mut batch, Vec::with_capacity(4096)))
                    .unwrap();
            }
        }
        if !batch.is_empty() {
            tx.send(batch).unwrap();
        }
        drop(tx);
    });

    // Extended observations only fill gaps. A mate with a near anchor takes
    // precedence regardless of FASTQ order, and conflicting extensions are ignored.
    let mut ext = extended_obs.into_inner().unwrap();
    ext.sort_unstable();
    let mut observed = obs.into_inner().unwrap();
    let mut n_extended = 0usize;
    for group in ext.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        let (h, si, allele, _) = group[0];
        let site = si as usize;
        if allele != group[group.len() - 1].2
            || seen[(h as usize ^ site) % SH].lock().unwrap().contains(&(h, si))
        {
            continue;
        }
        let counts = if allele == 0 { &ref_cnt } else { &alt_cnt };
        counts[site].fetch_add(1, Ordering::Relaxed);
        if want_obs {
            observed.push(group[group.len() - 1]);
        }
        n_extended += 1;
    }

    let mut out = BufWriter::new(io::stdout().lock());
    for (i, s) in sites.iter().enumerate() {
        writeln!(
            out,
            "{}\t{}\t{}\t{}",
            chrom_names[s.chrom_idx],
            s.local_pos + 1,
            ref_cnt[i].load(Ordering::Relaxed),
            alt_cnt[i].load(Ordering::Relaxed)
        )
        .unwrap();
    }
    if let Some(p) = obs_path {
        observed.sort_unstable();
        let mut w = BufWriter::new(std::fs::File::create(p).expect("KWIN_READS"));
        for (h, si, a, quality) in &observed {
            if want_obs_qual {
                writeln!(w, "{:016x}\t{}\t{}\t{}", h, si, a, quality).unwrap();
            } else {
                writeln!(w, "{:016x}\t{}\t{}", h, si, a).unwrap();
            }
        }
    }
    eprintln!(
        "[kwin] reads={} placed={} rejected_mm={} total_secs={:.1} extended_anchor_obs={}",
        n_reads.load(Ordering::Relaxed),
        n_placed.load(Ordering::Relaxed),
        n_rej.load(Ordering::Relaxed),
        t0.elapsed().as_secs_f64(),
        n_extended
    );
}
