//! Alignment-free DEL/INS breakpoint support on paired or unpaired FASTQ.

use crate::{enc, Fx, FxMap};
use std::collections::HashSet;
use std::fs::File;
use std::hash::Hasher;
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::sync::{mpsc, Mutex};

const HALF: usize = 15;
const WINDOW: usize = 2 * HALF;
const HALF_MASK: u64 = (1 << (2 * HALF)) - 1;
const WINDOW_MASK: u64 = (1 << (2 * WINDOW)) - 1;
const REF_LEFT: u8 = 1;
const REF_RIGHT: u8 = 2;
const ALT: u8 = 4;
const BATCH_SIZE: usize = 2048;

#[derive(Debug)]
struct SvSite {
    id: String,
    deletion: bool,
    windows: [u64; 3],
}

type Anchors = [FxMap<u32, Vec<(usize, usize)>>; 2];
type FastqRead = (Vec<u8>, Vec<u8>, Vec<u8>);
type FragmentHits = FxMap<(u64, usize), u8>;

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

fn read_sites(path: &str) -> io::Result<Vec<SvSite>> {
    let mut header = None;
    let mut sites = Vec::new();
    let mut ids = HashSet::new();
    for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() || line.trim_start().starts_with('#') {
            continue;
        }
        let row: Vec<&str> = line.split('\t').map(str::trim).collect();
        let at = |message: &str| invalid(format!("{path}:{}: {message}", i + 1));
        let (cols, id_col) = match header {
            Some(cols) => cols,
            None => {
                let mut required = [0; 8];
                for (name, col) in [
                    "chrom", "pos", "end", "svtype", "svlen", "ref_left", "ref_right", "alt_junction",
                ]
                .iter()
                .zip(required.iter_mut())
                {
                    *col = row.iter().position(|s| s == name)
                        .ok_or_else(|| at(&format!("missing column {name}")))?;
                }
                header = Some((required, row.iter().position(|s| *s == "id")));
                continue;
            }
        };
        let val = |j: usize| row.get(cols[j]).copied().filter(|s| !s.is_empty())
            .ok_or_else(|| at("missing required field"));
        let chrom = val(0)?;
        let pos: i64 = val(1)?.parse().map_err(|_| at("invalid POS"))?;
        let end: i64 = val(2)?.parse().map_err(|_| at("invalid END"))?;
        let svtype = val(3)?.to_ascii_uppercase();
        let svlen: i64 = val(4)?.parse().map_err(|_| at("invalid SVLEN"))?;
        let deletion = match svtype.as_str() {
            "DEL" if pos > 0 && end > pos && svlen == pos - end => true,
            "INS" if pos > 0 && end == pos && svlen > 0 => false,
            _ => return Err(at("expected a valid 1-based DEL or INS with signed SVLEN")),
        };
        let id = match id_col.and_then(|j| row.get(j)).copied().filter(|s| !s.is_empty() && *s != ".") {
            Some(text) => text.to_owned(),
            None => format!("{chrom}_{pos}_{svtype}_{end}"),
        };
        if id.contains(char::is_whitespace) || id.contains(';') || !ids.insert(id.clone()) {
            return Err(at("invalid or duplicate SV ID"));
        }
        let mut windows = [0; 3];
        for (j, slot) in windows.iter_mut().enumerate() {
            let text = val(j + 5)?;
            *slot = encode(text.as_bytes())
                .ok_or_else(|| at("breakpoint windows must contain exactly 30 A/C/G/T bases"))?;
        }
        sites.push(SvSite { id, deletion, windows });
    }
    if sites.is_empty() {
        return Err(invalid(format!("{path}: no SV sites")));
    }
    Ok(sites)
}

fn encode(seq: &[u8]) -> Option<u64> {
    if seq.len() != WINDOW {
        return None;
    }
    seq.iter().try_fold(0, |word, base| {
        let code = enc(*base);
        (code < 4).then_some((word << 2) | code)
    })
}

fn anchor_index(sites: &[SvSite]) -> Anchors {
    let mut anchors = std::array::from_fn(|_| FxMap::default());
    for (i, site) in sites.iter().enumerate() {
        for (j, &win) in site.windows.iter().enumerate() {
            for (side, key) in [(0, win >> (2 * HALF)), (1, win & HALF_MASK)] {
                anchors[side].entry(key as u32).or_insert_with(Vec::new).push((i, j));
            }
        }
    }
    anchors
}

#[inline]
fn distance(a: u64, b: u64) -> u32 {
    let x = a ^ b;
    ((x | (x >> 1)) & 0x5555_5555_5555_5555).count_ones()
}

fn match_window(
    word: u64,
    anchors: &Anchors,
    sites: &[SvSite],
    best: &mut FxMap<usize, u8>,
) {
    let halves = [(word >> (2 * HALF)) as u32, (word & HALF_MASK) as u32];
    for (keys, key) in anchors.iter().zip(halves) {
        if let Some(candidates) = keys.get(&key) {
            for &(site, junction) in candidates {
                let windows = &sites[site].windows;
                let own = distance(word, windows[junction]);
                if own > 2 {
                    continue;
                }
                let opponent = if junction == 2 {
                    distance(word, windows[0]).min(distance(word, windows[1]))
                } else {
                    distance(word, windows[2])
                };
                if opponent >= own + 3 {
                    *best.entry(site).or_default() |= 1 << junction;
                }
            }
        }
    }
}

fn scan_strand(
    read: impl Iterator<Item = (u8, u8)>,
    reverse: bool,
    minq: u8,
    anchors: &Anchors,
    sites: &[SvSite],
    matches: &mut FxMap<usize, u8>,
) {
    let mut word = 0;
    let mut good_run = 0usize;
    for (base, qual) in read {
        let code = enc(base);
        if code >= 4 || qual.saturating_sub(33) < minq {
            good_run = 0;
            word = 0;
            continue;
        }
        let code = if reverse { 3 - code } else { code };
        word = ((word << 2) | code) & WINDOW_MASK;
        good_run += 1;
        if good_run >= WINDOW {
            match_window(word, anchors, sites, matches);
        }
    }
}

fn scan_read(seq: &[u8], qual: &[u8], minq: u8, anchors: &Anchors, sites: &[SvSite], matches: &mut FxMap<usize, u8>) {
    matches.clear();
    if seq.len() < WINDOW {
        return;
    }
    let paired = seq.iter().copied().zip(qual.iter().copied());
    scan_strand(paired.clone(), false, minq, anchors, sites, matches);
    scan_strand(paired.rev(), true, minq, anchors, sites, matches);
}

fn next_line(rd: &mut impl BufRead, buf: &mut Vec<u8>) -> io::Result<bool> {
    buf.clear();
    if rd.read_until(b'\n', buf)? == 0 {
        return Ok(false);
    }
    while buf.last().is_some_and(|b| *b == b'\r' || *b == b'\n') {
        buf.pop();
    }
    Ok(true)
}

fn next_read(rd: &mut impl BufRead, lines: &mut [Vec<u8>; 4]) -> io::Result<Option<FastqRead>> {
    loop {
        if !next_line(rd, &mut lines[0])? {
            return Ok(None);
        }
        if !lines[0].is_empty() {
            break;
        }
    }
    for line in &mut lines[1..] {
        if !next_line(rd, line)? {
            return Err(invalid("truncated FASTQ record"));
        }
    }
    if lines[0].first() != Some(&b'@') || lines[2].first() != Some(&b'+') || lines[1].len() != lines[3].len() {
        return Err(invalid("malformed FASTQ record"));
    }
    let id = lines[0][1..].split(u8::is_ascii_whitespace).next().unwrap_or_default();
    let id = id.strip_suffix(b"/1").or_else(|| id.strip_suffix(b"/2")).unwrap_or(id);
    if id.is_empty() {
        return Err(invalid("FASTQ record has no fragment name"));
    }
    Ok(Some((id.to_vec(), std::mem::take(&mut lines[1]), std::mem::take(&mut lines[3]))))
}

fn tally(sites: &[SvSite], threads: usize, minq: u8, mut input: impl BufRead, mut out: impl Write) -> io::Result<()> {
    let anchors = anchor_index(sites);
    // Bits are ORed so agreeing mates count once and a fragment supporting both alleles is discarded.
    // Sharding bounds lock contention while allowing arbitrary mate order.
    let hits: Vec<_> = (0..64).map(|_| Mutex::new(FragmentHits::default())).collect();
    let (tx, rx) = mpsc::sync_channel::<Vec<FastqRead>>(threads * 2);
    let rx = Mutex::new(rx);
    std::thread::scope(|scope| -> io::Result<()> {
        for _ in 0..threads {
            let hits = &hits;
            let anchors = &anchors;
            let rx = &rx;
            scope.spawn(move || {
                let mut matches = FxMap::default();
                loop {
                    let batch = { rx.lock().unwrap().recv() };
                    let Ok(batch) = batch else { break };
                    for (id, seq, qual) in batch {
                        scan_read(&seq, &qual, minq, anchors, sites, &mut matches);
                        if matches.is_empty() {
                            continue;
                        }
                        let mut hasher = Fx::default();
                        hasher.write(&id);
                        let hash = hasher.finish();
                        for (&site, &mask) in &matches {
                            let shard = (hash as usize ^ site) % hits.len();
                            let mut data = hits[shard].lock().unwrap();
                            *data.entry((hash, site)).or_default() |= mask;
                        }
                    }
                }
            });
        }
        // Move the only sender here so readers also exit if FASTQ validation fails.
        let sender = tx;
        let mut lines = std::array::from_fn(|_| Vec::new());
        let mut batch = Vec::with_capacity(BATCH_SIZE);
        while let Some(record) = next_read(&mut input, &mut lines)? {
            batch.push(record);
            if batch.len() == BATCH_SIZE {
                sender.send(std::mem::replace(&mut batch, Vec::with_capacity(BATCH_SIZE))).unwrap();
            }
        }
        if !batch.is_empty() {
            sender.send(batch).unwrap();
        }
        Ok(())
    })?;

    let mut counts = vec![[0u64; 4]; sites.len()];
    for shard in hits {
        for ((_, site), mask) in shard.into_inner().unwrap() {
            let ref_mask = mask & (REF_LEFT | REF_RIGHT);
            if mask & ALT != 0 {
                if ref_mask == 0 {
                    counts[site][3] += 1;
                }
            } else {
                counts[site][0] += u64::from(ref_mask != 0);
                counts[site][1] += u64::from(mask & REF_LEFT != 0);
                counts[site][2] += u64::from(mask & REF_RIGHT != 0);
            }
        }
    }
    writeln!(out, "id\tref\talt\tleft\tright")?;
    for (site, [ref_fragments, left, right, alt]) in sites.iter().zip(counts) {
        let reference = if site.deletion { (left + right + 1) / 2 } else { ref_fragments };
        writeln!(out, "{}\t{reference}\t{alt}\t{left}\t{right}", site.id)?;
    }
    out.flush()
}

pub(super) fn run(args: &[String]) -> io::Result<()> {
    if args == ["--help"] || args == ["-h"] {
        println!("usage: kwin sv --sv-sites <breakpoints.tsv> [--minq 20] [--threads 1] < reads.fq");
        return Ok(());
    }
    if args.len() % 2 != 0 {
        return Err(invalid("SV options must be supplied as flag/value pairs; see kwin sv --help"));
    }
    let (mut path, mut minq, mut threads) = (None, 20u8, 1usize);
    for pair in args.chunks_exact(2) {
        match pair[0].as_str() {
            "--sv-sites" => path = Some(pair[1].as_str()),
            "--minq" => {
                minq = pair[1].parse().map_err(|_| invalid("invalid --minq"))?;
                if minq > 93 {
                    return Err(invalid("--minq must be in 0..=93"));
                }
            }
            "--threads" => {
                threads = pair[1].parse().map_err(|_| invalid("invalid --threads"))?;
                if threads == 0 || threads > 256 {
                    return Err(invalid("--threads must be in 1..=256"));
                }
            }
            _ => return Err(invalid(format!("unknown SV option {}", pair[0]))),
        }
    }
    let sites = read_sites(path.ok_or_else(|| invalid("--sv-sites is required"))?)?;
    tally(&sites, threads, minq, BufReader::with_capacity(1 << 20, io::stdin().lock()), BufWriter::new(io::stdout().lock()))
}
