//! Bounded forward/backward inference over packed multisets.
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::engine::{CopyPrior, Fragment, ReadEm};

const GUIDE_WIDTH: usize = 64;
pub const FRAME_BUDGET: usize = 2_000_000;
const DENSE_INDEX_LIMIT: usize = 200_000;
const FRAGMENT_FLOOR: f64 = 1e-30;

// All keys are already packed u64 words. A lightweight avalanche avoids the
// strong digit correlations of multisets without paying for a string hash.
#[derive(Default)]
struct StateHash(u64);

impl Hasher for StateHash {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut word = [0; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        self.write_u64(u64::from_ne_bytes(word));
    }

    fn write_u64(&mut self, key: u64) {
        let key = (key ^ (key >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let key = (key ^ (key >> 27)).wrapping_mul(0x94d049bb133111eb);
        self.0 = key ^ (key >> 31);
    }
}

type StateMap = HashMap<u64, f64, BuildHasherDefault<StateHash>>;
type StateSet = HashSet<u64, BuildHasherDefault<StateHash>>;

#[derive(Clone, Copy)]
pub struct BeamOptions {
    pub haps: usize,
    pub ploidy: usize,
    pub capacity: usize,
    pub mass: f64,
    pub unif: f64,
    pub parallel: bool,
    pub collect_em: bool,
}

struct Codec {
    haps: usize,
    ploidy: usize,
    bits: u32,
    mask: u64,
}

impl Codec {
    fn new(haps: usize, ploidy: usize) -> Self {
        let bits = (usize::BITS - (haps - 1).leading_zeros()).max(1);
        assert!(haps == 1 || ploidy <= (64 / bits) as usize);
        let mask = (1u64 << bits) - 1;
        Self { haps, ploidy, bits, mask }
    }

    fn copies(&self, mut code: u64) -> impl Iterator<Item = usize> {
        let (mask, bits) = (self.mask, self.bits);
        (0..self.ploidy).map(move |_| {
            let hap = (code & mask) as usize;
            code >>= bits;
            hap
        })
    }

    fn pack(&self, copies: &[usize]) -> u64 {
        if self.haps == 1 {
            return 0;
        }
        copies.iter().enumerate().fold(0, |code, (i, &hap)| code | ((hap as u64) << (i as u32 * self.bits)))
    }

    fn residuals(&self, code: u64, mut visit: impl FnMut(u64)) -> usize {
        let mut last = self.haps;
        let mut distinct = 0;
        for (copy, hap) in self.copies(code).enumerate() {
            if hap != last {
                let shift = copy as u32 * self.bits;
                let lower = (1u64 << shift) - 1;
                let upper = code.checked_shr(shift + self.bits).unwrap_or(0);
                visit((code & lower) | (upper << shift));
                distinct += 1;
                last = hap;
            }
        }
        distinct
    }

    fn add_each(&self, residual: u64, mut visit: impl FnMut(u64)) {
        let mut shift = 0;
        let end = (self.ploidy - 1) as u32 * self.bits;
        for hap in 0..self.haps as u64 {
            while shift < end && ((residual >> shift) & self.mask) < hap {
                shift += self.bits;
            }
            let lower = (1u64 << shift) - 1;
            visit((residual & lower) | (hap << shift) | ((residual & !lower) << self.bits));
        }
    }

    fn neighbors(&self, codes: &[u64]) -> Vec<u64> {
        if self.haps == 1 {
            return codes.to_vec();
        }
        let mut groups = StateSet::default();
        for &code in codes {
            self.residuals(code, |r| {
                groups.insert(r);
            });
        }
        let mut expanded = StateSet::default();
        for residual in groups {
            self.add_each(residual, |code| {
                expanded.insert(code);
            });
        }
        let mut expanded: Vec<_> = expanded.into_iter().collect();
        expanded.sort_unstable();
        expanded
    }
}

fn num_states(h: usize, p: usize) -> usize {
    let mut total = 1u128;
    for i in 1..=p.min(h - 1) {
        total = total * ((h - 1).max(p) + i) as u128 / i as u128;
    }
    usize::try_from(total).expect("state count does not fit usize")
}

fn enumerate(codec: &Codec, prefix: &mut Vec<usize>, into: &mut Vec<u64>) {
    if prefix.len() == codec.ploidy {
        into.push(codec.pack(prefix));
    } else {
        for hap in prefix.last().copied().unwrap_or(0)..codec.haps {
            prefix.push(hap);
            enumerate(codec, prefix, into);
            prefix.pop();
        }
    }
}

struct Geometry {
    gram: Vec<f64>,
    correlation: Vec<f64>,
}

impl Geometry {
    fn new(h: usize, sites: &[usize], panel: &[f32], alt: &[f64], depth: &[f64]) -> Self {
        let mut ds: Vec<_> = sites.iter().map(|&t| depth[t]).collect();
        ds.sort_unstable_by(f64::total_cmp);
        let cap = 2.0 * (ds[(ds.len() - 1) / 2] + ds[ds.len() / 2]);
        let weight: f64 = ds.iter().map(|&d| d.min(cap)).sum();
        let mut gram = vec![0.0; h * h];
        let mut correlation = vec![0.0; h];
        let mut x = vec![0.0; h];
        for &t in sites {
            let row = &panel[t * h..(t + 1) * h];
            let center = row.iter().map(|&q| f64::from(q)).sum::<f64>() / h as f64;
            for (out, &q) in x.iter_mut().zip(row) {
                *out = f64::from(q) - center;
            }
            let w = depth[t].min(cap) / weight;
            let response = w * (alt[t] / depth[t] - center);
            for i in 0..h {
                correlation[i] += x[i] * response;
                for j in 0..h {
                    gram[i * h + j] += x[i] * (x[j] * w);
                }
            }
        }
        Self { gram, correlation }
    }

    fn fit(&self, codec: &Codec) -> u64 {
        let h = codec.haps;
        let mut effect: Vec<_> = self.correlation.iter().map(|c| -(codec.ploidy as f64) * c).collect();
        let score = |effect: &[f64], j| 2.0 * effect[j] + self.gram[j * h + j];
        let best = |effect: &[f64]| (0..h).min_by(|&i, &j| f64::total_cmp(&score(effect, i), &score(effect, j))).unwrap();
        let mut copies = vec![0; codec.ploidy];
        for copy in &mut copies {
            *copy = best(&effect);
            for (j, value) in effect.iter_mut().enumerate() {
                *value += self.gram[j * h + *copy];
            }
        }
        for _ in 0..4 {
            let mut changed = false;
            for copy in &mut copies {
                for (j, value) in effect.iter_mut().enumerate() {
                    *value -= self.gram[j * h + *copy];
                }
                let candidate = best(&effect);
                if score(&effect, candidate) < score(&effect, *copy) - 1e-12 {
                    *copy = candidate;
                    changed = true;
                }
                for (j, value) in effect.iter_mut().enumerate() {
                    *value += self.gram[j * h + *copy];
                }
            }
            if !changed {
                break;
            }
        }
        copies.sort_unstable();
        codec.pack(&copies)
    }

    fn score(&self, codec: &Codec, code: u64) -> f64 {
        let p = codec.ploidy as f64;
        let corr = codec.copies(code).map(|j| self.correlation[j]).sum::<f64>();
        let interaction = codec.copies(code).map(|j| {
            codec.copies(code).map(|i| self.gram[j * codec.haps + i]).sum::<f64>()
        }).sum::<f64>();
        2.0 * p * corr - interaction
    }
}

fn coverage_states(codec: &Codec, n: usize) -> Vec<u64> {
    // PCG64 state for seed 0, matching numpy.default_rng(0) in the reference.
    const INCREMENT: u128 = 87136372517582989555478159403783844777;
    const MULTIPLIER: u128 = 47026247687942121848144207491837523525;
    let mut state = 35399562948360463058890781895381311971u128;
    let domain = codec.haps + codec.ploidy - 1;
    let mut ranks = Vec::with_capacity(domain);
    let mut copies = Vec::with_capacity(codec.ploidy);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        ranks.clear();
        for i in 0..domain {
            state = state.wrapping_mul(MULTIPLIER).wrapping_add(INCREMENT);
            let mixed = ((state >> 64) as u64) ^ state as u64;
            let key = mixed.rotate_right((state >> 122) as u32) >> 11;
            ranks.push((key, i));
        }
        if codec.ploidy < domain {
            ranks.select_nth_unstable(codec.ploidy);
        }
        copies.clear();
        copies.extend(ranks[..codec.ploidy].iter().map(|&(_, i)| i));
        copies.sort_unstable();
        for (i, j) in copies.iter_mut().enumerate() {
            *j -= i;
        }
        out.push(codec.pack(&copies));
    }
    out
}

struct Guides {
    initial: Vec<u64>,
    proposals: Vec<Vec<u64>>,
}

impl Guides {
    fn new(codec: &Codec, capacity: usize, total: usize, panel: &[f32], alt: &[f64], depth: &[f64], unif: f64) -> Self {
        let mut initial = Vec::new();
        let mut proposals = Vec::new();
        if total <= capacity {
            if codec.haps == 1 {
                initial.push(0);
            } else {
                enumerate(codec, &mut Vec::new(), &mut initial);
                initial.sort_unstable();
            }
            proposals.push(initial.clone());
        } else {
            let random = coverage_states(codec, capacity.min(256));
            let early: Vec<_> = (0..depth.len()).filter(|&t| depth[t] > 0.0).take(2 * GUIDE_WIDTH).collect();
            if early.is_empty() {
                initial = random;
            } else {
                let geometry = Geometry::new(codec.haps, &early, panel, alt, depth);
                let mut seeds = vec![geometry.fit(codec)];
                for length in [24, GUIDE_WIDTH] {
                    if length < early.len() {
                        seeds.push(Geometry::new(codec.haps, &early[..length], panel, alt, depth).fit(codec));
                    }
                }
                initial = codec.neighbors(&codec.neighbors(&seeds));
                let reserve = random.len().min(capacity / 8);
                let limit = (capacity - reserve).max(1);
                if initial.len() > limit {
                    let mut ranked: Vec<_> = initial.into_iter().map(|c| (c, geometry.score(codec, c))).collect();
                    ranked.select_nth_unstable_by(limit, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    initial = ranked[..limit].iter().map(|&(c, _)| c).collect();
                }
                initial.extend(&random[..reserve]);
            }
            initial.sort_unstable();
            initial.dedup();
            if unif > 0.0 {
                for start in (0..depth.len()).step_by(GUIDE_WIDTH) {
                    let lo = start.saturating_sub(GUIDE_WIDTH / 2);
                    let hi = depth.len().min(start + GUIDE_WIDTH);
                    let indices: Vec<_> = (lo..hi).filter(|&t| depth[t] > 0.0).collect();
                    let guide = if indices.is_empty() {
                        Vec::new()
                    } else {
                        let fit = Geometry::new(codec.haps, &indices, panel, alt, depth).fit(codec);
                        codec.neighbors(&[fit])
                    };
                    proposals.push(guide);
                }
            }
        }
        Self { initial, proposals }
    }

    fn at(&self, site: usize) -> &[u64] {
        if self.proposals.len() == 1 { &self.proposals[0] } else {
            self.proposals.get(site / GUIDE_WIDTH).map(Vec::as_slice).unwrap_or(&[])
        }
    }
}

#[derive(Clone)]
struct Frame {
    states: Vec<State>,
}

/// An ID is the packed state in the sparse transition and its rank in a
/// cached topology. Both have the same ascending multiset order.
#[derive(Clone, Copy)]
struct State {
    id: u64,
    mass: f64,
    emission: f64,
}

#[derive(Default)]
struct SparseTransition {
    groups: StateMap,
    expanded: StateMap,
    prior: Option<CopyPrior>,
}

impl SparseTransition {
    fn predict(
        &mut self, prev: &Frame, codec: &Codec, switch: f64, unif: f64, total: usize, proposals: &[u64],
        out: &mut Vec<State>,
    ) {
        if switch == 0.0 || codec.haps == 1 {
            out.extend(prev.states.iter().map(|s| State { emission: 1.0, ..*s }));
            return;
        }
        self.groups.clear();
        self.expanded.clear();
        let h_minus_one = (codec.haps - 1) as f64;
        let switch_local = switch * (1.0 - unif);
        if switch_local > 0.0 {
            for state in &prev.states {
                let mut residuals = [0; 64];
                let mut n = 0;
                codec.residuals(state.id, |residual| {
                    residuals[n] = residual;
                    n += 1;
                });
                let weight = state.mass / (n as f64 * h_minus_one);
                for &r in &residuals[..n] {
                    *self.groups.entry(r).or_default() += weight;
                }
            }
            for (&residual, &weight) in &self.groups {
                codec.add_each(residual, |code| {
                    *self.expanded.entry(code).or_default() += weight;
                });
            }
            for value in self.expanded.values_mut() {
                *value *= switch_local;
            }
            for state in &prev.states {
                let neighbor = self.expanded.get_mut(&state.id).unwrap();
                *neighbor = (*neighbor - switch_local * state.mass / h_minus_one).max(0.0)
                    + (1.0 - switch) * state.mass;
            }
        } else {
            // Even at an entirely uniform switch, the beam considers the same
            // one-copy neighbors as at a local switch.
            for state in &prev.states {
                codec.residuals(state.id, |r| {
                    self.groups.entry(r).or_default();
                });
            }
            for &residual in self.groups.keys() {
                codec.add_each(residual, |code| {
                    self.expanded.entry(code).or_default();
                });
            }
            for state in &prev.states {
                self.expanded.insert(state.id, (1.0 - switch) * state.mass);
            }
        }
        let jump = switch * unif / total as f64;
        if jump > 0.0 {
            for &code in proposals {
                self.expanded.entry(code).or_default();
            }
        }
        if let Some(prior) = self.prior.as_ref().filter(|_| jump > 0.0) {
            out.extend(self.expanded.iter().map(|(&id, &mass)| State {
                id, mass: mass + switch * unif * prior.weight(codec.copies(id)), emission: 1.0,
            }));
        } else {
            out.extend(self.expanded.iter().map(|(&id, &mass)| State { id, mass: mass + jump, emission: 1.0 }));
        }
    }

    fn backward(
        &mut self, current: &Frame, next: &Frame, beta: &[f64], codec: &Codec, switch: f64, unif: f64, total: usize,
    ) -> Vec<f64> {
        let y: Vec<_> = next.states.iter().zip(beta).map(|(s, &b)| s.emission * b).collect();
        let jump = if let Some(prior) = self.prior.as_ref().filter(|_| switch > 0.0 && unif > 0.0) {
            unif * next.states.iter().zip(&y).map(|(state, &value)| value * prior.weight(codec.copies(state.id))).sum::<f64>()
        } else {
            unif * y.iter().sum::<f64>() / total as f64
        };
        self.groups.clear();
        if switch > 0.0 && codec.haps > 1 && unif < 1.0 {
            for (state, &y) in next.states.iter().zip(&y) {
                codec.residuals(state.id, |r| {
                    *self.groups.entry(r).or_default() += y;
                });
            }
        }
        let mut at = 0;
        let mut out = Vec::with_capacity(current.states.len());
        for state in &current.states {
            while at < next.states.len() && next.states[at].id < state.id {
                at += 1;
            }
            let stay = if at < next.states.len() && next.states[at].id == state.id { y[at] } else { 0.0 };
            if switch == 0.0 || codec.haps == 1 {
                out.push(stay);
            } else {
                let mut neighbor = 0.0;
                let distinct = codec.residuals(state.id, |r| {
                    neighbor += self.groups.get(&r).copied().unwrap_or_default();
                }) as f64;
                let local = (neighbor - distinct * stay).max(0.0) / (distinct * (codec.haps - 1) as f64);
                out.push((1.0 - switch) * stay + switch * ((1.0 - unif) * local + jump));
            }
        }
        normalize(&mut out);
        out
    }
}

/// Sparse updates of a direct index. NaN marks entries the current window
/// step has not visited, including for zero-weight candidate transitions.
struct RankedMasses {
    mass: Vec<f64>,
    active: Vec<usize>,
}

impl RankedMasses {
    fn new(n: usize) -> Self {
        Self { mass: vec![f64::NAN; n], active: Vec::new() }
    }

    fn reset(&mut self) {
        for i in self.active.drain(..) {
            self.mass[i] = f64::NAN;
        }
    }

    fn add(&mut self, rank: usize, weight: f64) {
        let mass = &mut self.mass[rank];
        if mass.is_nan() {
            self.active.push(rank);
            *mass = weight;
        } else {
            *mass += weight;
        }
    }

    fn get(&self, rank: usize) -> f64 {
        let mass = self.mass[rank];
        if mass.is_nan() { 0.0 } else { mass }
    }
}

/// A bit per destination records which ranks are reached by any fibre,
/// including zero-weight transitions. Only touched words and masses are reset.
struct PredictedMasses {
    mass: Vec<f64>,
    occupied: Vec<u64>,
    words: Vec<usize>,
}

impl PredictedMasses {
    fn new(n: usize) -> Self {
        Self { mass: vec![0.0; n], occupied: vec![0; n.div_ceil(64)], words: Vec::new() }
    }

    fn add(&mut self, rank: usize, weight: f64) {
        let word = rank / 64;
        let occupied = &mut self.occupied[word];
        if *occupied == 0 {
            self.words.push(word);
        }
        *occupied |= 1 << (rank % 64);
        self.mass[rank] += weight;
    }

    fn drain(&mut self, jump: f64, out: &mut Vec<State>) {
        self.words.sort_unstable();
        for index in self.words.drain(..) {
            let mut ranks = std::mem::take(&mut self.occupied[index]);
            while ranks != 0 {
                let rank = 64 * index + ranks.trailing_zeros() as usize;
                let mass = std::mem::take(&mut self.mass[rank]) + jump;
                out.push(State { id: rank as u64, mass, emission: 1.0 });
                ranks &= ranks - 1;
            }
        }
    }
}

struct Ranks {
    weights: Vec<usize>,
}

fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    (1..=k).fold(1u128, |value, i| value * (n - k + i) as u128 / i as u128) as usize
}

impl Ranks {
    fn new(codec: &Codec) -> Self {
        let weights = (0..codec.ploidy).flat_map(|i| {
            (0..codec.haps).map(move |hap| binomial(hap + i, i + 1))
        }).collect();
        Self { weights }
    }

    fn rank(&self, codec: &Codec, code: u64) -> usize {
        codec.copies(code).enumerate().map(|(i, hap)| self.weights[i * codec.haps + hap]).sum()
    }

}

/// The factorized deletion-fibre graph for a moderate multiset space.
/// A full edge matrix is never built, and larger spaces use sparse expansion.
struct Topology {
    codes: Vec<u64>,
    offsets: Vec<usize>,
    state_fibres: Vec<u32>,
    fibre_states: Vec<u32>,
    haps: usize,
}

impl Topology {
    fn new(codec: &Codec, total: usize) -> Self {
        let smaller = Codec::new(codec.haps, codec.ploidy - 1);
        let groups = num_states(codec.haps, codec.ploidy - 1);
        let state_ranks = Ranks::new(codec);
        let fibre_ranks = Ranks::new(&smaller);
        let mut codes = Vec::with_capacity(total);
        enumerate(codec, &mut Vec::new(), &mut codes);
        codes.sort_unstable();
        let mut offsets = Vec::with_capacity(total + 1);
        let mut state_fibres = Vec::with_capacity(total * codec.haps.min(codec.ploidy));
        for &code in &codes {
            offsets.push(state_fibres.len());
            codec.residuals(code, |fibre| {
                state_fibres.push(fibre_ranks.rank(&smaller, fibre) as u32);
            });
        }
        offsets.push(state_fibres.len());
        let mut fibres = Vec::with_capacity(groups);
        enumerate(&smaller, &mut Vec::new(), &mut fibres);
        fibres.sort_unstable();
        let mut fibre_states = Vec::with_capacity(groups * codec.haps);
        for code in fibres {
            codec.add_each(code, |state| {
                fibre_states.push(state_ranks.rank(codec, state) as u32);
            });
        }
        Self { codes, offsets, state_fibres, fibre_states, haps: codec.haps }
    }

    fn fibres(&self, rank: usize) -> &[u32] {
        &self.state_fibres[self.offsets[rank]..self.offsets[rank + 1]]
    }

    fn members(&self, index: usize) -> &[u32] {
        &self.fibre_states[index * self.haps..][..self.haps]
    }
}

fn topology(codec: &Codec, total: usize) -> Arc<Topology> {
    type Cached = Vec<((usize, usize), Arc<Topology>)>;
    static CACHE: OnceLock<Mutex<Cached>> = OnceLock::new();
    let shape = (codec.haps, codec.ploidy);
    let mut cached = CACHE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = cached.iter().position(|(key, _)| *key == shape) {
        let entry = cached.remove(i);
        let graph = Arc::clone(&entry.1);
        cached.push(entry);
        return graph;
    }
    let built = Arc::new(Topology::new(codec, total));
    if cached.len() == 4 {
        cached.remove(0);
    }
    cached.push((shape, Arc::clone(&built)));
    built
}

struct RankedTransition {
    topology: Arc<Topology>,
    groups: RankedMasses,
    predicted: PredictedMasses,
    later_mass: RankedMasses,
    prior: Option<Vec<f64>>,
}

impl RankedTransition {
    fn new(codec: &Codec, total: usize, prior: Option<CopyPrior>) -> Self {
        let topology = topology(codec, total);
        let prior = prior.map(|p| topology.codes.iter().map(|&code| p.weight(codec.copies(code))).collect());
        Self {
            topology,
            groups: RankedMasses::new(num_states(codec.haps, codec.ploidy - 1)),
            predicted: PredictedMasses::new(total),
            later_mass: RankedMasses::new(total),
            prior,
        }
    }

    fn predict(
        &mut self, prev: &Frame, switch: f64, unif: f64, total: usize, proposals: &[u64], out: &mut Vec<State>,
    ) {
        self.groups.reset();
        let graph = &self.topology;
        let denom = (graph.haps - 1) as f64;
        let local = switch * (1.0 - unif);
        let jump = switch * unif / total as f64;
        for state in &prev.states {
            let ids = graph.fibres(state.id as usize);
            let weight = state.mass / (ids.len() as f64 * denom) * local;
            for &i in ids {
                self.groups.add(i as usize, weight);
            }
        }
        for &i in &self.groups.active {
            let weight = self.groups.mass[i];
            for &j in graph.members(i) {
                self.predicted.add(j as usize, weight);
            }
        }
        for state in &prev.states {
            let value = &mut self.predicted.mass[state.id as usize];
            *value = (*value - local * state.mass / denom).max(0.0) + (1.0 - switch) * state.mass;
        }
        if jump > 0.0 {
            for &rank in proposals {
                self.predicted.add(rank as usize, 0.0);
            }
        }
        if let Some(prior) = self.prior.as_ref().filter(|_| jump > 0.0) {
            self.predicted.drain(0.0, out);
            for state in out {
                state.mass += switch * unif * prior[state.id as usize];
            }
        } else {
            self.predicted.drain(jump, out);
        }
    }

    fn backward(
        &mut self, current: &Frame, next: &Frame, beta: &[f64], switch: f64, unif: f64, total: usize,
    ) -> Vec<f64> {
        self.groups.reset();
        self.later_mass.reset();
        let graph = &self.topology;
        let mut sum = 0.0;
        for (state, &b) in next.states.iter().zip(beta) {
            let y = b * state.emission;
            sum += self.prior.as_ref().map_or(y, |prior| y * prior[state.id as usize]);
            self.later_mass.add(state.id as usize, y);
            if unif < 1.0 {
                for &i in graph.fibres(state.id as usize) {
                    self.groups.add(i as usize, y);
                }
            }
        }
        let mut jump = switch * unif * sum;
        if self.prior.is_none() {
            jump /= total as f64;
        }
        let local = switch * (1.0 - unif) / (graph.haps - 1) as f64;
        let mut result = Vec::with_capacity(current.states.len());
        for state in &current.states {
            let stay = self.later_mass.get(state.id as usize);
            let ids = graph.fibres(state.id as usize);
            let mass: f64 = ids.iter().map(|&i| self.groups.get(i as usize)).sum();
            result.push((1.0 - switch) * stay + local * (mass / ids.len() as f64 - stay).max(0.0) + jump);
        }
        normalize(&mut result);
        result
    }
}

enum Transition {
    Ranked(RankedTransition),
    Sparse(SparseTransition),
}

impl Transition {
    fn new(codec: &Codec, total: usize, prior: Option<CopyPrior>) -> Self {
        if codec.haps > 1 && total <= DENSE_INDEX_LIMIT {
            Self::Ranked(RankedTransition::new(codec, total, prior))
        } else {
            Self::Sparse(SparseTransition { prior, ..Default::default() })
        }
    }

    fn initial_mass(&self, codec: &Codec, id: u64, total: usize) -> f64 {
        let uniform = 1.0 / total as f64;
        match self {
            Self::Ranked(dense) => dense.prior.as_ref().map_or(uniform, |prior| prior[id as usize]),
            Self::Sparse(sparse) => sparse.prior.as_ref().map_or(uniform, |prior| prior.weight(codec.copies(id))),
        }
    }

    fn id(&self, code: u64) -> u64 {
        match self {
            Self::Ranked(dense) => dense.topology.codes.binary_search(&code).unwrap() as u64,
            Self::Sparse(_) => code,
        }
    }

    fn codebook(&self) -> Option<&[u64]> {
        match self {
            Self::Ranked(dense) => Some(&dense.topology.codes),
            Self::Sparse(_) => None,
        }
    }

    fn predict(
        &mut self, prev: &Frame, codec: &Codec, switch: f64, unif: f64, total: usize, proposals: &[u64],
        out: &mut Vec<State>,
    ) {
        match self {
            Self::Ranked(dense) if switch > 0.0 => dense.predict(prev, switch, unif, total, proposals, out),
            Self::Sparse(sparse) => sparse.predict(prev, codec, switch, unif, total, proposals, out),
            _ => out.extend(prev.states.iter().map(|s| State { emission: 1.0, ..*s })),
        }
    }

    fn backward(
        &mut self, current: &Frame, next: &Frame, beta: &[f64], codec: &Codec, switch: f64, unif: f64, total: usize,
    ) -> Vec<f64> {
        match self {
            Self::Ranked(dense) if switch > 0.0 => dense.backward(current, next, beta, switch, unif, total),
            Self::Sparse(sparse) => sparse.backward(current, next, beta, codec, switch, unif, total),
            _ => {
                let mut index = 0;
                let mut result = Vec::with_capacity(current.states.len());
                for state in &current.states {
                    while index < next.states.len() && next.states[index].id < state.id {
                        index += 1;
                    }
                    let stay = if index < next.states.len() && next.states[index].id == state.id {
                        beta[index] * next.states[index].emission
                    } else { 0.0 };
                    result.push(stay);
                }
                normalize(&mut result);
                result
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RankedWeight {
    id: u64,
    mass: f64,
}

fn rank_mass(a: &RankedWeight, b: &RankedWeight) -> std::cmp::Ordering {
    b.mass.total_cmp(&a.mass).then(a.id.cmp(&b.id))
}

/// Partition only the IDs and weights. A search over partial sums determines
/// the smallest prefix satisfying mass while never exceeding the capacity.
fn mass_prefix(mut weights: &mut [RankedWeight], mut cap: usize, mut target: f64) -> usize {
    let mut start = 0;
    while weights.len() > 1 {
        let midpoint = (weights.len() / 2).min(cap);
        let (higher, pivot, lower) = weights.select_nth_unstable_by(midpoint, rank_mass);
        let sum: f64 = higher.iter().map(|w| w.mass).sum();
        if sum >= target {
            weights = higher;
        } else if midpoint == cap {
            return start + cap;
        } else if sum + pivot.mass >= target {
            return start + midpoint + 1;
        } else {
            target -= sum + pivot.mass;
            start += midpoint + 1;
            cap -= midpoint + 1;
            weights = lower;
        }
    }
    start + weights.len().min(cap)
}

/// IEEE-754 exponents form monotonic buckets for positive weights. Bucket
/// totals localize the cutoff, so only the boundary bucket needs partitioning
/// by full precision weight and then by multiset ID.
fn retention_boundary(
    candidates: &[State], ranking: &mut Vec<RankedWeight>, capacity: usize, fraction: f64, total: f64,
) -> (RankedWeight, usize) {
    let mut cap = capacity;
    let mut target = total * fraction;
    ranking.clear();
    if candidates.len() >= 1024 {
        const EXPONENT_BINS: usize = 2048;
        let exponent = |mass: f64| (mass.to_bits() >> 52) as usize & (EXPONENT_BINS - 1);
        let mut counts = [0u32; EXPONENT_BINS];
        let mut weight = [0.0; EXPONENT_BINS];
        let mut highest = 0;
        for state in candidates {
            let bin = exponent(state.mass);
            counts[bin] += 1;
            weight[bin] += state.mass;
            highest = highest.max(bin);
        }
        let boundary = (0..=highest).rev().find(|&bin| {
            let count = counts[bin] as usize;
            if count == 0 {
                return false;
            }
            if count >= cap || (fraction < 1.0 && weight[bin] >= target) {
                return true;
            }
            cap -= count;
            target -= weight[bin];
            false
        });
        if let Some(bin) = boundary {
            ranking.extend(candidates.iter().filter_map(|state| {
                (exponent(state.mass) == bin).then_some(RankedWeight { id: state.id, mass: state.mass })
            }));
        } else {
            cap = capacity;
            target = total * fraction;
        }
    }
    if ranking.is_empty() {
        ranking.extend(candidates.iter().map(|state| RankedWeight { id: state.id, mass: state.mass }));
    }
    let kept = if fraction < 1.0 {
        mass_prefix(ranking, cap, target)
    } else {
        if ranking.len() > cap {
            ranking.select_nth_unstable_by(cap, rank_mass);
        }
        ranking.len().min(cap)
    };
    let boundary = *ranking[..kept].iter().max_by(|a, b| rank_mass(a, b)).unwrap();
    (boundary, capacity - cap + kept)
}

fn normalize(values: &mut [f64]) {
    let sum: f64 = values.iter().sum();
    if sum > 0.0 {
        for value in values {
            *value /= sum;
        }
    } else {
        let uniform = 1.0 / values.len() as f64;
        values.fill(uniform);
    }
}

fn convolve(row: &mut [f64], probs: impl Iterator<Item = f64>) {
    row.fill(0.0);
    row[0] = 1.0;
    for (j, q) in probs.enumerate() {
        for i in (1..=j + 1).rev() {
            row[i] = row[i] * (1.0 - q) + row[i - 1] * q;
        }
        row[0] *= 1.0 - q;
    }
}

struct Dosage<'a> {
    row: &'a [f32],
    like: &'a [f64],
    classes: Vec<usize>,
    pair_keys: Vec<usize>,
    prior: Vec<f64>,
    evidence: Vec<f64>,
    width: usize,
}

impl<'a> Dosage<'a> {
    fn new(row: &'a [f32], like: &'a [f64], codec: &Codec) -> Self {
        let width = codec.ploidy + 1;
        let mut values = Vec::with_capacity(3);
        let mut classes = Vec::with_capacity(row.len());
        for &q in row {
            let i = values.iter().position(|&v| q == v).unwrap_or(values.len());
            if i == values.len() {
                values.push(q);
            }
            if values.len() > 3 || (values.len() == 3 && codec.ploidy > 12) {
                return Self { row, like, classes: Vec::new(), pair_keys: Vec::new(),
                    prior: Vec::new(), evidence: Vec::new(), width };
            }
            classes.push(match i { 0 => 0, 1 => 1, _ => width });
        }
        let bins = if values.len() == 1 { 1 } else { width.pow((values.len() - 1) as u32) };
        let mut prior = vec![0.0; bins * width];
        let mut evidence = vec![0.0; bins];
        for key in 0..bins {
            let b = key % width;
            let c = key / width;
            if b + c > codec.ploidy {
                continue;
            }
            let p = &mut prior[key * width..][..width];
            let first = std::iter::repeat(f64::from(values[0])).take(codec.ploidy - b - c);
            let second = std::iter::repeat(f64::from(*values.get(1).unwrap_or(&0.0))).take(b);
            let third = std::iter::repeat(f64::from(*values.get(2).unwrap_or(&0.0))).take(c);
            convolve(p, first.chain(second).chain(third));
            evidence[key] = p.iter().zip(like).map(|(&p, &l)| p * l).sum();
        }
        let mut pair_keys = Vec::new();
        if codec.bits <= 4 && codec.haps > 1 {
            for pair in 0..(1 << (2 * codec.bits)) {
                let i = pair & codec.mask as usize;
                let j = pair >> codec.bits;
                pair_keys.push(classes.get(i).copied().unwrap_or_default() + classes.get(j).copied().unwrap_or_default());
            }
        }
        Self { row, like, classes, pair_keys, prior, evidence, width }
    }

    fn key(&self, mut code: u64, codec: &Codec) -> usize {
        if self.pair_keys.is_empty() {
            return codec.copies(code).map(|i| self.classes[i]).sum();
        }
        let mask = self.pair_keys.len() as u64 - 1;
        let mut key = 0;
        for _ in 0..codec.ploidy / 2 {
            key += self.pair_keys[(code & mask) as usize];
            code >>= 2 * codec.bits;
        }
        if codec.ploidy % 2 == 1 {
            key += self.classes[code as usize];
        }
        key
    }

    fn prior<'b>(&'b self, codec: &Codec, code: u64, scratch: &'b mut [f64]) -> (&'b [f64], f64) {
        if self.classes.is_empty() {
            convolve(scratch, codec.copies(code).map(|i| f64::from(self.row[i])));
            let ev = scratch.iter().zip(self.like).map(|(&p, &l)| p * l).sum();
            (scratch, ev)
        } else {
            let key = self.key(code, codec);
            (&self.prior[key * self.width..][..self.width], self.evidence[key])
        }
    }

    fn emission(&self, codec: &Codec, code: u64, scratch: &mut [f64]) -> f64 {
        if self.classes.is_empty() {
            self.prior(codec, code, scratch).1
        } else {
            self.evidence[self.key(code, codec)]
        }
    }
}

fn fragment_score(codec: &Codec, code: u64, fragment: &Fragment) -> f64 {
    let sum = codec.copies(code).map(|h| f64::from(fragment.probs[h])).sum::<f64>();
    (sum / codec.ploidy as f64).max(FRAGMENT_FLOOR)
}

pub struct BeamInputs<'a> {
    pub alt: &'a [f64],
    pub depth: &'a [f64],
    pub panel: &'a [f32],
    pub likelihood: &'a [f64],
    pub rho: &'a [f32],
    pub read: Option<ReadEm<'a>>,
    pub alpha_ibd: f64,
}

struct Beam<'a> {
    opts: BeamOptions,
    input: BeamInputs<'a>,
    read_panel: &'a [f32],
    codec: Codec,
    total: usize,
    guides: Guides,
    transition: Transition,
    candidates: Vec<State>,
    ranking: Vec<RankedWeight>,
}

impl Beam<'_> {
    fn site(&self, t: usize) -> Dosage<'_> {
        let h = self.opts.haps;
        let k = self.opts.ploidy + 1;
        Dosage::new(&self.input.panel[t * h..][..h], &self.input.likelihood[t * k..][..k], &self.codec)
    }

    fn step(&mut self, t: usize, prev: Option<&Frame>) -> (Frame, usize, f64) {
        let mut candidates = std::mem::take(&mut self.candidates);
        candidates.clear();
        if let Some(prev) = prev {
            self.transition.predict(
                prev, &self.codec, f64::from(self.input.rho[t]), self.opts.unif, self.total,
                self.guides.at(t), &mut candidates,
            );
        } else {
            candidates.extend(self.guides.initial.iter().map(|&code| State {
                id: code, mass: self.transition.initial_mass(&self.codec, code, self.total), emission: 1.0,
            }));
        }
        let examined = candidates.len();
        let opts = self.opts;
        let codec = &self.codec;
        let codebook = self.transition.codebook();
        let packed = |id| codebook.map_or(id, |codes| codes[id as usize]);
        let mut neutral = false;
        if let Some(input) = self.input.read {
            let fragments = input.reads.at(t);
            neutral = fragments.is_empty();
            if !neutral {
                let emission = |candidate: &mut State| {
                    let code = packed(candidate.id);
                    candidate.emission = fragments.iter().map(|f| fragment_score(codec, code, f)).product();
                };
                if opts.parallel && candidates.len() >= 4096 && fragments.len() > 1 {
                    candidates.par_iter_mut().with_min_len(1024).for_each(emission);
                } else {
                    candidates.iter_mut().for_each(emission);
                }
                if candidates.iter().all(|c| c.emission == 0.0) {
                    for candidate in &mut candidates {
                        let code = packed(candidate.id);
                        candidate.emission = fragments.iter().map(|f| fragment_score(codec, code, f).ln()).sum();
                    }
                    let peak = candidates.iter().map(|c| c.emission).fold(f64::NEG_INFINITY, f64::max);
                    for candidate in &mut candidates {
                        candidate.emission = (candidate.emission - peak).exp();
                    }
                }
            }
        } else {
            let dosage = self.site(t);
            if opts.parallel && candidates.len() >= 4096 {
                candidates.par_iter_mut().with_min_len(1024).for_each_init(
                    || vec![0.0; dosage.width],
                    |tmp, candidate| candidate.emission = dosage.emission(codec, packed(candidate.id), tmp),
                );
            } else {
                let mut tmp = vec![0.0; dosage.width];
                for candidate in &mut candidates {
                    candidate.emission = dosage.emission(codec, packed(candidate.id), &mut tmp);
                }
            }
        }
        let peak = if neutral { 1.0 } else { candidates.iter().map(|c| c.emission).fold(0.0, f64::max) };
        let normalizer = if peak >= f64::MIN_POSITIVE { 1.0 / peak } else { 0.0 };
        let scale = |emission| {
            if normalizer > 0.0 { emission * normalizer } else if peak > 0.0 { emission / peak } else { 1.0 }
        };
        let total: f64 = if neutral {
            candidates.iter().map(|candidate| candidate.mass).sum()
        } else if peak < 1e-200 {
            candidates.iter_mut().map(|candidate| {
                candidate.mass *= scale(candidate.emission);
                candidate.mass
            }).sum()
        } else {
            // The common emission scale does not affect retention. Only
            // the states kept for backward smoothing need the normalized value.
            candidates.iter_mut().map(|candidate| {
                candidate.mass *= candidate.emission;
                candidate.mass
            }).sum()
        };
        let mut states = if examined <= opts.capacity && opts.mass == 1.0 {
            candidates.clone()
        } else {
            let (boundary, count) = retention_boundary(
                &candidates, &mut self.ranking, opts.capacity, opts.mass, total,
            );
            let mut retained = Vec::with_capacity(count);
            retained.extend(candidates.iter().filter(|state| {
                state.mass > boundary.mass || (state.mass == boundary.mass && state.id <= boundary.id)
            }));
            retained
        };
        self.candidates = candidates;
        if codebook.is_none() {
            states.sort_unstable_by_key(|state| state.id);
        }
        let kept_mass: f64 = states.iter().map(|state| state.mass).sum();
        let retained = if total > 0.0 { (kept_mass / total).min(1.0) } else { 1.0 };
        if kept_mass > 0.0 {
            for state in &mut states {
                state.mass /= kept_mass;
                state.emission = scale(state.emission);
            }
        } else {
            let uniform = 1.0 / states.len() as f64;
            for state in &mut states {
                state.mass = uniform;
                state.emission = scale(state.emission);
            }
        }
        (Frame { states }, examined, retained)
    }

    fn record(&self, t: usize, frame: &Frame, gamma: &[f64], post: &mut [f32], stat: &mut [[f64; 2]]) {
        let dosage = self.site(t);
        let codes = self.transition.codebook();
        let packed = |id| codes.map_or(id, |all| all[id as usize]);
        let mut accum = vec![0.0; dosage.width];
        let mut accumulate = |p: &[f64], weight: f64, evidence: f64| {
            if evidence > 0.0 {
                for ((out, &p), &l) in accum.iter_mut().zip(p).zip(dosage.like) {
                    *out += weight * (p * l / evidence);
                }
            } else {
                for (out, &p) in accum.iter_mut().zip(p) {
                    *out += weight * p;
                }
            }
        };
        if dosage.classes.is_empty() {
            let mut tmp = vec![0.0; dosage.width];
            for (state, &weight) in frame.states.iter().zip(gamma) {
                let (p, evidence) = dosage.prior(&self.codec, packed(state.id), &mut tmp);
                accumulate(p, weight, evidence);
            }
        } else {
            let mut mass = vec![0.0; dosage.evidence.len()];
            for (state, &weight) in frame.states.iter().zip(gamma) {
                mass[dosage.key(packed(state.id), &self.codec)] += weight;
            }
            for (j, weight) in mass.into_iter().enumerate() {
                accumulate(&dosage.prior[j * dosage.width..][..dosage.width], weight, dosage.evidence[j]);
            }
        }
        normalize(&mut accum);
        for (out, p) in post.iter_mut().zip(accum) {
            *out = p as f32;
        }
        if !stat.is_empty() {
            self.record_em(t, frame, gamma, stat);
        }
    }

    fn record_em(&self, t: usize, frame: &Frame, gamma: &[f64], stat: &mut [[f64; 2]]) {
        let h = self.opts.haps;
        let codes = self.transition.codebook();
        let packed = |id| codes.map_or(id, |all| all[id as usize]);
        let mut weights = vec![0.0; h];
        if let Some(input) = self.input.read {
            for fragment in input.reads.at(t) {
                weights.fill(0.0);
                for (state, &g) in frame.states.iter().zip(gamma) {
                    let total = self.codec.copies(packed(state.id)).map(|j| f64::from(fragment.probs[j])).sum::<f64>();
                    if total > 0.0 {
                        let w = g / total;
                        for j in self.codec.copies(packed(state.id)) {
                            weights[j] += w * f64::from(fragment.probs[j]);
                        }
                    }
                }
                input.add_fragment(fragment, self.read_panel, &weights, stat);
            }
        } else if self.input.depth[t] > 0.0 {
            for (state, &g) in frame.states.iter().zip(gamma) {
                for j in self.codec.copies(packed(state.id)) {
                    weights[j] += g / self.opts.ploidy as f64;
                }
            }
            let row = &self.input.panel[t * h..][..h];
            let wa: f64 = row.iter().zip(&weights).map(|(&q, &w)| f64::from(q) * w).sum();
            let wr: f64 = row.iter().zip(&weights).map(|(&q, &w)| (1.0 - f64::from(q)) * w).sum();
            for (j, &w) in weights.iter().enumerate() {
                let q = f64::from(row[j]);
                let alt = self.input.alt[t] * w * q / wa.max(FRAGMENT_FLOOR);
                let ref_ = (self.input.depth[t] - self.input.alt[t]) * w * (1.0 - q) / wr.max(FRAGMENT_FLOOR);
                stat[t * h + j] = [alt, alt + ref_];
            }
        }
    }
}

pub struct BeamResult {
    pub post: Vec<f32>,
    pub em: Vec<[f64; 2]>,
    pub stats: [f64; 4],
}

pub fn run(
    mut opts: BeamOptions,
    input: BeamInputs<'_>,
    read_panel: &[f32],
    anchor_sites: &[usize],
    anchor_codes: &mut [u64],
    anchor_weights: &mut [f64],
    anchor_sizes: &mut [usize],
    frame_budget: usize,
) -> BeamResult {
    let sites = input.alt.len();
    let width = opts.ploidy + 1;
    let mut out = BeamResult {
        post: vec![0.0; sites * width],
        em: if opts.collect_em { vec![[0.0; 2]; sites * opts.haps] } else { Vec::new() },
        stats: [0.0, 0.0, 0.0, 1.0],
    };
    if sites == 0 {
        return out;
    }
    let codec = Codec::new(opts.haps, opts.ploidy);
    let total = num_states(opts.haps, opts.ploidy);
    let anchor_stride = opts.capacity;
    opts.capacity = opts.capacity.min(total);
    let mut guides = Guides::new(&codec, opts.capacity, total, input.panel, input.alt, input.depth, opts.unif);
    let prior = CopyPrior::new(codec.haps, codec.ploidy, input.alpha_ibd);
    if prior.is_some() && total > opts.capacity {
        let diagonal: Vec<_> = (0..codec.haps).map(|hap| codec.pack(&vec![hap; codec.ploidy])).collect();
        for guide in std::iter::once(&mut guides.initial).chain(&mut guides.proposals) {
            guide.extend_from_slice(&diagonal);
            guide.sort_unstable();
            guide.dedup();
        }
    }
    let transition = Transition::new(&codec, total, prior);
    for code in guides.initial.iter_mut().chain(guides.proposals.iter_mut().flatten()) {
        *code = transition.id(*code);
    }
    let mut beam = Beam {
        opts, input, read_panel, codec, total, guides, transition,
        candidates: Vec::new(), ranking: Vec::new(),
    };
    let span = if sites.saturating_mul(opts.capacity) <= frame_budget {
        sites
    } else {
        sites.isqrt().max(32)
    };
    let mut checkpoints = Vec::with_capacity(sites.div_ceil(span));
    let mut previous = None;
    let mut frames = Vec::new();
    let mut buffered = Some(Vec::new());
    let mut retained_cells = 0usize;
    for start in (0..sites).step_by(span) {
        checkpoints.push(previous.take());
        frames.clear();
        let end = sites.min(start + span);
        for t in start..end {
            let (frame, candidates, retained) =
                beam.step(t, frames.last().or(checkpoints.last().unwrap().as_ref()));
            let states = frame.states.len();
            retained_cells = retained_cells.saturating_add(states);
            out.stats[0] = out.stats[0].max(states as f64);
            out.stats[1] += states as f64;
            out.stats[2] = out.stats[2].max(candidates as f64);
            out.stats[3] = out.stats[3].min(retained);
            frames.push(frame);
            if retained_cells > frame_budget {
                // Fall back to bounded block replay when the actual retained
                // frames, rather than the theoretical cap, exceed the budget.
                buffered = None;
            }
        }
        previous = frames.last().cloned();
        if end < sites {
            if let Some(buffered) = &mut buffered {
                buffered.push(std::mem::take(&mut frames));
            }
        }
    }
    out.stats[1] /= sites as f64;
    let mut later: Option<Frame> = None;
    let mut beta = Vec::new();
    let mut next_anchor = anchor_sites.len();
    for (block, checkpoint) in checkpoints.into_iter().enumerate().rev() {
        let start = block * span;
        if frames.is_empty() {
            if let Some(buffered) = &mut buffered {
                frames = buffered.pop().unwrap();
            } else {
                for t in start..sites.min(start + span) {
                    let (frame, _, _) = beam.step(t, frames.last().or(checkpoint.as_ref()));
                    frames.push(frame);
                }
            }
        }
        for (offset, frame) in frames.drain(..).enumerate().rev() {
            let t = start + offset;
            beta = if let Some(next) = &later {
                beam.transition.backward(&frame, next, &beta, &beam.codec, f64::from(beam.input.rho[t + 1]), opts.unif, total)
            } else {
                vec![1.0; frame.states.len()]
            };
            let mut gamma: Vec<_> = frame.states.iter().zip(&beta).map(|(s, b)| s.mass * b).collect();
            normalize(&mut gamma);
            if next_anchor != 0 && anchor_sites[next_anchor - 1] == t {
                next_anchor -= 1;
                let n = gamma.len();
                anchor_sizes[next_anchor] = n;
                let offset = next_anchor * anchor_stride;
                for (dst, state) in anchor_codes[offset..offset + n].iter_mut().zip(&frame.states) {
                    *dst = beam.transition.codebook().map_or(state.id, |codes| codes[state.id as usize]);
                }
                anchor_weights[offset..offset + n].copy_from_slice(&gamma);
            }
            beam.record(t, &frame, &gamma, &mut out.post[t * width..][..width], &mut out.em);
            later = Some(frame);
        }
    }
    out
}




#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranked_fibres_match_packed_single_copy_candidates() {
        for (h, p) in [(3, 1), (4, 4), (2, 64)] {
            let codec = Codec::new(h, p);
            let total = num_states(h, p);
            let graph = Topology::new(&codec, total);
            let ranks = Ranks::new(&codec);
            for (rank, &code) in graph.codes.iter().enumerate() {
                assert_eq!(ranks.rank(&codec, code), rank);
                let mut neighbors: Vec<_> = graph.fibres(rank).iter().flat_map(|&i| {
                    graph.members(i as usize).iter().map(|&j| graph.codes[j as usize])
                }).collect();
                neighbors.sort_unstable();
                neighbors.dedup();
                assert_eq!(neighbors, codec.neighbors(&[code]));
            }
        }
    }

    #[test]
    fn mass_prefix_keeps_smallest_deterministic_prefix() {
        let mut candidates: Vec<_> = [0.15, 0.9, 0.1, 0.15, 0.4].into_iter().enumerate()
            .map(|(i, mass)| RankedWeight { id: i as u64, mass }).collect();
        let n = mass_prefix(&mut candidates, 5, 1.4);
        assert_eq!(n, 3);
        candidates.truncate(n);
        candidates.sort_unstable_by_key(|c| c.id);
        assert_eq!(candidates.into_iter().map(|c| c.id).collect::<Vec<_>>(), [0, 1, 4]);
        let mut capped: Vec<_> = [0.15, 0.9, 0.1, 0.15, 0.4].into_iter().enumerate()
            .map(|(i, mass)| RankedWeight { id: i as u64, mass }).collect();
        let n = mass_prefix(&mut capped, 2, 1.4);
        assert_eq!(n, 2);
        capped[..n].sort_unstable_by_key(|item| item.id);
        assert_eq!(capped[..n].iter().map(|item| item.id).collect::<Vec<_>>(), [1, 4]);
    }

    #[test]
    fn bucketed_retention_matches_full_sort_with_ties_and_zero_mass() {
        for (len, all_zero) in [(1000, false), (1024, false), (3072, false), (3072, true)] {
            let candidates: Vec<_> = (0..len).map(|i| {
                let mass = if all_zero || i % 31 == 0 {
                    0.0
                } else {
                    f64::from(1 + (i * 7) % 4) * 2.0f64.powi((i * 13 + i / 9) % 14 - 7)
                };
                State { id: (len - i) as u64, mass, emission: 1.0 }
            }).collect();
            let total: f64 = candidates.iter().map(|state| state.mass).sum();
            let mut ordered: Vec<_> = candidates.iter().map(|state| {
                RankedWeight { id: state.id, mass: state.mass }
            }).collect();
            ordered.sort_unstable_by(rank_mass);
            let mut ranking = Vec::new();
            for cap in [1, 7, 153, 1024, 4096] {
                for fraction in [0.0625, 0.5, 0.9765625, 0.999, 1.0] {
                    let mut sum = 0.0;
                    let limit = (len as usize).min(cap);
                    let count = if fraction == 1.0 { limit } else {
                        ordered[..limit].iter().position(|state| {
                            sum += state.mass;
                            sum >= total * fraction
                        }).map_or(limit, |idx| idx + 1)
                    };
                    let (boundary, kept) = retention_boundary(&candidates, &mut ranking, cap, fraction, total);
                    assert_eq!(kept, count, "count for {len} candidates, cap {cap}, fraction {fraction}");
                    assert_eq!(boundary.id, ordered[count - 1].id);
                }
            }
        }
    }

    #[test]
    fn checkpoint_replay_matches_buffered_smoothing() {
        let (sites, haps, ploidy, capacity) = (73, 5, 4, 40);
        let q: Vec<_> = (0..sites * haps).map(|i| if (i * 13 + i / 5) % 7 < 3 { 0.05 } else { 0.95 }).collect();
        let alt: Vec<_> = (0..sites).map(|i| (i % 3) as f64).collect();
        let d = vec![2.0; sites];
        let rho = vec![0.02; sites];
        let likelihood: Vec<_> = (0..sites * (ploidy + 1)).map(|i| 1.0 / (1 + i % 6) as f64).collect();
        let opts = BeamOptions { haps, ploidy, capacity, mass: 0.999, unif: 0.05, parallel: false, collect_em: true };
        let verify = |budget| {
            let inputs = BeamInputs {
                alt: &alt, depth: &d, panel: &q, likelihood: &likelihood, rho: &rho, read: None, alpha_ibd: 0.0,
            };
            let mut codes = vec![0; 3 * capacity];
            let mut weights = vec![0.0; 3 * capacity];
            let mut sizes = [0; 3];
            let result = run(opts, inputs, &q, &[0, 33, 72], &mut codes, &mut weights, &mut sizes, budget);
            (result.post, result.em, result.stats, codes, weights, sizes)
        };
        assert_eq!(verify(FRAME_BUDGET), verify(1));
    }
}
