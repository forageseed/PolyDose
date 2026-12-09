use std::ops::Range;

use rayon::prelude::*;

use crate::transition::Model;

const FLOOR: f32 = 1e-30;
const CHECKPOINT_SPAN: usize = 128;
const CLASS_CACHE_LIMIT: usize = 96 * 1024 * 1024;

struct Classes {
    high: Vec<u8>,
    table: Vec<f32>,
    idx: usize,
}

pub struct Panel<'a> {
    model: &'a Model,
    q: &'a [f32],
    classes: Vec<Option<Classes>>,
    codes: Vec<u8>,
    cache_complete: bool,
}

fn convolve(row: &mut [f32], probabilities: impl Iterator<Item = f32>) {
    row.fill(0.0);
    row[0] = 1.0;
    for (copy, probability) in probabilities.enumerate() {
        for dose in (1..=copy + 1).rev() {
            row[dose] = row[dose] * (1.0 - probability) + row[dose - 1] * probability;
        }
        row[0] *= 1.0 - probability;
    }
}

fn state_classes(model: &Model, alleles: &[u8], out: &mut [u8]) {
    if model.ploidy == 4 {
        for (v, copies) in out.iter_mut().zip(model.states.chunks_exact(4)) {
            *v = alleles[copies[0]] + alleles[copies[1]] + alleles[copies[2]] + alleles[copies[3]];
        }
    } else {
        for (v, copies) in out.iter_mut().zip(model.states.chunks_exact(model.ploidy)) {
            *v = copies.iter().map(|&h| alleles[h]).sum();
        }
    }
}

impl<'a> Panel<'a> {
    pub fn new(model: &'a Model, q: &'a [f32], parallel: bool) -> Self {
        let width = model.ploidy + 1;
        let mut classes = Vec::new();
        let mut binary = 0;
        for row in q.chunks_exact(model.haps) {
            // Common phased panels have just theta and 1-theta in a row.
            // Their dosage distribution only depends on the number of second alleles.
            let first = row[0];
            let other = row.iter().copied().find(|&p| p != first).unwrap_or(first);
            if model.ploidy <= u8::MAX as usize && row.iter().all(|&p| p == first || p == other) {
                let high = row.iter().map(|&p| u8::from(p != first)).collect::<Vec<_>>();
                let mut table = vec![0.0; width * width];
                for (d, probs) in table.chunks_exact_mut(width).enumerate() {
                    convolve(probs, (0..model.ploidy).map(|i| if i < d { other } else { first }));
                }
                classes.push(Some(Classes { high, table, idx: binary }));
                binary += 1;
            } else {
                classes.push(None);
            }
        }
        let cache_complete = binary.saturating_mul(model.len()) <= CLASS_CACHE_LIMIT;
        let mut codes = Vec::new();
        if cache_complete && binary > 0 {
            codes.resize(binary * model.len(), 0);
            let rows = classes.iter().flatten().collect::<Vec<_>>();
            if parallel {
                codes.par_chunks_exact_mut(model.len()).zip(rows.par_iter()).for_each(|(out, class)| {
                    state_classes(model, &class.high, out);
                });
            } else {
                for (out, class) in codes.chunks_exact_mut(model.len()).zip(rows) {
                    state_classes(model, &class.high, out);
                }
            }
        }
        Self { model, q, classes, codes, cache_complete }
    }

    pub fn row(&self, site: usize) -> &[f32] {
        &self.q[site * self.model.haps..(site + 1) * self.model.haps]
    }

    fn at<'s>(&'s self, site: usize, scratch: &'s mut [u8]) -> Site<'s> {
        if let Some(class) = &self.classes[site] {
            let codes = if self.cache_complete {
                &self.codes[class.idx * self.model.len()..(class.idx + 1) * self.model.len()]
            } else {
                state_classes(self.model, &class.high, scratch);
                scratch
            };
            Site::Binned { codes, table: &class.table }
        } else {
            Site::General(self.row(site))
        }
    }
}

enum Site<'a> {
    Binned { codes: &'a [u8], table: &'a [f32] },
    General(&'a [f32]),
}

fn dot(row: &[f32], likelihood: &[f32]) -> f32 {
    row.iter().zip(likelihood).map(|(&a, &b)| a * b).sum()
}

fn dot_precise(row: &[f32], likelihood: &[f32]) -> f64 {
    row.iter().zip(likelihood).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
}

fn add_conditioned(
    row: &[f32],
    likelihood: &[f32],
    mass: f64,
    accum: &mut [f64],
    unsupported: &mut [f64],
) {
    let approx = dot(row, likelihood);
    let normalizer = if approx < f32::MIN_POSITIVE {
        dot_precise(row, likelihood)
    } else {
        f64::from(approx)
    };
    let (out, weight) = if normalizer > 0.0 {
        (accum, mass / normalizer)
    } else {
        // Fragment messages can still support a state whose count model has no mass.
        (unsupported, mass)
    };
    for (sum, &p) in out.iter_mut().zip(row) {
        *sum += weight * f64::from(p);
    }
}

impl Site<'_> {
    fn emissions(
        &self,
        model: &Model,
        likelihood: &[f32],
        out: &mut [f32],
        dosage: &mut [f32],
        class_emissions: &mut [f32],
    ) {
        match self {
            Self::Binned { codes, table } => {
                for (value, row) in class_emissions.iter_mut().zip(table.chunks_exact(model.ploidy + 1)) {
                    *value = dot(row, likelihood);
                }
                for (value, &class) in out.iter_mut().zip(*codes) {
                    *value = class_emissions[class as usize];
                }
            }
            Self::General(q) => {
                for (value, state) in out.iter_mut().zip(model.states.chunks_exact(model.ploidy)) {
                    convolve(dosage, state.iter().map(|&h| q[h]));
                    *value = dot(dosage, likelihood);
                }
            }
        }
    }

    /// Rescale using the exact dot products of the float32 inputs when the
    /// entire prediction has tiny likelihood. Zero-prediction states cannot
    /// contribute to smoothing at this site or earlier.
    fn rescale_emissions(
        &self,
        model: &Model,
        likelihood: &[f32],
        predicted: &[f32],
        out: &mut [f32],
        dosage: &mut [f32],
        work: &mut [f64],
        class_mass: &mut [f64],
    ) {
        match self {
            Self::Binned { codes, table } => {
                for (value, row) in class_mass.iter_mut().zip(table.chunks_exact(model.ploidy + 1)) {
                    *value = dot_precise(row, likelihood);
                }
                for (value, &class) in work.iter_mut().zip(*codes) {
                    *value = class_mass[class as usize];
                }
            }
            Self::General(q) => {
                for (value, state) in work.iter_mut().zip(model.states.chunks_exact(model.ploidy)) {
                    convolve(dosage, state.iter().map(|&h| q[h]));
                    *value = dot_precise(dosage, likelihood);
                }
            }
        }
        let peak = predicted.iter().zip(work.iter_mut()).map(|(&prior, value)| {
            if prior == 0.0 {
                *value = 0.0;
            }
            *value
        }).fold(0.0, f64::max);
        if peak > 0.0 {
            for (value, &mass) in out.iter_mut().zip(work.iter()) {
                *value = (mass / peak) as f32;
            }
        } else {
            out.fill(0.0);
        }
    }

    fn posterior(
        &self,
        model: &Model,
        likelihood: &[f32],
        alpha: &[f32],
        beta: &[f32],
        out: &mut [f32],
        dosage: &mut [f32],
        accum: &mut [f64],
        class_mass: &mut [f64],
        unsupported: &mut [f64],
    ) -> bool {
        accum.fill(0.0);
        unsupported.fill(0.0);
        match self {
            Self::Binned { codes, table } => {
                class_mass.fill(0.0);
                for ((&a, &b), &class) in alpha.iter().zip(beta).zip(*codes) {
                    class_mass[class as usize] += f64::from(a) * f64::from(b);
                }
                for (&mass, row) in class_mass.iter().zip(table.chunks_exact(model.ploidy + 1)) {
                    add_conditioned(row, likelihood, mass, accum, unsupported);
                }
            }
            Self::General(q) => {
                for ((&a, &b), state) in alpha.iter().zip(beta).zip(model.states.chunks_exact(model.ploidy)) {
                    if a == 0.0 || b == 0.0 {
                        continue;
                    }
                    convolve(dosage, state.iter().map(|&h| q[h]));
                    let mass = f64::from(a) * f64::from(b);
                    add_conditioned(dosage, likelihood, mass, accum, unsupported);
                }
            }
        }
        let sum: f64 = accum.iter_mut().zip(likelihood).zip(unsupported.iter()).map(|((value, &lik), &prior)| {
            *value = *value * f64::from(lik) + prior;
            *value
        }).sum();
        if sum == 0.0 {
            return false;
        }
        for (value, &mass) in out.iter_mut().zip(accum.iter()) {
            *value = (mass / sum) as f32;
        }
        true
    }
}

pub struct Fragment {
    pub observations: Range<usize>,
    pub probs: Vec<f32>,
}

pub struct Reads {
    fragments: Vec<Vec<Fragment>>,
    site_scale: Option<Vec<f32>>,
}

impl Reads {
    pub fn new(
        haps: usize, q: &[f32], obs_ids: &[u64], sites: &[u64], alleles: &[u8], read_err: f32,
        errors: Option<&[f32]>,
    ) -> Self {
        let mut fragments: Vec<Vec<Fragment>> = (0..q.len() / haps).map(|_| Vec::new()).collect();
        let mut start = 0;
        while start < obs_ids.len() {
            let mut end = start + 1;
            while end < obs_ids.len() && obs_ids[end] == obs_ids[start] {
                end += 1;
            }
            let mut log_prob = vec![0.0; haps];
            for i in start..end {
                let error = errors.map_or(read_err, |e| e[i]);
                let row = &q[sites[i] as usize * haps..][..haps];
                for (log, &alt_prob) in log_prob.iter_mut().zip(row) {
                    let p = if alleles[i] == 1 { alt_prob } else { 1.0 - alt_prob };
                    *log += (p * (1.0 - error) + (1.0 - p) * error).max(FLOOR).ln();
                }
            }
            let max = log_prob.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for value in &mut log_prob {
                *value = (*value - max).exp();
            }
            let anchor = sites[start + (end - start) / 2] as usize;
            fragments[anchor].push(Fragment { observations: start..end, probs: log_prob });
            start = end;
        }
        Self { fragments, site_scale: None }
    }

    pub fn with_site_scale(mut self, scale: Option<&[f32]>) -> Self {
        self.site_scale = scale.map(|s| s.to_vec());
        self
    }

    pub fn at(&self, site: usize) -> &[Fragment] {
        &self.fragments[site]
    }

    fn emissions(&self, model: &Model, site: usize, out: &mut [f32]) {
        let fragments = self.at(site);
        if fragments.is_empty() {
            out.fill(1.0);
            return;
        }
        out.fill(0.0);
        for fragment in fragments {
            let p = &fragment.probs;
            for (value, copies) in out.iter_mut().zip(model.states.chunks_exact(model.ploidy)) {
                let summed: f32 = copies.iter().map(|&h| p[h]).sum();
                *value += (summed / model.ploidy as f32).max(FLOOR).ln();
            }
        }
        let max = out.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let scale = self.site_scale.as_ref().map_or(1.0, |s| s[site]);
        for value in out {
            *value = ((*value - max) * scale).exp();
        }
    }
}

#[derive(Clone, Copy)]
pub struct ReadEm<'a> {
    pub reads: &'a Reads,
    pub sites: &'a [u64],
    pub alleles: &'a [u8],
    pub read_err: f32,
    pub errors: Option<&'a [f32]>,
}

impl ReadEm<'_> {
    pub fn add_fragment(&self, fragment: &Fragment, q: &[f32], weights: &[f64], stat: &mut [[f64; 2]]) {
        let haps = weights.len();
        for i in fragment.observations.clone() {
            let error = f64::from(self.errors.map_or(self.read_err, |e| e[i]));
            let start = self.sites[i] as usize * haps;
            let (like_alt, like_ref) = if self.alleles[i] == 1 {
                (1.0 - error, error)
            } else {
                (error, 1.0 - error)
            };
            for h in 0..haps {
                let alt = f64::from(q[start + h]);
                let alt_evidence = alt * like_alt;
                let total = alt_evidence + (1.0 - alt) * like_ref;
                let conditional = if total > 0.0 { alt_evidence / total } else { alt };
                stat[start + h][0] += weights[h] * conditional;
                stat[start + h][1] += weights[h];
            }
        }
    }
}

/// Uniform multiset background with an optional mixture of single-pair and
/// fully paired copy states. Weights are normalized over the full state space.
pub struct CopyPrior {
    ordinary: f64,
    pair_scale: f64,
    paired: f64,
    ploidy: usize,
    units: usize,
}

impl CopyPrior {
    pub fn new(haps: usize, ploidy: usize, alpha: f64) -> Option<Self> {
        assert!((0.0..1.0).contains(&alpha));
        if alpha == 0.0 || haps == 1 || ploidy < 2 {
            return None;
        }
        let uniform = |copies| (1..=copies).map(|i| i as f64 / (haps - 1 + i) as f64).product::<f64>();
        let units = ploidy.div_ceil(2);
        let background = uniform(ploidy);
        let pairs = (ploidy * (ploidy - 1) / 2) as f64;
        let collision = 2.0 / (haps as f64 + 1.0);
        Some(Self {
            ordinary: (1.0 - alpha) * background,
            pair_scale: 0.5 * alpha * background / (pairs * collision),
            paired: 0.5 * alpha * uniform(units),
            ploidy,
            units,
        })
    }

    pub fn weight(&self, copies: impl Iterator<Item = usize>) -> f64 {
        let mut previous = usize::MAX;
        let mut run = 0;
        let mut pairs = 0;
        let mut odds = 0;
        let mut singleton_choices = 0;
        for hap in copies.chain(std::iter::once(usize::MAX)) {
            if hap == previous {
                pairs += run;
                run += 1;
            } else {
                let odd = run % 2;
                odds += odd;
                singleton_choices += odd * (run / 2 + 1);
                run = 1;
            }
            previous = hap;
        }
        let ordinary = self.ordinary + self.pair_scale * pairs as f64;
        if odds != self.ploidy % 2 {
            ordinary
        } else if odds == 0 {
            ordinary + self.paired
        } else {
            ordinary + self.paired * singleton_choices as f64 / self.units as f64
        }
    }

    pub fn exact(model: &Model, alpha: f64) -> Option<Vec<f32>> {
        Self::new(model.haps, model.ploidy, alpha).map(|prior| {
            model.states.chunks_exact(model.ploidy).map(|row| prior.weight(row.iter().copied()) as f32).collect()
        })
    }
}

#[derive(Clone, Copy)]
pub enum Mode<'a> {
    Site,
    Read(&'a Reads),
    ReadEm(ReadEm<'a>),
    Em { alt: &'a [f32], depth: &'a [f32] },
}

pub enum Output {
    Post(Vec<f32>),
    Em(Vec<[f64; 2]>),
}

/// Owns scratch space for one sample, with forward messages checkpointed between blocks.
struct Pass<'a> {
    panel: &'a Panel<'a>,
    likelihood: &'a [f32],
    rho: &'a [f32],
    batch: usize,
    sample: usize,
    unif: f32,
    prior: Option<&'a [f32]>,
    mode: Mode<'a>,
    prev: Vec<f32>,
    beta: Vec<f32>,
    scratch: Vec<f32>,
    weighted: Vec<f64>,
    margins: Vec<f64>,
    codes: Vec<u8>,
    dosage: Vec<f32>,
    class_emissions: Vec<f32>,
    dosage_accum: Vec<f64>,
    class_mass: Vec<f64>,
    unsupported: Vec<f64>,
    flat_likelihood: Vec<f32>,
    flat_beta: Vec<f32>,
    membership: Vec<f64>,
}

fn normalize(values: &mut [f32]) -> f64 {
    let normalizer: f64 = values.iter().map(|&v| f64::from(v)).sum();
    if normalizer >= f64::from(f32::MIN_POSITIVE) {
        let inv = (1.0 / normalizer) as f32;
        for value in values {
            *value *= inv;
        }
    } else if normalizer > 0.0 {
        for value in values {
            *value = (f64::from(*value) / normalizer) as f32;
        }
    }
    normalizer
}

fn normalize_product(left: &[f32], right: &[f32], out: &mut [f32]) -> bool {
    let normalizer = dot_precise(left, right);
    if normalizer == 0.0 {
        return false;
    }
    for ((value, &a), &b) in out.iter_mut().zip(left).zip(right) {
        *value = ((f64::from(a) * f64::from(b)) / normalizer) as f32;
    }
    true
}

fn transition(
    model: &Model, values: &[f32], out: &mut [f32], weighted: &mut [f64], margins: &mut [f64],
    rho: f32, unif: f32, forward: bool, prior: Option<&[f32]>,
) {
    let Some(prior) = prior.filter(|_| rho > 0.0 && unif > 0.0) else {
        model.transition(values, out, weighted, margins, rho, unif, forward);
        return;
    };
    // Split the existing one-copy kernel and the prior reset into two
    // stochastic kernels. This avoids subtracting a uniform f32 jump from
    // small probabilities when alpha is large.
    if unif < 1.0 {
        model.transition(values, out, weighted, margins, rho, 0.0, forward);
    } else {
        out.fill(0.0);
    }
    let retain = 1.0 - f64::from(unif);
    let stay = f64::from(unif) * (1.0 - f64::from(rho));
    let jump = f64::from(unif) * f64::from(rho);
    if forward {
        let mass = values.iter().map(|&value| f64::from(value)).sum::<f64>() * jump;
        for ((out, &value), &weight) in out.iter_mut().zip(values).zip(prior) {
            *out = (retain * f64::from(*out) + stay * f64::from(value) + mass * f64::from(weight)) as f32;
        }
    } else {
        let mass = dot_precise(prior, values) * jump;
        for (out, &value) in out.iter_mut().zip(values) {
            *out = (retain * f64::from(*out) + stay * f64::from(value) + mass) as f32;
        }
    }
}

impl Pass<'_> {
    fn forward(&mut self, t: usize, emissions: &mut [f32]) -> bool {
        let model = self.panel.model;
        let width = model.ploidy + 1;
        let start = (t * self.batch + self.sample) * width;
        let fragments = match self.mode {
            Mode::Read(reads) => Some(reads),
            Mode::ReadEm(input) => Some(input.reads),
            _ => None,
        };
        let likelihood = if fragments.is_none() { &self.likelihood[start..start + width] } else { &[] };
        match fragments {
            Some(reads) => reads.emissions(model, t, emissions),
            _ => self.panel.at(t, &mut self.codes).emissions(
                model, likelihood, emissions, &mut self.dosage, &mut self.class_emissions,
            ),
        }
        let rho = if t == 0 { 0.0 } else { self.rho[t] };
        transition(
            model, &self.prev, &mut self.scratch, &mut self.weighted, &mut self.margins, rho, self.unif, true, self.prior,
        );
        for ((value, &prediction), &likelihood) in self.prev.iter_mut().zip(&self.scratch).zip(emissions.iter()) {
            *value = prediction * likelihood;
        }
        if normalize(&mut self.prev) >= f64::from(f32::MIN_POSITIVE) {
            return true;
        }
        if fragments.is_none() {
            self.panel.at(t, &mut self.codes).rescale_emissions(
                model, likelihood, &self.scratch, emissions, &mut self.dosage,
                &mut self.weighted, &mut self.class_mass,
            );
        }
        if normalize_product(&self.scratch, emissions, &mut self.prev) {
            return true;
        }
        // The count (or fragment) observation is impossible on the current path.
        // Ignore it consistently in both passes.
        emissions.fill(1.0);
        self.prev.copy_from_slice(&self.scratch);
        normalize(&mut self.prev);
        false
    }

    fn backward(&mut self, t: usize, emissions: &[f32]) {
        if t == 0 {
            return;
        }
        for ((value, &beta), &emission) in self.scratch.iter_mut().zip(&self.beta).zip(emissions) {
            *value = beta * emission;
        }
        if !self.scratch.iter().any(|&v| v >= f32::MIN_POSITIVE)
            && !normalize_product(&self.beta, emissions, &mut self.scratch)
        {
            self.scratch.copy_from_slice(&self.beta);
        }
        transition(
            self.panel.model, &self.scratch, &mut self.beta, &mut self.weighted, &mut self.margins,
            self.rho[t], self.unif, false, self.prior,
        );
        normalize(&mut self.beta);
    }

    fn record(&mut self, t: usize, alpha: &[f32], supported: bool, out: &mut Output) {
        let model = self.panel.model;
        match out {
            Output::Post(post) => {
                let width = model.ploidy + 1;
                let start = (t * self.batch + self.sample) * width;
                let likelihood = if supported || matches!(self.mode, Mode::Read(_)) {
                    &self.likelihood[start..start + width]
                } else {
                    &self.flat_likelihood
                };
                let site = self.panel.at(t, &mut self.codes);
                let row = &mut post[t * width..(t + 1) * width];
                if !site.posterior(
                    model, likelihood, alpha, &self.beta, row, &mut self.dosage,
                    &mut self.dosage_accum, &mut self.class_mass, &mut self.unsupported,
                ) {
                    // Float32 forward and backward messages may have disjoint
                    // support after extremely contradictory sites.
                    site.posterior(
                        model, likelihood, alpha, &self.flat_beta, row, &mut self.dosage,
                        &mut self.dosage_accum, &mut self.class_mass, &mut self.unsupported,
                    );
                }
            }
            Output::Em(stat) => {
                if let Mode::ReadEm(input) = self.mode {
                    self.record_read_em(input, t, alpha, stat);
                    return;
                }
                let Mode::Em { alt, depth } = self.mode else { unreachable!() };
                let idx = t * self.batch + self.sample;
                if depth[idx] == 0.0 || !supported {
                    return;
                }
                self.membership.fill(0.0);
                let mut mass = 0.0;
                for ((&a, &b), copies) in alpha.iter().zip(&self.beta).zip(model.states.chunks_exact(model.ploidy)) {
                    let weight = f64::from(a) * f64::from(b);
                    mass += weight;
                    for &hap in copies {
                        self.membership[hap] += weight;
                    }
                }
                if mass == 0.0 {
                    return;
                }
                let q = self.panel.row(t);
                let scale = 1.0 / (model.ploidy as f64 * mass);
                let mut alt_mass = 0.0;
                let mut ref_mass = 0.0;
                for (&m, &p) in self.membership.iter().zip(q) {
                    alt_mass += m * f64::from(p);
                    ref_mass += m * (1.0 - f64::from(p));
                }
                let alt_scale = f64::from(alt[idx]) * scale / (scale * alt_mass).max(f64::from(FLOOR));
                let ref_scale = f64::from((depth[idx] - alt[idx]).max(0.0)) * scale / (scale * ref_mass).max(f64::from(FLOOR));
                for ((entry, &m), &p) in stat[t * model.haps..(t + 1) * model.haps]
                    .iter_mut().zip(&self.membership).zip(q)
                {
                    let alt_part = m * f64::from(p) * alt_scale;
                    let ref_part = m * (1.0 - f64::from(p)) * ref_scale;
                    *entry = [alt_part, alt_part + ref_part];
                }
            }
        }
    }
    fn record_read_em(&mut self, input: ReadEm<'_>, t: usize, alpha: &[f32], stat: &mut [[f64; 2]]) {
        let fragments = input.reads.at(t);
        if fragments.is_empty() {
            return;
        }
        let normalizer: f64 = alpha.iter().zip(&self.beta)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum();
        let model = self.panel.model;
        for fragment in fragments {
            self.membership.fill(0.0);
            for ((&a, &b), copies) in alpha.iter().zip(&self.beta).zip(model.states.chunks_exact(model.ploidy)) {
                let mass = if normalizer > 0.0 {
                    f64::from(a) * f64::from(b) / normalizer
                } else {
                    f64::from(a)
                };
                let total: f64 = copies.iter().map(|&hap| f64::from(fragment.probs[hap])).sum();
                if total > 0.0 {
                    let weight = mass / total;
                    for &hap in copies {
                        self.membership[hap] += weight * f64::from(fragment.probs[hap]);
                    }
                }
            }
            input.add_fragment(fragment, self.panel.q, &self.membership, stat);
        }
    }
}

pub fn run_sample(
    panel: &Panel<'_>,
    likelihood: &[f32],
    rho: &[f32],
    batch: usize,
    sample: usize,
    unif: f32,
    mode: Mode<'_>,
    anchor_sites: &[usize],
    anchor_post: &mut [f32],
    prior: Option<&[f32]>,
) -> Output {
    let model = panel.model;
    let states = model.len();
    let sites = rho.len();
    let width = model.ploidy + 1;
    let mut out = match mode {
        Mode::Em { .. } | Mode::ReadEm(_) => Output::Em(vec![[0.0; 2]; sites * model.haps]),
        _ => Output::Post(vec![0.0; sites * width]),
    };
    if sites == 0 {
        return out;
    }
    let uniform = 1.0f32 / states as f32;
    let mut pass = Pass {
        panel,
        likelihood,
        rho,
        batch,
        sample,
        unif,
        prior,
        mode,
        prev: prior.map_or_else(|| vec![uniform; states], <[f32]>::to_vec),
        beta: vec![uniform; states],
        scratch: vec![0.0; states],
        weighted: vec![0.0; states],
        margins: vec![0.0; model.groups()],
        codes: vec![0; states],
        dosage: vec![0.0; width],
        class_emissions: vec![0.0; width],
        dosage_accum: vec![0.0; width],
        class_mass: vec![0.0; width],
        unsupported: vec![0.0; width],
        flat_likelihood: vec![1.0; width],
        flat_beta: vec![1.0; states],
        membership: vec![0.0; model.haps],
    };
    let span = CHECKPOINT_SPAN.min(sites);
    let blocks = sites.div_ceil(span);
    let mut checkpoints = Vec::with_capacity((blocks - 1) * states);
    let mut emissions = vec![0.0; span * states];
    for t in 0..(blocks - 1) * span {
        pass.forward(t, &mut emissions[..states]);
        if (t + 1) % span == 0 {
            checkpoints.extend_from_slice(&pass.prev);
        }
    }

    let mut alpha = vec![0.0; span * states];
    let mut supported = vec![true; span];
    let mut next_anchor = anchor_sites.len();
    for block in (0..blocks).rev() {
        let start = block * span;
        let block_sites = span.min(sites - start);
        if block == 0 {
            if let Some(prior) = prior {
                pass.prev.copy_from_slice(prior);
            } else {
                pass.prev.fill(uniform);
            }
        } else {
            pass.prev.copy_from_slice(&checkpoints[(block - 1) * states..block * states]);
        }
        for (offset, support) in supported.iter_mut().take(block_sites).enumerate() {
            let cells = offset * states..(offset + 1) * states;
            *support = pass.forward(start + offset, &mut emissions[cells.clone()]);
            alpha[cells].copy_from_slice(&pass.prev);
        }
        for offset in (0..block_sites).rev() {
            let cells = offset * states..(offset + 1) * states;
            let t = start + offset;
            let alpha_t = &alpha[cells.clone()];
            if next_anchor != 0 && anchor_sites[next_anchor - 1] == t {
                next_anchor -= 1;
                let row = &mut anchor_post[next_anchor * states..(next_anchor + 1) * states];
                if !normalize_product(alpha_t, &pass.beta, row) {
                    // Match dosage calling when the two float32 messages have disjoint support.
                    row.copy_from_slice(alpha_t);
                    normalize(row);
                }
            }
            pass.record(t, alpha_t, supported[offset], &mut out);
            pass.backward(t, &emissions[cells]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{CopyPrior, Model};

    #[test]
    fn paired_prior_boosts_balanced_repeated_states() {
        let model = Model::new(2, 4);
        let weights = CopyPrior::exact(&model, 0.6).unwrap();
        // With two haplotypes, the three fully paired multisets have dosage
        // 0, 2 and 4. The one-pair component gives them different weights.
        let expected = [0.27, 0.125, 0.21, 0.125, 0.27];
        for (&actual, expected) in weights.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-7, "{actual} != {expected}");
        }
        for p in [3, 5, 6] {
            let model = Model::new(5, p);
            let weights = CopyPrior::exact(&model, 0.75).unwrap();
            assert!((weights.iter().map(|&v| f64::from(v)).sum::<f64>() - 1.0).abs() < 1e-7);
        }
    }
}
