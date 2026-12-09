//! Optional native engine for PolyDose. Python owns and validates the input buffers.
mod engine;
mod pruned;
mod transition;

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::engine::{run_sample, CopyPrior, Mode, Output, Panel, ReadEm, Reads};
use crate::pruned::{BeamInputs, BeamOptions};
use crate::transition::Model;

/// All raw pointers from Python refer to contiguous, correctly typed arrays.
/// Input data stays alive and immutable for each synchronous call.
unsafe fn input<'a, T>(ptr: *const T, size: usize) -> &'a [T] {
    if size == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, size) }
    }
}

unsafe fn read_errors<'a>(ptr: *const f32, size: usize) -> Option<&'a [f32]> {
    if ptr.is_null() {
        return None;
    }
    let errors = unsafe { input(ptr, size) };
    assert!(errors.iter().all(|error| (0.0..=1.0).contains(error)));
    Some(errors)
}

unsafe fn output<'a, T>(ptr: *mut T, size: usize) -> &'a mut [T] {
    if size == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, size) }
    }
}

fn caught(f: impl FnOnce()) -> i32 {
    if catch_unwind(AssertUnwindSafe(f)).is_ok() { 0 } else { 1 }
}

fn with_threads<T: Send>(threads: usize, f: impl FnOnce(bool) -> T + Send) -> T {
    if threads <= 1 {
        return f(false);
    }
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let pool = {
        let mut pools = POOLS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(pools.entry(threads).or_insert_with(|| {
            Arc::new(ThreadPoolBuilder::new().num_threads(threads).build().expect("Rayon thread pool"))
        }))
    };
    pool.install(|| f(true))
}

fn run_batch(
    model: &Model,
    q: &[f32],
    likelihood: &[f32],
    rho: &[f32],
    batch: usize,
    unif: f32,
    threads: usize,
    mode: Mode<'_>,
    anchor_sites: &[usize],
    anchor_post: &mut [f32],
    prior: Option<&[f32]>,
) -> Vec<Output> {
    with_threads(threads.min(batch), |parallel| {
        let panel = Panel::new(model, q, parallel);
        let run = |sample, out: &mut [f32]| {
            run_sample(&panel, likelihood, rho, batch, sample, unif, mode, anchor_sites, out, prior)
        };
        let stride = anchor_sites.len() * model.len();
        if stride == 0 {
            let without_anchors = |sample| run(sample, &mut []);
            if parallel {
                (0..batch).into_par_iter().map(without_anchors).collect()
            } else {
                (0..batch).map(without_anchors).collect()
            }
        } else if parallel {
            anchor_post.par_chunks_exact_mut(stride).enumerate().map(|(i, out)| run(i, out)).collect()
        } else {
            anchor_post.chunks_exact_mut(stride).enumerate().map(|(i, out)| run(i, out)).collect()
        }
    })
}

fn validate_anchors(anchor_sites: &[usize], sites: usize) {
    assert!(anchor_sites.windows(2).all(|pair| pair[0] < pair[1]));
    assert!(anchor_sites.last().map_or(true, |&site| site < sites));
}

#[no_mangle]
pub extern "C" fn pd_hmm_abi_version() -> u32 {
    3
}

/// The additional symbols leave the original ABI 3 caller contract intact.
#[no_mangle]
pub extern "C" fn pd_hmm_priors_abi_version() -> u32 {
    1
}

#[no_mangle]
pub extern "C" fn pd_hmm_create(haps: usize, ploidy: usize) -> *mut Model {
    if haps == 0 || ploidy == 0 {
        return std::ptr::null_mut();
    }
    catch_unwind(|| Box::into_raw(Box::new(Model::new(haps, ploidy)))).unwrap_or(std::ptr::null_mut())
}

/// # Safety
/// model must be a handle returned by pd_hmm_create, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_free(model: *mut Model) {
    if !model.is_null() {
        drop(unsafe { Box::from_raw(model) });
    }
}

/// # Safety
/// model is live. states addresses K*P usize cells disjoint from the model.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_copy_states(model: *const Model, states: *mut usize) {
    let model = unsafe { &*model };
    unsafe { output(states, model.states.len()) }.copy_from_slice(&model.states);
}

/// # Safety
/// model is live. q, rho, likelihood and post address S*H, S, S*B*(P+1)
/// and S*(P+1)*B cells respectively. anchor_sites has A sorted unique local
/// indices and anchor_post has B*A*K cells. Outputs cannot overlap inputs or
/// one another. With A=0 both anchor pointers may be null.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_site(
    model: *const Model,
    sites: usize,
    batch: usize,
    q: *const f32,
    rho: *const f32,
    likelihood: *const f32,
    unif: f32,
    threads: usize,
    post: *mut f32,
    anchor_sites: *const usize,
    anchors: usize,
    anchor_post: *mut f32,
) -> i32 {
    unsafe { pd_hmm_site_with_priors(model, sites, batch, q, rho, likelihood, unif, threads, post,
        anchor_sites, anchors, anchor_post, 0.0) }
}

/// # Safety
/// Same pointer contract as pd_hmm_site.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_site_with_priors(
    model: *const Model, sites: usize, batch: usize, q: *const f32, rho: *const f32,
    likelihood: *const f32, unif: f32, threads: usize, post: *mut f32, anchor_sites: *const usize,
    anchors: usize, anchor_post: *mut f32, alpha_ibd: f64,
) -> i32 {
    caught(|| {
        let model = unsafe { &*model };
        let width = model.ploidy + 1;
        let q = unsafe { input(q, sites * model.haps) };
        let rho = unsafe { input(rho, sites) };
        let likelihood = unsafe { input(likelihood, sites * batch * width) };
        let post = unsafe { output(post, sites * batch * width) };
        let anchor_sites = unsafe { input(anchor_sites, anchors) };
        validate_anchors(anchor_sites, sites);
        let anchor_post = unsafe { output(anchor_post, batch * anchors * model.len()) };
        let prior = CopyPrior::exact(model, alpha_ibd);
        let result = run_batch(model, q, likelihood, rho, batch, unif, threads, Mode::Site, anchor_sites, anchor_post, prior.as_deref());
        for (sample, item) in result.into_iter().enumerate() {
            let Output::Post(sample_post) = item else { unreachable!() };
            for (i, value) in sample_post.into_iter().enumerate() {
                post[i * batch + sample] = value;
            }
        }
    })
}

/// # Safety
/// model is live. q, rho, likelihood, alt and depth address S*H, S,
/// S*B*(P+1), S*B and S*B cells. num and den are disjoint S*H outputs.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_em(
    model: *const Model,
    sites: usize,
    batch: usize,
    q: *const f32,
    rho: *const f32,
    likelihood: *const f32,
    alt: *const f32,
    depth: *const f32,
    unif: f32,
    threads: usize,
    num: *mut f64,
    den: *mut f64,
) -> i32 {
    unsafe { pd_hmm_em_with_priors(model, sites, batch, q, rho, likelihood, alt, depth, unif, threads, num, den, 0.0) }
}

/// # Safety
/// Same pointer contract as pd_hmm_em.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_em_with_priors(
    model: *const Model, sites: usize, batch: usize, q: *const f32, rho: *const f32,
    likelihood: *const f32, alt: *const f32, depth: *const f32, unif: f32, threads: usize,
    num: *mut f64, den: *mut f64, alpha_ibd: f64,
) -> i32 {
    caught(|| {
        let model = unsafe { &*model };
        let cells = sites * model.haps;
        let q = unsafe { input(q, cells) };
        let rho = unsafe { input(rho, sites) };
        let likelihood = unsafe { input(likelihood, sites * batch * (model.ploidy + 1)) };
        let alt = unsafe { input(alt, sites * batch) };
        let depth = unsafe { input(depth, sites * batch) };
        let num = unsafe { output(num, cells) };
        let den = unsafe { output(den, cells) };
        num.fill(0.0);
        den.fill(0.0);
        let prior = CopyPrior::exact(model, alpha_ibd);
        let result = run_batch(model, q, likelihood, rho, batch, unif, threads, Mode::Em { alt, depth }, &[], &mut [], prior.as_deref());
        for item in result {
            let Output::Em(stat) = item else { unreachable!() };
            for ((n, d), [added_num, added_den]) in num.iter_mut().zip(den.iter_mut()).zip(stat) {
                *n += added_num;
                *d += added_den;
            }
        }
    })
}

/// # Safety
/// Same as pd_hmm_site with B=1, S*H read panel, and three observations-length
/// arrays. Every observation references a site in the provided panel.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_reads(
    model: *const Model,
    sites: usize,
    observations: usize,
    obs_frag: *const u64,
    obs_site: *const u64,
    obs_allele: *const u8,
    xr: *const f32,
    xs: *const f32,
    rho: *const f32,
    likelihood: *const f32,
    read_err: f32,
    unif: f32,
    post: *mut f32,
    anchor_sites: *const usize,
    anchors: usize,
    anchor_post: *mut f32,
) -> i32 {
    unsafe { pd_hmm_reads_with_priors(model, sites, observations, obs_frag, obs_site, obs_allele,
        xr, xs, rho, likelihood, read_err, unif, post, anchor_sites, anchors, anchor_post, 0.0, std::ptr::null()) }
}

/// # Safety
/// Same as pd_hmm_reads. A non-null errors pointer addresses observations f32 cells.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_reads_with_priors(
    model: *const Model, sites: usize, observations: usize, obs_frag: *const u64, obs_site: *const u64,
    obs_allele: *const u8, xr: *const f32, xs: *const f32, rho: *const f32, likelihood: *const f32,
    read_err: f32, unif: f32, post: *mut f32, anchor_sites: *const usize, anchors: usize,
    anchor_post: *mut f32, alpha_ibd: f64, errors: *const f32,
) -> i32 {
    unsafe {
        pd_hmm_reads_tempered(
            model, sites, observations, obs_frag, obs_site, obs_allele, xr, xs, rho, likelihood,
            read_err, unif, post, anchor_sites, anchors, anchor_post, alpha_ibd, errors, std::ptr::null(),
        )
    }
}

/// # Safety
/// Same as pd_hmm_reads_with_priors; non-null site_scale addresses `sites` f32 tempering weights.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_reads_tempered(
    model: *const Model, sites: usize, observations: usize, obs_frag: *const u64, obs_site: *const u64,
    obs_allele: *const u8, xr: *const f32, xs: *const f32, rho: *const f32, likelihood: *const f32,
    read_err: f32, unif: f32, post: *mut f32, anchor_sites: *const usize, anchors: usize,
    anchor_post: *mut f32, alpha_ibd: f64, errors: *const f32, site_scale: *const f32,
) -> i32 {
    caught(|| {
        let model = unsafe { &*model };
        let cells = sites * model.haps;
        let out_cells = sites * (model.ploidy + 1);
        let xr = unsafe { input(xr, cells) };
        let xs = unsafe { input(xs, cells) };
        let rho = unsafe { input(rho, sites) };
        let likelihood = unsafe { input(likelihood, out_cells) };
        let obs_frag = unsafe { input(obs_frag, observations) };
        let obs_site = unsafe { input(obs_site, observations) };
        let obs_allele = unsafe { input(obs_allele, observations) };
        let errors = unsafe { read_errors(errors, observations) };
        let scale = if site_scale.is_null() { None } else { Some(unsafe { input(site_scale, sites) }) };
        let post = unsafe { output(post, out_cells) };
        let anchor_sites = unsafe { input(anchor_sites, anchors) };
        validate_anchors(anchor_sites, sites);
        let anchor_post = unsafe { output(anchor_post, anchors * model.len()) };
        let panel = Panel::new(model, xs, false);
        let reads = Reads::new(model.haps, xr, obs_frag, obs_site, obs_allele, read_err, errors)
            .with_site_scale(scale);
        let prior = CopyPrior::exact(model, alpha_ibd);
        let Output::Post(sample_post) = run_sample(
            &panel, likelihood, rho, 1, 0, unif, Mode::Read(&reads), anchor_sites, anchor_post, prior.as_deref(),
        ) else { unreachable!() };
        post.copy_from_slice(&sample_post);
    })
}


/// Single-sample EM with latent origins for every observed fragment.
///
/// # Safety
/// model is live. q, rho and the observations address S*H, S and the specified
/// number of observations. All observations reference valid sites. num and den
/// each address S*H mutable f64 cells disjoint from each other and the inputs.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_em_reads(
    model: *const Model,
    sites: usize,
    observations: usize,
    obs_frag: *const u64,
    obs_site: *const u64,
    obs_allele: *const u8,
    q: *const f32,
    rho: *const f32,
    read_err: f32,
    unif: f32,
    num: *mut f64,
    den: *mut f64,
) -> i32 {
    unsafe { pd_hmm_em_reads_with_priors(model, sites, observations, obs_frag, obs_site, obs_allele,
        q, rho, read_err, unif, num, den, 0.0, std::ptr::null()) }
}

/// # Safety
/// Same as pd_hmm_em_reads. A non-null errors pointer addresses observations f32 cells.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_em_reads_with_priors(
    model: *const Model, sites: usize, observations: usize, obs_frag: *const u64, obs_site: *const u64,
    obs_allele: *const u8, q: *const f32, rho: *const f32, read_err: f32, unif: f32,
    num: *mut f64, den: *mut f64, alpha_ibd: f64, errors: *const f32,
) -> i32 {
    caught(|| {
        let model = unsafe { &*model };
        let cells = sites * model.haps;
        let q = unsafe { input(q, cells) };
        let rho = unsafe { input(rho, sites) };
        let obs_frag = unsafe { input(obs_frag, observations) };
        let obs_site = unsafe { input(obs_site, observations) };
        let obs_allele = unsafe { input(obs_allele, observations) };
        let errors = unsafe { read_errors(errors, observations) };
        let num = unsafe { output(num, cells) };
        let den = unsafe { output(den, cells) };
        let panel = Panel::new(model, q, false);
        let reads = Reads::new(model.haps, q, obs_frag, obs_site, obs_allele, read_err, errors);
        let mode = Mode::ReadEm(ReadEm { reads: &reads, sites: obs_site, alleles: obs_allele, read_err, errors });
        let prior = CopyPrior::exact(model, alpha_ibd);
        let Output::Em(stats) = run_sample(&panel, &[], rho, 1, 0, unif, mode, &[], &mut [], prior.as_deref())
            else { unreachable!() };
        for ((num, den), [alt, total]) in num.iter_mut().zip(den.iter_mut()).zip(stats) {
            *num = alt;
            *den = total;
        }
    })
}


/// Pruned inference for independent samples sharing one pair of panel matrices.
///
/// # Safety
/// alt, depth and rho address B*S, B*S and S cells. xs and xr address S*H
/// cells. likelihood and post address B*S*(P+1) cells. read_modes has B
/// entries and offsets has B+1 entries (first is zero, last is observations).
/// The observation arrays each have observations entries with in-range site
/// indices. anchor_sites has A sorted unique indices, anchor_codes and
/// anchor_weights address B*A*capacity cells, and anchor_sizes B*A cells.
/// With collect_em != 0, num and den each address B*S*H cells. stats
/// addresses B*4 f64 cells. Outputs must be disjoint from other buffers.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_pruned(
    sites: usize, haps: usize, ploidy: usize, batch: usize, capacity: usize, mass: f64, unif: f64,
    threads: usize, alt: *const f64, depth: *const f64, xs: *const f32, rho: *const f32,
    likelihood: *const f64, read_modes: *const u8, xr: *const f32, read_err: f32,
    observations: usize, offsets: *const usize, obs_frag: *const u64, obs_site: *const u64,
    obs_allele: *const u8, post: *mut f32, collect_em: u8, num: *mut f64, den: *mut f64,
    anchors: usize, anchor_sites: *const usize, anchor_codes: *mut u64,
    anchor_weights: *mut f64, anchor_sizes: *mut usize, stats: *mut f64,
) -> i32 {
    unsafe { pd_hmm_pruned_with_priors(sites, haps, ploidy, batch, capacity, mass, unif, threads, alt,
        depth, xs, rho, likelihood, read_modes, xr, read_err, observations, offsets, obs_frag, obs_site,
        obs_allele, post, collect_em, num, den, anchors, anchor_sites, anchor_codes, anchor_weights,
        anchor_sizes, stats, 0.0, std::ptr::null()) }
}

/// # Safety
/// Same as pd_hmm_pruned. A non-null errors pointer addresses observations f32 cells.
#[no_mangle]
pub unsafe extern "C" fn pd_hmm_pruned_with_priors(
    sites: usize, haps: usize, ploidy: usize, batch: usize, capacity: usize, mass: f64, unif: f64,
    threads: usize, alt: *const f64, depth: *const f64, xs: *const f32, rho: *const f32,
    likelihood: *const f64, read_modes: *const u8, xr: *const f32, read_err: f32,
    observations: usize, offsets: *const usize, obs_frag: *const u64, obs_site: *const u64,
    obs_allele: *const u8, post: *mut f32, collect_em: u8, num: *mut f64, den: *mut f64,
    anchors: usize, anchor_sites: *const usize, anchor_codes: *mut u64,
    anchor_weights: *mut f64, anchor_sizes: *mut usize, stats: *mut f64, alpha_ibd: f64, errors: *const f32,
) -> i32 {
    caught(|| {
        assert!(haps > 0 && ploidy > 0 && capacity > 0 && mass > 0.0 && mass <= 1.0);
        assert!((0.0..1.0).contains(&alpha_ibd));
        let cells = sites * haps;
        let out_cells = sites * (ploidy + 1);
        let alt = unsafe { input(alt, batch * sites) };
        let depth = unsafe { input(depth, batch * sites) };
        let panel = unsafe { input(xs, cells) };
        let rho = unsafe { input(rho, sites) };
        let likelihood = unsafe { input(likelihood, batch * out_cells) };
        let read_modes = unsafe { input(read_modes, batch) };
        let xr = unsafe { input(xr, cells) };
        let offsets = unsafe { input(offsets, batch + 1) };
        assert!(offsets[0] == 0 && offsets[batch] == observations);
        assert!(offsets.windows(2).all(|p| p[0] <= p[1]));
        let obs_frag = unsafe { input(obs_frag, observations) };
        let obs_site = unsafe { input(obs_site, observations) };
        let obs_allele = unsafe { input(obs_allele, observations) };
        let errors = unsafe { read_errors(errors, observations) };
        let post = unsafe { output(post, batch * out_cells) };
        let collect_em = collect_em != 0;
        let n_em = if collect_em { batch * cells } else { 0 };
        let num = unsafe { output(num, n_em) };
        let den = unsafe { output(den, n_em) };
        let anchor_sites = unsafe { input(anchor_sites, anchors) };
        validate_anchors(anchor_sites, sites);
        let stride = anchors * capacity;
        let anchor_codes = unsafe { output(anchor_codes, batch * stride) };
        let anchor_weights = unsafe { output(anchor_weights, batch * stride) };
        let anchor_sizes = unsafe { output(anchor_sizes, batch * anchors) };
        let stats = unsafe { output(stats, batch * 4) };
        let execute = |sample: usize, parallel: bool| {
            let indices = offsets[sample]..offsets[sample + 1];
            let (frag, loc, allele) = (
                &obs_frag[indices.clone()], &obs_site[indices.clone()], &obs_allele[indices.clone()],
            );
            let errors = errors.map(|e| &e[indices]);
            let reads = (read_modes[sample] != 0).then(|| Reads::new(haps, xr, frag, loc, allele, read_err, errors));
            let read = reads.as_ref().map(|reads| ReadEm { reads, sites: loc, alleles: allele, read_err, errors });
            let opts = BeamOptions { haps, ploidy, capacity, mass, unif, parallel, collect_em };
            let inputs = BeamInputs {
                alt: &alt[sample * sites..][..sites], depth: &depth[sample * sites..][..sites], panel,
                likelihood: &likelihood[sample * out_cells..][..out_cells], rho, read, alpha_ibd,
            };
            let mut codes = vec![0; stride];
            let mut weights = vec![0.0; stride];
            let mut sizes = vec![0; anchors];
            let result = pruned::run(
                opts, inputs, xr, anchor_sites, &mut codes, &mut weights, &mut sizes, pruned::FRAME_BUDGET,
            );
            (result, codes, weights, sizes)
        };
        let slots = if batch > 1 { threads.min(batch) } else { threads };
        let results: Vec<_> = with_threads(slots, |parallel| {
            if parallel && batch > 1 {
                (0..batch).into_par_iter().map(|i| execute(i, false)).collect()
            } else {
                (0..batch).map(|i| execute(i, parallel)).collect()
            }
        });
        for (i, (result, codes, weights, sizes)) in results.into_iter().enumerate() {
            post[i * out_cells..][..out_cells].copy_from_slice(&result.post);
            if collect_em {
                let n = &mut num[i * cells..][..cells];
                let d = &mut den[i * cells..][..cells];
                for ((n, d), [alt, total]) in n.iter_mut().zip(d).zip(result.em) {
                    *n = alt;
                    *d = total;
                }
            }
            anchor_codes[i * stride..][..stride].copy_from_slice(&codes);
            anchor_weights[i * stride..][..stride].copy_from_slice(&weights);
            anchor_sizes[i * anchors..][..anchors].copy_from_slice(&sizes);
            stats[i * 4..][..4].copy_from_slice(&result.stats);
        }
    })
}
