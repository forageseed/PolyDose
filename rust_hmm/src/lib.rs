//! Optional native engine for PolyDose. Python owns and validates the input buffers.
mod engine;
mod transition;

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::engine::{run_sample, Mode, Output, Panel, Reads};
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
) -> Vec<Output> {
    with_threads(threads.min(batch), |parallel| {
        let panel = Panel::new(model, q, parallel);
        let run = |sample, out: &mut [f32]| {
            run_sample(&panel, likelihood, rho, batch, sample, unif, mode, anchor_sites, out)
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
    2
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
        let result = run_batch(model, q, likelihood, rho, batch, unif, threads, Mode::Site, anchor_sites, anchor_post);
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
        let result = run_batch(model, q, likelihood, rho, batch, unif, threads, Mode::Em { alt, depth }, &[], &mut []);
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
        let post = unsafe { output(post, out_cells) };
        let anchor_sites = unsafe { input(anchor_sites, anchors) };
        validate_anchors(anchor_sites, sites);
        let anchor_post = unsafe { output(anchor_post, anchors * model.len()) };
        let panel = Panel::new(model, xs, false);
        let reads = Reads::new(model, xr, obs_frag, obs_site, obs_allele, read_err);
        let Output::Post(sample_post) = run_sample(
            &panel, likelihood, rho, 1, 0, unif, Mode::Read(&reads), anchor_sites, anchor_post,
        ) else { unreachable!() };
        post.copy_from_slice(&sample_post);
    })
}
