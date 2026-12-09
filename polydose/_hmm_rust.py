"""Load and call the optional structured Li–Stephens HMM engine via ctypes."""
from __future__ import annotations

import ctypes
import functools
import os
import sys
import weakref
from pathlib import Path
from typing import Sequence

import numpy as np

from .hmm import (
    DEFAULT_READ_ERR, DEFAULT_SEQ_ERR, DEFAULT_UNIF, _dosage_freq_logs, _fragment_site_scale,
    num_states, prepare_observations,
)
from .model_priors import _validate_alpha, phred_to_error

_ABI = 3
_PTR = ctypes.c_void_p
_SIZE = ctypes.c_size_t
_FLOAT = ctypes.c_float
_DOUBLE = ctypes.c_double
_BYTE = ctypes.c_uint8


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.pd_hmm_abi_version.argtypes = []
    lib.pd_hmm_abi_version.restype = ctypes.c_uint32
    abi = lib.pd_hmm_abi_version()
    if abi not in (2, _ABI):
        raise OSError(f"Incompatible PolyDose Rust HMM ABI in {lib._name}")
    lib.pd_hmm_create.argtypes = [_SIZE, _SIZE]
    lib.pd_hmm_create.restype = _PTR
    lib.pd_hmm_free.argtypes = [_PTR]
    lib.pd_hmm_free.restype = None
    lib.pd_hmm_copy_states.argtypes = [_PTR, _PTR]
    lib.pd_hmm_copy_states.restype = None
    lib.pd_hmm_site.argtypes = [_PTR, _SIZE, _SIZE, _PTR, _PTR, _PTR, _FLOAT, _SIZE, _PTR, _PTR, _SIZE, _PTR]
    lib.pd_hmm_em.argtypes = [
        _PTR, _SIZE, _SIZE, _PTR, _PTR, _PTR, _PTR, _PTR, _FLOAT, _SIZE, _PTR, _PTR,
    ]
    lib.pd_hmm_reads.argtypes = [
        _PTR, _SIZE, _SIZE, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _FLOAT, _FLOAT, _PTR,
        _PTR, _SIZE, _PTR,
    ]
    for method in (lib.pd_hmm_site, lib.pd_hmm_em, lib.pd_hmm_reads):
        method.restype = ctypes.c_int
    if abi >= 3:
        lib.pd_hmm_em_reads.argtypes = [
            _PTR, _SIZE, _SIZE, _PTR, _PTR, _PTR, _PTR, _PTR, _FLOAT, _FLOAT, _PTR, _PTR,
        ]
        lib.pd_hmm_em_reads.restype = ctypes.c_int
        lib.pd_hmm_pruned.argtypes = [
            _SIZE, _SIZE, _SIZE, _SIZE, _SIZE, _DOUBLE, _DOUBLE, _SIZE,
            _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _PTR, _FLOAT, _SIZE, _PTR, _PTR, _PTR, _PTR,
            _PTR, _BYTE, _PTR, _PTR, _SIZE, _PTR, _PTR, _PTR, _PTR, _PTR,
        ]
        lib.pd_hmm_pruned.restype = ctypes.c_int
    priors = getattr(lib, "pd_hmm_priors_abi_version", None)
    lib._priors_supported = False
    if abi >= 3 and priors is not None:
        priors.argtypes = []
        priors.restype = ctypes.c_uint32
        if priors() == 1:
            for name in ("site", "em", "reads", "em_reads", "pruned"):
                legacy = getattr(lib, f"pd_hmm_{name}")
                method = getattr(lib, f"pd_hmm_{name}_with_priors")
                extra = [_DOUBLE] if name in {"site", "em"} else [_DOUBLE, _PTR]
                method.argtypes = [*legacy.argtypes, *extra]
                method.restype = ctypes.c_int
            lib._priors_supported = True
    tempered = getattr(lib, "pd_hmm_reads_tempered", None)
    lib._tempered_reads_supported = False
    if tempered is not None and lib._priors_supported:
        tempered.argtypes = [*lib.pd_hmm_reads_with_priors.argtypes, _PTR]
        tempered.restype = ctypes.c_int
        lib._tempered_reads_supported = True
    return lib


@functools.lru_cache(maxsize=4)
def _load_library(override: str | None) -> ctypes.CDLL:
    module_dir = Path(__file__).resolve().parent
    if os.name == "nt":
        name = "polydose_hmm.dll"
    elif sys.platform == "darwin":
        name = "libpolydose_hmm.dylib"
    else:
        name = "libpolydose_hmm.so"
    candidates = (
        [Path(override).expanduser()] if override else [
            module_dir.parent / "rust_hmm" / "target" / "release" / name,
            module_dir / "bin" / name,
        ]
    )
    errors = []
    for path in candidates:
        try:
            return _configure(ctypes.CDLL(str(path.resolve())))
        except (OSError, AttributeError) as exc:
            errors.append(f"{path}: {exc}")
    raise OSError(
        "Could not load the Rust HMM. Build it with "
        "cargo build --release --manifest-path rust_hmm/Cargo.toml, "
        "or set POLYDOSE_HMM_LIB to the built library.\n" + "\n".join(errors)
    )


def rust_available() -> bool:
    """Return whether this process can load a compatible native library."""
    return rust_library_path() is not None


def rust_library_path() -> Path | None:
    """Return the path of the loaded native library, if available."""
    try:
        return Path(_load_library(os.getenv("POLYDOSE_HMM_LIB"))._name)
    except OSError:
        return None


def rust_abi_version() -> int | None:
    """Return the loaded Rust HMM ABI version, or None when unavailable."""
    try:
        lib = _load_library(os.getenv("POLYDOSE_HMM_LIB"))
        return int(lib.pd_hmm_abi_version())
    except OSError:
        return None


def rust_priors_available() -> bool:
    """Whether the loaded native library exports the optional model interface."""
    try:
        return _load_library(os.getenv("POLYDOSE_HMM_LIB"))._priors_supported
    except OSError:
        return False


def _array(value: np.ndarray, shape: tuple[int, ...], name: str, dtype=np.float32) -> np.ndarray:
    result = np.require(value, dtype=dtype, requirements=("C", "A"))
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    return result


def _probability_array(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = _array(value, shape, name)
    if not np.all(np.isfinite(result) & (result >= 0.0) & (result <= 1.0)):
        raise ValueError(f"{name} must contain finite probabilities in [0, 1]")
    return result


def _probability(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def _ptr(array: np.ndarray) -> int:
    return array.ctypes.data


def _native_call(lib, name, args, alpha_ibd, errors=None):
    alpha = _validate_alpha(alpha_ibd)
    if not alpha and errors is None:
        return getattr(lib, f"pd_hmm_{name}")(*args)
    if not lib._priors_supported:
        raise RuntimeError("Base qualities and alpha_ibd require a Rust HMM built with the model-priors interface")
    extra = (alpha,) if name in {"site", "em"} else (alpha, None if errors is None else _ptr(errors))
    return getattr(lib, f"pd_hmm_{name}_with_priors")(*args, *extra)


def _counts(alt: np.ndarray, depth: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.require(alt, dtype=np.float32, requirements=("C", "A"))
    if a.ndim != dim:
        raise ValueError(f"alt must be {dim}-dimensional")
    d = _array(depth, a.shape, "depth")
    if not np.all(np.isfinite(a) & np.isfinite(d) & (a >= 0.0) & (a <= d)):
        raise ValueError("Counts must be finite, with 0 <= alt <= depth")
    return a, d


def _likelihood(
    a: np.ndarray, d: np.ndarray, ploidy: int, seq_err: float, given: np.ndarray | None
) -> np.ndarray:
    sites, batch = a.shape
    width = ploidy + 1
    if given is not None:
        given = np.asarray(given, dtype=np.float32)
        if given.shape != (sites, width, batch):
            raise ValueError(f"likelihoods must have shape {(sites, width, batch)}")
        if not np.all(np.isfinite(given) & (given >= 0.0)):
            raise ValueError("likelihoods must be nonnegative and finite")
        return np.require(given.transpose(0, 2, 1), requirements=("C", "A"))

    err = _probability(seq_err, "seq_err")
    ref = d - a
    with np.errstate(divide="ignore", invalid="ignore"):
        log_alt, log_ref = _dosage_freq_logs(ploidy, err)
        ll = np.where(a[:, :, None] > 0, a[:, :, None] * log_alt, 0.0)
        ll += np.where(ref[:, :, None] > 0, ref[:, :, None] * log_ref, 0.0)
    peak = ll.max(axis=2, keepdims=True)
    if not np.all(np.isfinite(peak)):
        peak = np.where(np.isfinite(peak), peak, 0.0)
    return np.require(np.exp(ll - peak), dtype=np.float32, requirements=("C", "A"))


def _checked(status: int, method: str) -> None:
    if status:
        raise RuntimeError(f"Rust HMM {method} failed (status {status})")


class RustHMM:
    """Reusable immutable state space for exact site, fragment, and EM calculations."""

    def __init__(self, num_haps: int, ploidy: int) -> None:
        if int(num_haps) != num_haps or int(ploidy) != ploidy or min(num_haps, ploidy) < 1:
            raise ValueError("num_haps and ploidy must be positive integers")
        self._haps = int(num_haps)
        self._ploidy = int(ploidy)
        self._state_count = num_states(self._haps, self._ploidy)
        self._lib = _load_library(os.getenv("POLYDOSE_HMM_LIB"))
        self._handle = self._lib.pd_hmm_create(self._haps, self._ploidy)
        if not self._handle:
            raise RuntimeError("Rust HMM failed to construct its state space")
        weakref.finalize(self, self._lib.pd_hmm_free, self._handle)

    def __reduce__(self):
        raise TypeError("Create a new RustHMM in each process")

    @functools.cached_property
    def states(self) -> np.ndarray:
        """Lexicographic state rows matching the state axis of anchor posteriors."""
        rows = np.empty((self._state_count, self._ploidy), dtype=np.uintp)
        self._lib.pd_hmm_copy_states(self._handle, _ptr(rows))
        rows.setflags(write=False)
        return rows

    def _anchor_buffers(self, anchor_sites, sites: int, batch: int):
        anchors = np.asarray(anchor_sites)
        if anchors.ndim != 1 or (
            anchors.size and (not np.issubdtype(anchors.dtype, np.integer)
                              or np.any(anchors < 0) or np.any(anchors >= sites))
        ):
            raise ValueError("anchor_sites must contain one-dimensional integer indices within the window")
        anchors = np.require(anchors, dtype=np.uintp, requirements=("C", "A"))
        restore = None
        if np.any(anchors[1:] <= anchors[:-1]):
            anchors, restore = np.unique(anchors, return_inverse=True)
        smoothed = np.empty((batch, len(anchors), self._state_count), dtype=np.float32)
        return anchors, smoothed, restore

    def call_site(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        xs: np.ndarray,
        rho: np.ndarray,
        *,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        threads: int = 1,
        anchor_sites: Sequence[int] | np.ndarray | None = None,
        alpha_ibd: float | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return dosage posteriors, plus (samples, anchors, states) when requested."""
        a, d = _counts(alt, depth, 2)
        sites, batch = a.shape
        q = _probability_array(xs, (sites, self._haps), "xs")
        switching = _probability_array(rho, (sites,), "rho")
        likelihood = _likelihood(a, d, self._ploidy, seq_err, likelihoods)
        out = np.empty((sites, self._ploidy + 1, batch), dtype=np.float32)
        args = (None, 0, None)
        if anchor_sites is not None:
            anchors, smoothed, restore = self._anchor_buffers(anchor_sites, sites, batch)
            args = (_ptr(anchors), len(anchors), _ptr(smoothed))
        _checked(_native_call(self._lib, "site", (
            self._handle, sites, batch, _ptr(q), _ptr(switching), _ptr(likelihood),
            _probability(unif, "unif"), max(1, int(threads)), _ptr(out), *args,
        ), alpha_ibd), "site calling")
        if anchor_sites is not None:
            return out, smoothed if restore is None else smoothed[:, restore, :]
        return out

    def em_batch(
        self,
        alt: np.ndarray,
        depth: np.ndarray,
        q: np.ndarray,
        rho: np.ndarray,
        *,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        threads: int = 1,
        alpha_ibd: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the assigned alt counts and total counts for each panel entry."""
        a, d = _counts(alt, depth, 2)
        sites, batch = a.shape
        panel = _probability_array(q, (sites, self._haps), "q")
        switching = _probability_array(rho, (sites,), "rho")
        likelihood = _likelihood(a, d, self._ploidy, seq_err, likelihoods)
        num = np.empty((sites, self._haps), dtype=np.float64)
        den = np.empty_like(num)
        _checked(_native_call(self._lib, "em", (
            self._handle, sites, batch, _ptr(panel), _ptr(switching), _ptr(likelihood),
            _ptr(a), _ptr(d), _probability(unif, "unif"), max(1, int(threads)), _ptr(num), _ptr(den),
        ), alpha_ibd), "EM batch")
        return num, den

    def call_reads(
        self,
        obs_frag: np.ndarray,
        obs_site_local: np.ndarray,
        obs_allele: np.ndarray,
        alt: np.ndarray,
        depth: np.ndarray,
        xr: np.ndarray,
        xs: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        seq_err: float = DEFAULT_SEQ_ERR,
        unif: float = DEFAULT_UNIF,
        likelihoods: np.ndarray | None = None,
        anchor_sites: Sequence[int] | np.ndarray | None = None,
        qual: np.ndarray | None = None,
        alpha_ibd: float | None = None,
        frag_rho: float = 0.0,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return dosage posteriors, plus (anchors, states) when requested."""
        a, d = _counts(alt, depth, 1)
        sites = a.size
        x_read = _probability_array(xr, (sites, self._haps), "xr")
        x_site = _probability_array(xs, (sites, self._haps), "xs")
        switching = _probability_array(rho, (sites,), "rho")
        obs = prepare_observations(obs_frag, obs_site_local, obs_allele, sites, qual=qual)
        frag, loc, allele = obs[:3]
        errors = phred_to_error(obs[3]).astype(np.float32) if qual is not None else None
        given = None
        if likelihoods is not None:
            likelihoods = np.asarray(likelihoods)
            if likelihoods.ndim != 2:
                raise ValueError(f"likelihoods must have shape {(sites, self._ploidy + 1)}")
            given = likelihoods[:, :, None]
        likelihood = _likelihood(a[:, None], d[:, None], self._ploidy, seq_err, given)
        out = np.empty((sites, self._ploidy + 1), dtype=np.float32)
        args = (None, 0, None)
        if anchor_sites is not None:
            anchors, smoothed, restore = self._anchor_buffers(anchor_sites, sites, 1)
            args = (_ptr(anchors), len(anchors), _ptr(smoothed))
        site_scale = _fragment_site_scale(d, frag_rho)
        call_args = (
            self._handle, sites, frag.size, _ptr(frag), _ptr(loc), _ptr(allele), _ptr(x_read),
            _ptr(x_site), _ptr(switching), _ptr(likelihood), _probability(read_err, "read_err"),
            _probability(unif, "unif"), _ptr(out), *args,
        )
        if site_scale is not None:
            if not getattr(self._lib, "_tempered_reads_supported", False):
                raise RuntimeError("Tempered fragment calling requires rebuilding the PolyDose Rust HMM library")
            scale_arr = _array(site_scale, (sites,), "site_scale")
            status = self._lib.pd_hmm_reads_tempered(
                *call_args, _validate_alpha(alpha_ibd), None if errors is None else _ptr(errors), _ptr(scale_arr),
            )
            _checked(status, "tempered fragment calling")
        else:
            _checked(_native_call(self._lib, "reads", call_args, alpha_ibd, errors), "fragment calling")
        if anchor_sites is not None:
            return out, smoothed[0] if restore is None else smoothed[0, restore, :]
        return out

    def em_reads(
        self,
        obs_frag: np.ndarray,
        obs_site_local: np.ndarray,
        obs_allele: np.ndarray,
        q: np.ndarray,
        rho: np.ndarray,
        *,
        read_err: float = DEFAULT_READ_ERR,
        unif: float = DEFAULT_UNIF,
        qual: np.ndarray | None = None,
        alpha_ibd: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return expected ALT and total counts from latent fragment origins and alleles."""
        if self._lib.pd_hmm_abi_version() < 3:
            raise RuntimeError("Fragment EM requires the PolyDose Rust HMM ABI 3")
        switching = np.asarray(rho)
        if switching.ndim != 1:
            raise ValueError("rho must be one-dimensional")
        sites = len(switching)
        panel = _probability_array(q, (sites, self._haps), "q")
        switching = _probability_array(switching, (sites,), "rho")
        obs = prepare_observations(obs_frag, obs_site_local, obs_allele, sites, qual=qual)
        frag, loc, allele = obs[:3]
        errors = phred_to_error(obs[3]).astype(np.float32) if qual is not None else None
        num = np.empty(panel.shape, dtype=np.float64)
        den = np.empty_like(num)
        _checked(_native_call(self._lib, "em_reads", (
            self._handle, sites, frag.size, _ptr(frag), _ptr(loc), _ptr(allele), _ptr(panel), _ptr(switching),
            _probability(read_err, "read_err"), _probability(unif, "unif"), _ptr(num), _ptr(den),
        ), alpha_ibd, errors), "fragment EM")
        return num, den


def call_rust_beam(
    alt: np.ndarray,
    depth: np.ndarray,
    xs: np.ndarray,
    rho: np.ndarray,
    ploidy: int,
    *,
    seq_err: float = DEFAULT_SEQ_ERR,
    unif: float = DEFAULT_UNIF,
    beam_max_states: int = 4096,
    beam_mass: float = 0.999,
    likelihoods: np.ndarray | None = None,
    obs: tuple[np.ndarray, np.ndarray, np.ndarray] | Sequence[tuple[np.ndarray, ...] | None] | None = None,
    xr: np.ndarray | None = None,
    read_err: float = DEFAULT_READ_ERR,
    threads: int = 1,
    stats: dict | Sequence[dict] | None = None,
    state_posteriors: dict | Sequence[dict] | None = None,
    collect_em: bool = False,
    qual: np.ndarray | Sequence[np.ndarray | None] | None = None,
    alpha_ibd: float | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return active-state posteriors for counts of shape [S] or [S,B].

    In a batch, provide a sequence of fragment observations (or None) and
    optional quality arrays, stat and SV mappings in sample order. All SV mappings request
    the same local positions. Rayon schedules independent samples. EM
    sufficient statistics are summed across samples.
    """
    from .hmm_pruned import _site_likelihoods

    lib = _load_library(os.getenv("POLYDOSE_HMM_LIB"))
    if lib.pd_hmm_abi_version() < 3:
        raise RuntimeError("Native beam inference requires the PolyDose Rust HMM ABI 3")
    panel = np.require(xs, dtype=np.float32, requirements=("C", "A"))
    if panel.ndim != 2 or not panel.shape[1] or int(ploidy) != ploidy or ploidy <= 0:
        raise ValueError("xs must have shape [S,H] with positive H and ploidy")
    sites, haps = panel.shape
    ploidy = int(ploidy)
    if haps > 1 and ploidy * (haps - 1).bit_length() > 64:
        raise ValueError("Beam state encoding exceeds 64 bits; use fewer candidate haplotypes")
    if beam_max_states < 1 or int(beam_max_states) != beam_max_states or not 0.0 < beam_mass <= 1.0:
        raise ValueError("beam_max_states must be positive and beam_mass must be in (0, 1]")
    panel = _probability_array(panel, (sites, haps), "xs")
    switching = _probability_array(rho, (sites,), "rho")
    a, d = np.asarray(alt), np.asarray(depth)
    single = a.ndim == 1
    if a.ndim not in (1, 2) or a.shape != d.shape or a.shape[0] != sites:
        raise ValueError("Counts must have matching [S] or [S,B] shapes")
    batch = 1 if single else a.shape[1]
    a = _array(a.reshape(sites, batch).T, (batch, sites), "alt", dtype=np.float64)
    d = _array(d.reshape(sites, batch).T, (batch, sites), "depth", dtype=np.float64)
    if not np.all(np.isfinite(a) & np.isfinite(d) & (a >= 0.0) & (a <= d)):
        raise ValueError("Counts must be finite, with 0 <= alt <= depth")
    shape = (sites, ploidy + 1)
    if likelihoods is None:
        err = _probability(seq_err, "seq_err")
        like = np.empty((batch, *shape), dtype=np.float64)
        for i in range(batch):
            like[i] = _site_likelihoods(a[i], d[i], ploidy, err)
    else:
        like = _array(likelihoods, shape if single else (*shape, batch), "likelihoods", dtype=np.float64)
        if not np.all(np.isfinite(like) & (like >= 0.0)):
            raise ValueError("likelihoods must be nonnegative and finite")
        like = np.ascontiguousarray(np.moveaxis(like.reshape(*shape, batch), 2, 0))
    like = np.maximum(like, np.finfo(np.float64).tiny)

    observations = [obs] if single else ([None] * batch if obs is None else obs)
    if len(observations) != batch:
        raise ValueError("Expected one observation tuple per sample")
    qualities = [qual] if single else ([None] * batch if qual is None else qual)
    if len(qualities) != batch:
        raise ValueError("Expected one quality array or None per sample")
    if any(row is None and quality is not None for row, quality in zip(observations, qualities)):
        raise ValueError("qual requires fragment observations")
    xr = _probability_array(panel if xr is None else xr, (sites, haps), "xr")
    read_modes = np.asarray([int(row is not None) for row in observations], dtype=np.uint8)
    prepared = [prepare_observations(*row, sites, qual=quality) if row is not None else None
                for row, quality in zip(observations, qualities)]
    lengths = [0 if row is None else len(row[0]) for row in prepared]
    offsets = np.cumsum([0, *lengths], dtype=np.uintp)
    active = [row for row in prepared if row is not None]
    observations = []
    for j, dtype in enumerate((np.uint64, np.uint64, np.uint8)):
        observations.append(np.concatenate([row[j] for row in active]) if active else np.empty(0, dtype=dtype))
    frag, loc, allele = observations
    errors = None
    if any(len(row) == 4 for row in active):
        errors = np.concatenate([
            phred_to_error(row[3]).astype(np.float32) if len(row) == 4 else np.full(len(row[0]), read_err, dtype=np.float32)
            for row in active
        ])

    anchors = np.empty(0, dtype=np.uintp)
    mappings = [state_posteriors] if single else state_posteriors
    if mappings is not None and any(mapping is not None for mapping in mappings):
        if len(mappings) != batch or any(mapping is None for mapping in mappings):
            raise ValueError("Expected one anchor mapping per sample")
        keys = np.asarray(tuple(mappings[0]))
        if keys.size and (
            not np.issubdtype(keys.dtype, np.integer) or np.any((keys < 0) | (keys >= sites))
        ):
            raise ValueError("state_posterior keys must be valid local site indices")
        anchors = np.sort(keys.astype(np.uintp))
        if any(set(mapping) != set(anchors) for mapping in mappings):
            raise ValueError("Batched anchor mappings must request the same sites")
    total = num_states(haps, ploidy)
    capacity = min(int(beam_max_states), total)
    codes = np.empty((batch, len(anchors), capacity), dtype=np.uint64)
    weights = np.empty(codes.shape, dtype=np.float64)
    sizes = np.empty(codes.shape[:2], dtype=np.uintp)
    raw_stats = np.empty((batch, 4), dtype=np.float64)
    posterior = np.empty((batch, *shape), dtype=np.float32)
    em = (0, None, None)
    if collect_em:
        num = np.empty((batch, *panel.shape), dtype=np.float64)
        den = np.empty_like(num)
        em = (1, _ptr(num), _ptr(den))
    _checked(_native_call(lib, "pruned", (
        sites, haps, ploidy, batch, capacity, beam_mass, _probability(unif, "unif"), max(1, int(threads)),
        _ptr(a), _ptr(d), _ptr(panel), _ptr(switching), _ptr(like), _ptr(read_modes), _ptr(xr),
        _probability(read_err, "read_err"), len(frag), _ptr(offsets), _ptr(frag), _ptr(loc), _ptr(allele),
        _ptr(posterior), *em, len(anchors), _ptr(anchors), _ptr(codes), _ptr(weights), _ptr(sizes), _ptr(raw_stats),
    ), alpha_ibd, errors), "beam inference")
    if len(anchors):
        bits = max(1, (haps - 1).bit_length())
        shifts = np.arange(ploidy, dtype=np.uint64) * bits
        mask = np.uint64((1 << bits) - 1)
        for sample, mapping in enumerate(mappings):
            for i, t in enumerate(anchors):
                size = int(sizes[sample, i])
                states = ((codes[sample, i, :size, None] >> shifts) & mask).astype(np.intp)
                mapping[int(t)] = (states, weights[sample, i, :size].copy())
    if stats is not None:
        destinations = [stats] if single else stats
        if len(destinations) != batch:
            raise ValueError("Expected one stats mapping per sample")
        for dest, (peak, mean, candidates, retained) in zip(destinations, raw_stats):
            dest.update(total_states=total, peak_states=int(peak), mean_states=float(mean),
                        peak_candidates=int(candidates), min_retained_mass=float(retained))
    posterior = posterior[0] if single else np.moveaxis(posterior, 0, 2)
    return (posterior, num.sum(0), den.sum(0)) if collect_em else posterior
