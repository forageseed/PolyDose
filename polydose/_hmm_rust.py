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

from .hmm import DEFAULT_READ_ERR, DEFAULT_SEQ_ERR, DEFAULT_UNIF, _dosage_freq_logs, num_states

_ABI = 2
_PTR = ctypes.c_void_p
_SIZE = ctypes.c_size_t
_FLOAT = ctypes.c_float


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.pd_hmm_abi_version.argtypes = []
    lib.pd_hmm_abi_version.restype = ctypes.c_uint32
    if lib.pd_hmm_abi_version() != _ABI:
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
        _checked(self._lib.pd_hmm_site(
            self._handle, sites, batch, _ptr(q), _ptr(switching), _ptr(likelihood),
            _probability(unif, "unif"), max(1, int(threads)), _ptr(out), *args,
        ), "site calling")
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
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the assigned alt counts and total counts for each panel entry."""
        a, d = _counts(alt, depth, 2)
        sites, batch = a.shape
        panel = _probability_array(q, (sites, self._haps), "q")
        switching = _probability_array(rho, (sites,), "rho")
        likelihood = _likelihood(a, d, self._ploidy, seq_err, likelihoods)
        num = np.empty((sites, self._haps), dtype=np.float64)
        den = np.empty_like(num)
        _checked(self._lib.pd_hmm_em(
            self._handle, sites, batch, _ptr(panel), _ptr(switching), _ptr(likelihood),
            _ptr(a), _ptr(d), _probability(unif, "unif"), max(1, int(threads)), _ptr(num), _ptr(den),
        ), "EM batch")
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
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Return dosage posteriors, plus (anchors, states) when requested."""
        a, d = _counts(alt, depth, 1)
        sites = a.size
        x_read = _probability_array(xr, (sites, self._haps), "xr")
        x_site = _probability_array(xs, (sites, self._haps), "xs")
        switching = _probability_array(rho, (sites,), "rho")
        frag, loc, allele = map(np.asarray, (obs_frag, obs_site_local, obs_allele))
        if frag.ndim != 1 or not (frag.shape == loc.shape == allele.shape):
            raise ValueError("Observation arrays must be one-dimensional and have matching lengths")
        if frag.size > 0 and (
            not np.issubdtype(frag.dtype, np.integer) or not np.issubdtype(loc.dtype, np.integer)
            or np.any(loc < 0) or np.any(loc >= sites) or np.any((allele != 0) & (allele != 1))
        ):
            raise ValueError("Observations must contain integer fragment IDs, valid site indices and 0/1 alleles")
        frag = _array(frag, frag.shape, "obs_frag", dtype=np.uint64)
        loc = _array(loc, frag.shape, "obs_site_local", dtype=np.uint64)
        allele = _array(allele, frag.shape, "obs_allele", dtype=np.uint8)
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
        _checked(self._lib.pd_hmm_reads(
            self._handle, sites, frag.size, _ptr(frag), _ptr(loc), _ptr(allele), _ptr(x_read),
            _ptr(x_site), _ptr(switching), _ptr(likelihood), _probability(read_err, "read_err"),
            _probability(unif, "unif"), _ptr(out), *args,
        ), "fragment calling")
        if anchor_sites is not None:
            return out, smoothed[0] if restore is None else smoothed[0, restore, :]
        return out
