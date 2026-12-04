"""Alignment-free FASTQ counting via Rust `kwin` and count/observation caching."""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import numpy as np

from .log import format_duration, format_rss, get_logger
from .panel import Sites, write_sites_tsv

logger = get_logger("polydose.kwin")


def find_kwin_binary(explicit: str | Path | None = None) -> Path:
    """Locate the compiled `kwin` binary."""
    exe = "kwin.exe" if os.name == "nt" else "kwin"
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("POLYDOSE_KWIN_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.append(repo_root / "kwin" / "target" / "release" / exe)
    candidates.append(Path(__file__).resolve().parent / "bin" / exe)
    for c in candidates:
        if c.is_file():
            return c
    which_hit = shutil.which("kwin") or shutil.which(exe)
    if which_hit:
        return Path(which_hit)
    raise FileNotFoundError(
        f"Could not find `{exe}` binary. Build it with `cargo build --release --manifest-path kwin/Cargo.toml` "
        "or pass `--kwin-bin PATH`."
    )


def read_contig_lengths(ref_fa: str | Path) -> dict[str, int]:
    """Read contig lengths from `<ref>.fai` if available, else stream the FASTA."""
    ref_path = Path(ref_fa)
    fai_path = Path(str(ref_path) + ".fai")
    if fai_path.is_file():
        lengths: dict[str, int] = {}
        with open(fai_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split("\t")
                if len(parts) >= 2:
                    lengths[parts[0]] = int(parts[1])
        if lengths:
            return lengths

    lengths = {}
    cur_name: str | None = None
    cur_len = 0
    op = gzip.open if str(ref_path).endswith(".gz") else open
    with op(ref_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_name is not None:
                    lengths[cur_name] = cur_len
                cur_name = line[1:].strip().split()[0]
                cur_len = 0
            elif cur_name is not None:
                cur_len += len(line.strip())
    if cur_name is not None:
        lengths[cur_name] = cur_len
    return lengths


def ensure_canonical_sites(sites: Sites, cache_dir: str | Path) -> Path:
    """Write canonical sorted sites.tsv inside cache_dir for deterministic kwin indexing."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    out = cdir / "sites.canonical.tsv"
    if not out.is_file():
        write_sites_tsv(out, sites)
    return out


def build_decoy_cache(
    ref_fa: str | Path,
    sites_tsv: str | Path,
    decoy_fastas: Sequence[str | Path],
    cache_path: str | Path,
    known_tsv: str | Path | None = None,
    panel_tsv: str | Path | None = None,
    kwin_bin: str | Path | None = None,
    k: int = 25,
    flank: int = 150,
    max_mm: int = 3,
    min_hits: int = 1,
    minq: int = 20,
    threads: int = 8,
    lw: int = 15,
    group_hits: int = 2,
    force: bool = False,
) -> Path:
    """Run kwin with empty stdin to generate and atomically save a decoy k-mer cache."""
    out = Path(cache_path)
    if out.is_file() and not force:
        logger.info("[index] reusing cached decoy index: %s", out)
        return out
    t0 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()

    bin_path = find_kwin_binary(kwin_bin)
    logger.info(
        "[index] building decoy cache out=%s decoy_files=%d k=%d threads=%d",
        out,
        len(list(decoy_fastas)),
        k,
        threads,
    )
    env = os.environ.copy()
    env["KWIN_DECOY"] = ",".join(str(p) for p in decoy_fastas)
    env["KWIN_DECOY_CACHE"] = str(tmp)
    env["KWIN_LW"] = str(lw)
    env["KWIN_GROUP_HITS"] = str(group_hits)
    env["KWIN_KNOWN"] = str(known_tsv or sites_tsv)
    if panel_tsv is not None:
        env["KWIN_PANEL"] = str(panel_tsv)
    else:
        env.pop("KWIN_PANEL", None)

    cmd = [
        str(bin_path),
        str(ref_fa),
        str(sites_tsv),
        str(k),
        str(flank),
        str(max_mm),
        str(min_hits),
        str(minq),
        str(threads),
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env, text=True)
    if res.returncode != 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"kwin decoy build failed (rc={res.returncode}):\n{res.stderr}")
    if not tmp.exists():
        raise RuntimeError(f"kwin did not produce decoy cache {tmp}:\n{res.stderr}")
    if res.stderr.strip():
        logger.debug("[index] kwin stderr:\n%s", res.stderr.strip())
    os.replace(tmp, out)
    size_mib = out.stat().st_size / (1024.0 * 1024.0)
    logger.info(
        "[index] built decoy cache out=%s size=%.1fMiB elapsed=%s",
        out,
        size_mib,
        format_duration(time.perf_counter() - t0),
    )
    return out


def _stream_fastqs_to_stdin(fq_paths: Sequence[Path], proc_stdin) -> None:
    """Stream one or more FASTQ (.fq/.fq.gz) files to a subprocess stdin, ensuring newline separators."""
    buf_size = 1 << 20
    decomp_tool = shutil.which("pigz") or shutil.which("gzip") if os.name != "nt" else None
    last_ended_nl = True

    try:
        for fq in fq_paths:
            if not fq.is_file():
                raise FileNotFoundError(f"FASTQ file not found: {fq}")
            if not last_ended_nl:
                proc_stdin.write(b"\n")
                last_ended_nl = True

            is_gz = str(fq).endswith(".gz")
            if is_gz and decomp_tool:
                dec = subprocess.Popen([decomp_tool, "-dc", str(fq)], stdout=subprocess.PIPE)
                assert dec.stdout is not None
                try:
                    while True:
                        chunk = dec.stdout.read(buf_size)
                        if not chunk:
                            break
                        proc_stdin.write(chunk)
                        last_ended_nl = chunk.endswith(b"\n")
                finally:
                    dec.stdout.close()
                    rc = dec.wait()
                    if rc != 0:
                        raise RuntimeError(f"Decompression failed for {fq} using {decomp_tool} (rc={rc})")
            elif is_gz:
                with gzip.open(fq, "rb") as gz:
                    while True:
                        chunk = gz.read(buf_size)
                        if not chunk:
                            break
                        proc_stdin.write(chunk)
                        last_ended_nl = chunk.endswith(b"\n")
            else:
                with open(fq, "rb") as fh:
                    while True:
                        chunk = fh.read(buf_size)
                        if not chunk:
                            break
                        proc_stdin.write(chunk)
                        last_ended_nl = chunk.endswith(b"\n")
    finally:
        try:
            proc_stdin.close()
        except OSError:
            pass


def sample_cache_paths(cache_dir: str | Path, sample: str) -> tuple[Path, Path, Path]:
    """Return (counts_npz, obs_npz, done_marker) paths for a sample."""
    cdir = Path(cache_dir)
    return (
        cdir / f"{sample}.counts.npz",
        cdir / f"{sample}.obs.npz",
        cdir / f"{sample}.done",
    )


def _save_npz_atomic(path: Path, **arrays: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _read_observation_tsv(path: Path, *, require_quality: bool = False) -> dict[str, np.ndarray]:
    """Load the existing three columns and an optional fourth Phred column."""
    frags, sites, alleles, qualities = [], [], [], []
    width = None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            fields = line.rstrip("\r\n").split("\t")
            if width is None:
                width = len(fields)
            if len(fields) != width or width not in (3, 4):
                raise ValueError(f"{path}: expected consistent fragment, site, allele and optional Phred columns")
            frags.append(int(fields[0], 16))
            sites.append(int(fields[1]))
            alleles.append(int(fields[2]))
            if width == 4:
                qualities.append(float(fields[3]))
    if require_quality and width == 3:
        raise ValueError("kwin did not emit Phred scores. Rebuild kwin or drop --base-qualities.")
    arrays = {
        "frag": np.asarray(frags, dtype=np.uint64),
        "site": np.asarray(sites, dtype=np.uint32),
        "allele": np.asarray(alleles, dtype=np.uint8),
    }
    if width == 4 or require_quality:
        quality = np.asarray(qualities, dtype=np.float32)
        if np.any(~np.isfinite(quality) | (quality < 0)):
            raise ValueError(f"{path}: Phred scores must be finite and nonnegative")
        arrays["qual"] = quality
    return arrays


def obs_has_quality(path: str | Path) -> bool:
    with np.load(path) as observations:
        return "qual" in observations.files


def _scan_sample_fastq_impl(
    sample: str,
    fq_paths: Sequence[str | Path],
    ref_fa: str | Path,
    sites: Sites,
    cache_dir: str | Path,
    known_tsv: str | Path | None = None,
    panel_tsv: str | Path | None = None,
    decoy_cache: str | Path | None = None,
    kwin_bin: str | Path | None = None,
    k: int = 25,
    flank: int = 150,
    max_mm: int = 3,
    min_hits: int = 1,
    minq: int = 20,
    kwin_threads: int = 4,
    lw: int = 15,
    group_hits: int = 2,
    keep_obs: bool = True,
    force: bool = False,
    *,
    capture_base_quality: bool = False,
) -> tuple[Path, Path | None, dict[str, object]]:
    """Run `kwin` on one sample's FASTQ files and return paths plus QC/timing stats."""
    t0 = time.perf_counter()
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    counts_npz, obs_npz, done_marker = sample_cache_paths(cdir, sample)

    obs_ready = not keep_obs or (
        obs_npz.is_file() and (not capture_base_quality or obs_has_quality(obs_npz))
    )
    if not force and done_marker.is_file() and counts_npz.is_file() and obs_ready:
        with np.load(counts_npz) as cd:
            depth = cd["ref"].astype(np.float64) + cd["alt"].astype(np.float64)
        obs_cnt = 0
        if keep_obs and obs_npz.is_file():
            with np.load(obs_npz) as od:
                obs_cnt = int(len(od["site"]))
        stats: dict[str, object] = {
            "cached": True,
            "sites": len(sites),
            "mean_depth": float(depth.mean()) if len(depth) else 0.0,
            "cov_pct": 100.0 * float((depth > 0).mean()) if len(depth) else 0.0,
            "obs": obs_cnt,
            "elapsed": time.perf_counter() - t0,
        }
        return counts_npz, (obs_npz if keep_obs else None), stats

    sites_tsv = ensure_canonical_sites(sites, cdir)
    bin_path = find_kwin_binary(kwin_bin)

    env = os.environ.copy()
    env["KWIN_LW"] = str(lw)
    env["KWIN_GROUP_HITS"] = str(group_hits)
    env["KWIN_KNOWN"] = str(known_tsv or sites_tsv)
    if panel_tsv is not None:
        env["KWIN_PANEL"] = str(panel_tsv)
    else:
        env.pop("KWIN_PANEL", None)

    if decoy_cache is not None:
        dc = Path(decoy_cache)
        if not dc.is_file():
            raise FileNotFoundError(f"Decoy cache not found: {dc}")
        env["KWIN_DECOY"] = "cached"
        env["KWIN_DECOY_CACHE"] = str(dc)
    else:
        env.pop("KWIN_DECOY", None)
        env.pop("KWIN_DECOY_CACHE", None)

    tmp_obs_tsv: Path | None = None
    env.pop("KWIN_READS_QUAL", None)
    if keep_obs:
        fd, tmp_name = tempfile.mkstemp(prefix=f"{sample}_", suffix=".obs.tsv", dir=str(cdir))
        os.close(fd)
        tmp_obs_tsv = Path(tmp_name)
        env["KWIN_READS"] = str(tmp_obs_tsv)
        if capture_base_quality:
            env["KWIN_READS_QUAL"] = "1"
    else:
        env.pop("KWIN_READS", None)

    cmd = [
        str(bin_path),
        str(ref_fa),
        str(sites_tsv),
        str(k),
        str(flank),
        str(max_mm),
        str(min_hits),
        str(minq),
        str(kwin_threads),
    ]

    fq_list = [Path(p) for p in fq_paths]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    ref_arr = np.zeros(len(sites), dtype=np.uint32)
    alt_arr = np.zeros(len(sites), dtype=np.uint32)
    stream_err: BaseException | None = None

    def _writer() -> None:
        nonlocal stream_err
        try:
            _stream_fastqs_to_stdin(fq_list, proc.stdin)
        except BaseException as exc:  # pragma: no cover - surfaced below
            stream_err = exc

    writer_thread = threading.Thread(target=_writer, daemon=True)
    writer_thread.start()

    n_rows = 0
    for line_b in proc.stdout:
        parts = line_b.decode("utf-8").rstrip("\r\n").split("\t")
        if len(parts) < 4:
            continue
        if n_rows >= len(sites):
            raise RuntimeError(f"kwin produced more than {len(sites)} site rows for {sample}")
        ref_arr[n_rows] = int(parts[2])
        alt_arr[n_rows] = int(parts[3])
        n_rows += 1

    writer_thread.join()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()

    obs_cnt = 0
    try:
        if stream_err is not None:
            raise RuntimeError(f"FASTQ streaming failed for {sample}: {stream_err}") from stream_err
        if rc != 0:
            raise RuntimeError(f"kwin failed for {sample} (rc={rc}):\n{stderr_txt}")
        if n_rows != len(sites):
            raise RuntimeError(
                f"kwin site row count mismatch for {sample}: expected {len(sites)}, got {n_rows}\n{stderr_txt}"
            )
        if stderr_txt.strip():
            logger.debug("[count] kwin stderr (%s):\n%s", sample, stderr_txt.strip())

        observations = None if tmp_obs_tsv is None else _read_observation_tsv(
            tmp_obs_tsv, require_quality=capture_base_quality,
        )
        _save_npz_atomic(counts_npz, ref=ref_arr, alt=alt_arr)
        if observations is not None:
            obs_cnt = len(observations["site"])
            _save_npz_atomic(obs_npz, **observations)

        done_tmp = done_marker.with_suffix(".done.tmp")
        done_tmp.write_text(f"sites={len(sites)}\n", encoding="utf-8")
        os.replace(done_tmp, done_marker)
    finally:
        if tmp_obs_tsv is not None and tmp_obs_tsv.exists():
            tmp_obs_tsv.unlink()

    depth = ref_arr.astype(np.float64) + alt_arr.astype(np.float64)
    stats = {
        "cached": False,
        "sites": len(sites),
        "mean_depth": float(depth.mean()) if len(depth) else 0.0,
        "cov_pct": 100.0 * float((depth > 0).mean()) if len(depth) else 0.0,
        "obs": obs_cnt,
        "elapsed": time.perf_counter() - t0,
    }
    return counts_npz, (obs_npz if keep_obs else None), stats


def scan_sample_fastq(
    sample: str,
    fq_paths: Sequence[str | Path],
    ref_fa: str | Path,
    sites: Sites,
    cache_dir: str | Path,
    known_tsv: str | Path | None = None,
    panel_tsv: str | Path | None = None,
    decoy_cache: str | Path | None = None,
    kwin_bin: str | Path | None = None,
    k: int = 25,
    flank: int = 150,
    max_mm: int = 3,
    min_hits: int = 1,
    minq: int = 20,
    kwin_threads: int = 4,
    lw: int = 15,
    group_hits: int = 2,
    keep_obs: bool = True,
    force: bool = False,
) -> tuple[Path, Path | None]:
    """Run `kwin` on one sample's FASTQ files and write compressed `.counts.npz` and `.obs.npz`."""
    c_npz, o_npz, stats = _scan_sample_fastq_impl(
        sample=sample,
        fq_paths=fq_paths,
        ref_fa=ref_fa,
        sites=sites,
        cache_dir=cache_dir,
        known_tsv=known_tsv,
        panel_tsv=panel_tsv,
        decoy_cache=decoy_cache,
        kwin_bin=kwin_bin,
        k=k,
        flank=flank,
        max_mm=max_mm,
        min_hits=min_hits,
        minq=minq,
        kwin_threads=kwin_threads,
        lw=lw,
        group_hits=group_hits,
        keep_obs=keep_obs,
        force=force,
    )
    tag = "cached(hit)" if stats["cached"] else "counted"
    rss_str = format_rss()
    logger.info(
        "[count] %s %s | sites=%s | mean depth %.2fx | covered %.1f%% | obs=%s | %s%s",
        tag,
        sample,
        f"{int(stats['sites']):,}",
        stats["mean_depth"],
        stats["cov_pct"],
        f"{int(stats['obs']):,}",
        format_duration(float(stats["elapsed"])),
        f" | {rss_str}" if rss_str else "",
    )
    return c_npz, o_npz


def import_counts_file(
    sample: str,
    counts_path: str | Path,
    sites: Sites,
    cache_dir: str | Path,
    obs_path: str | Path | None = None,
    force: bool = False,
) -> tuple[Path, Path | None]:
    """Import pre-existing counts (.counts.npz, kwin TSV, or mpileup AD .tsv.gz) and optional obs TSV/npz."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    counts_npz, obs_npz, done_marker = sample_cache_paths(cdir, sample)
    src = Path(counts_path)

    if str(src).endswith(".npz"):
        with np.load(src) as d:
            if len(d["ref"]) != len(sites):
                raise ValueError(f"Count cache length mismatch in {src}: {len(d['ref'])} vs {len(sites)}")
        out_counts = src
    elif force or not counts_npz.is_file():
        pos_lookup: dict[tuple[str, int], list[int]] = {}
        for i in range(len(sites)):
            key = (sites.chroms[int(sites.chrom_idx[i])], int(sites.pos[i]))
            pos_lookup.setdefault(key, []).append(i)

        ref_arr = np.zeros(len(sites), dtype=np.uint32)
        alt_arr = np.zeros(len(sites), dtype=np.uint32)
        op = gzip.open if str(src).endswith(".gz") else open
        with op(src, "rt", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                f = s.split("\t")
                if len(f) == 4:
                    # kwin TSV: chrom pos ref_cnt alt_cnt
                    try:
                        pos1 = int(f[1])
                    except ValueError:
                        continue
                    for idx in pos_lookup.get((f[0], pos1), ()):
                        ref_arr[idx] = int(f[2])
                        alt_arr[idx] = int(f[3])
                elif len(f) == 5:
                    # mpileup AD TSV: chrom pos ref alts ad_csv
                    try:
                        pos1 = int(f[1])
                    except ValueError:
                        continue
                    idxs = pos_lookup.get((f[0], pos1))
                    if not idxs:
                        continue
                    ref_b = f[2].upper()
                    alts = [x.upper() for x in f[3].split(",")]
                    ad = [int(x) if x not in (".", "") else 0 for x in f[4].split(",")]
                    for idx in idxs:
                        if ref_b != sites.ref[idx]:
                            continue
                        aa = ad[1 + alts.index(sites.alt[idx])] if sites.alt[idx] in alts and 1 + alts.index(sites.alt[idx]) < len(ad) else 0
                        ref_arr[idx] = ad[0] if ad else 0
                        alt_arr[idx] = aa
                elif len(f) >= 6:
                    try:
                        pos1 = int(f[1])
                    except ValueError:
                        continue
                    for idx in pos_lookup.get((f[0], pos1), ()):
                        if f[2].upper() == sites.ref[idx] and f[3].upper() == sites.alt[idx]:
                            ref_arr[idx] = int(f[4])
                            alt_arr[idx] = int(f[5])
        _save_npz_atomic(counts_npz, ref=ref_arr, alt=alt_arr)
        out_counts = counts_npz
    else:
        out_counts = counts_npz

    out_obs: Path | None = None
    if obs_path is not None:
        osrc = Path(obs_path)
        if str(osrc).endswith(".npz"):
            out_obs = osrc
        else:
            if force or not obs_npz.is_file():
                _save_npz_atomic(obs_npz, **_read_observation_tsv(osrc))
            out_obs = obs_npz

    if out_counts == counts_npz and not done_marker.is_file():
        done_marker.write_text(f"sites={len(sites)}\n", encoding="utf-8")
    return out_counts, out_obs


def scan_cohort_fastq(
    samples: Sequence[tuple[str, Sequence[str | Path]]],
    ref_fa: str | Path,
    sites: Sites,
    cache_dir: str | Path,
    known_tsv: str | Path | None = None,
    panel_tsv: str | Path | None = None,
    decoy_cache: str | Path | None = None,
    kwin_bin: str | Path | None = None,
    k: int = 25,
    flank: int = 150,
    max_mm: int = 3,
    min_hits: int = 1,
    minq: int = 20,
    jobs: int = 2,
    kwin_threads: int = 4,
    lw: int = 15,
    group_hits: int = 2,
    keep_obs: bool = True,
    force: bool = False,
    *,
    capture_base_quality: bool = False,
) -> dict[str, tuple[Path, Path | None]]:
    """Run kwin over a cohort of FASTQ samples with bounded parallel workers."""
    t0 = time.perf_counter()
    ensure_canonical_sites(sites, cache_dir)
    results: dict[str, tuple[Path, Path | None]] = {}
    total = len(samples)
    max_workers = max(1, min(jobs, total))
    logger.info(
        "[count] scanning fastq_samples=%d jobs=%d kwin_threads=%d k=%d flank=%d minq=%d keep_obs=%s",
        total,
        max_workers,
        kwin_threads,
        k,
        flank,
        minq,
        keep_obs,
    )

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                _scan_sample_fastq_impl,
                sample=name,
                fq_paths=fqs,
                ref_fa=ref_fa,
                sites=sites,
                cache_dir=cache_dir,
                known_tsv=known_tsv,
                panel_tsv=panel_tsv,
                decoy_cache=decoy_cache,
                kwin_bin=kwin_bin,
                k=k,
                flank=flank,
                max_mm=max_mm,
                min_hits=min_hits,
                minq=minq,
                kwin_threads=kwin_threads,
                lw=lw,
                group_hits=group_hits,
                keep_obs=keep_obs,
                force=force,
                capture_base_quality=capture_base_quality,
            ): name
            for name, fqs in samples
        }
        done_n = 0
        for fut in as_completed(futs):
            name = futs[fut]
            c_npz, o_npz, stats = fut.result()
            results[name] = (c_npz, o_npz)
            done_n += 1
            total_elapsed = time.perf_counter() - t0
            eta = (total_elapsed / done_n) * (total - done_n) if done_n < total else 0.0
            tag = "cached(hit)" if stats["cached"] else "counted"
            rss_str = format_rss()
            logger.info(
                "[count] [%d/%d] %s %s | sites=%s | mean depth %.2fx | covered %.1f%% | obs=%s | %s | ETA %s%s",
                done_n,
                total,
                tag,
                name,
                f"{int(stats['sites']):,}",
                stats["mean_depth"],
                stats["cov_pct"],
                f"{int(stats['obs']):,}",
                format_duration(float(stats["elapsed"])),
                format_duration(eta),
                f" | {rss_str}" if rss_str else "",
            )
    return results
