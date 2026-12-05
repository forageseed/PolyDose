"""Structured timestamped logging, resource telemetry, and JSON summaries for PolyDose."""
from __future__ import annotations

import ctypes
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_BASE_LOGGER_NAME = "polydose"


class _DynamicStdoutHandler(logging.Handler):
    """Stream handler resolving sys.stdout at emit time so pytest capsys captures logs."""

    def emit(self, record: logging.LogRecord) -> None:
        stream = sys.stdout
        if stream is None:
            return
        try:
            msg = self.format(record)
            stream.write(msg + self.terminator)
            flush = getattr(stream, "flush", None)
            if callable(flush):
                flush()
        except RecursionError:
            raise
        except Exception:
            self.handleError(record)

    terminator = "\n"


def _make_formatter() -> logging.Formatter:
    return logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)


def _clear_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        if not isinstance(handler, _DynamicStdoutHandler):
            try:
                handler.close()
            except Exception:
                pass


def get_logger(name: str = _BASE_LOGGER_NAME) -> logging.Logger:
    """Return a PolyDose logger, attaching default INFO stdout handling if unconfigured."""
    base = logging.getLogger(_BASE_LOGGER_NAME)
    if not base.handlers:
        handler = _DynamicStdoutHandler()
        handler.setFormatter(_make_formatter())
        base.addHandler(handler)
        base.setLevel(logging.INFO)
    base.propagate = False
    return base if name == _BASE_LOGGER_NAME else logging.getLogger(name)


def configure_logging(
    level: str = "INFO",
    log_file: str | Path | None = None,
    quiet: bool = False,
    verbose: bool = False,
) -> logging.Logger:
    """Configure the base PolyDose logger cleanly for CLI runs."""
    base = logging.getLogger(_BASE_LOGGER_NAME)
    _clear_handlers(base)

    if quiet:
        resolved_level = logging.WARNING
    elif verbose:
        resolved_level = logging.DEBUG
    else:
        level_name = str(level).strip().upper()
        if not hasattr(logging, level_name) or not isinstance(getattr(logging, level_name), int):
            raise ValueError(f"Unknown log level: {level!r}")
        resolved_level = getattr(logging, level_name)

    base.setLevel(resolved_level)
    base.propagate = False

    formatter = _make_formatter()
    stdout_handler = _DynamicStdoutHandler()
    stdout_handler.setFormatter(formatter)
    base.addHandler(stdout_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        base.addHandler(file_handler)

    return base


def flush_logs() -> None:
    """Flush all handlers currently attached to the base PolyDose logger."""
    base = logging.getLogger(_BASE_LOGGER_NAME)
    for handler in list(base.handlers):
        try:
            handler.flush()
        except Exception:
            pass


def _proc_status_mib(key: str) -> float | None:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return None
    try:
        prefix = f"{key}:"
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(prefix):
                parts = line.split()
                if len(parts) >= 2:
                    return float(parts[1]) / 1024.0
    except OSError:
        return None
    return None


def _win32_memory_mib() -> tuple[float | None, float | None]:
    if os.name != "nt":
        return None, None
    try:
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            cur = float(counters.WorkingSetSize) / (1024.0 * 1024.0)
            peak = float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
            return cur, peak
    except Exception:
        pass
    return None, None


def current_rss_mib() -> float | None:
    """Return current process resident set size in MiB if supported on this OS."""
    if os.name == "nt":
        return _win32_memory_mib()[0]
    rss = _proc_status_mib("VmRSS")
    if rss is not None:
        return rss
    return None


def peak_rss_mib() -> float | None:
    """Return peak process resident set size in MiB if supported on this OS."""
    if os.name == "nt":
        return _win32_memory_mib()[1]
    hwm = _proc_status_mib("VmHWM")
    if hwm is not None:
        return hwm
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(usage) / (1024.0 * 1024.0)
        return float(usage) / 1024.0
    except Exception:
        return None


def format_duration(seconds: float) -> str:
    """Format an elapsed or ETA duration concisely."""
    s = max(0.0, float(seconds))
    if s < 60.0:
        return f"{s:.1f}s"
    if s < 3600.0:
        m = int(s // 60)
        rem = s - 60 * m
        return f"{m}m{rem:04.1f}s"
    h = int(s // 3600)
    rem = s - 3600 * h
    m = int(rem // 60)
    sec = int(rem % 60)
    return f"{h}h{m:02d}m{sec:02d}s"


def format_rss(*, show_peak: bool = False) -> str:
    """Format current and optional peak RSS telemetry when available."""
    cur = current_rss_mib()
    peak = peak_rss_mib() if show_peak else None
    if cur is not None and peak is not None:
        return f"RAM {cur:.1f} MiB (peak {peak:.1f} MiB)"
    if cur is not None:
        return f"RAM {cur:.1f} MiB"
    if peak is not None:
        return f"peak RAM {peak:.1f} MiB"
    return ""


def _kv(label: str, value: Any) -> str:
    return f"  {label:<22}: {value}"


def format_summary_txt(payload: dict[str, Any]) -> str:
    """Render a clean, fixed-width human-readable plain-text run summary."""
    rule = "=" * 70
    lines: list[str] = [rule, "PolyDose Run Summary", rule]

    if payload.get("version") is not None:
        lines.append(_kv("PolyDose Version", payload["version"]))
    if payload.get("command") is not None:
        lines.append(_kv("Command", payload["command"]))
    if payload.get("mode") is not None:
        lines.append(_kv("EM Mode", payload["mode"]))
    if payload.get("started_at") is not None:
        lines.append(_kv("Started", payload["started_at"]))
    if payload.get("finished_at") is not None:
        lines.append(_kv("Finished", payload["finished_at"]))
    if payload.get("output") is not None:
        lines.append(_kv("Output", payload["output"]))
    if payload.get("cache_dir") is not None:
        lines.append(_kv("Cache Directory", payload["cache_dir"]))

    cohort_lines: list[str] = []
    if payload.get("samples") is not None:
        samp_val = str(payload["samples"])
        if payload.get("fragment_samples") is not None:
            samp_val += f" ({payload['fragment_samples']} with fragment phase)"
        elif payload.get("em_samples") is not None:
            samp_val += f" ({payload['em_samples']} used for EM)"
        cohort_lines.append(_kv("Samples", samp_val))
    if payload.get("sites") is not None:
        chroms = payload.get("chroms")
        site_val = f"{int(payload['sites']):,}"
        if chroms is not None:
            unit = "chrom" if int(chroms) == 1 else "chroms"
            site_val += f" ({chroms} {unit})"
        cohort_lines.append(_kv("SNP Sites", site_val))
    if payload.get("sv_sites"):
        cohort_lines.append(_kv("SV Sites", f"{int(payload['sv_sites']):,}"))
    if payload.get("ploidy") is not None:
        cohort_lines.append(_kv("Ploidy", f"{payload['ploidy']}x"))
    if payload.get("K") is not None:
        haps = payload.get("window_haps")
        states = payload.get("window_states")
        panel_val = f"K={payload['K']}"
        if haps is not None and states is not None:
            panel_val += f" (window_haps={haps}, window_states={int(states):,})"
        cohort_lines.append(_kv("Panel", panel_val))
    if payload.get("backend") is not None:
        cohort_lines.append(_kv("HMM Backend", payload["backend"]))
    if payload.get("iters") is not None:
        cohort_lines.append(_kv("EM Iterations", payload["iters"]))
    if cohort_lines:
        lines.extend(["", "[Cohort & Panel]", *cohort_lines])

    params = payload.get("params")
    if isinstance(params, dict) and params:
        param_lines: list[str] = []
        if "threads" in params and "batch_size" in params:
            param_lines.append(_kv("Threads / Batch", f"{params['threads']} threads, batch_size={params['batch_size']}"))
        if "chunk_size" in params and "overlap" in params:
            param_lines.append(_kv("Chunk / Overlap", f"{int(params['chunk_size']):,} SNPs / {params['overlap']} SNPs"))
        if "lam" in params:
            param_lines.append(_kv("Switch Rate (lam)", params["lam"]))
        if "theta" in params:
            param_lines.append(_kv("Copy Mismatch (theta)", params["theta"]))
        if "read_err" in params or "seq_err" in params or "unif" in params:
            err_parts = [f"{k}={params[k]}" for k in ("read_err", "seq_err", "unif") if k in params]
            param_lines.append(_kv("Error Rates", ", ".join(err_parts)))
        if "emission" in params:
            em_val = str(params["emission"])
            if "emission_rho" in params and "ref_bias" in params:
                em_val += f" (rho={params['emission_rho']}, ref_bias={params['ref_bias']})"
            param_lines.append(_kv("Count Emission", em_val))
        if "max_depth_ratio" in params:
            mdr = params["max_depth_ratio"]
            param_lines.append(_kv("Max Depth Ratio", "disabled" if mdr is None else mdr))
        if param_lines:
            lines.extend(["", "[Parameters]", *param_lines])

    qc = payload.get("qc")
    if isinstance(qc, dict) and qc:
        qc_lines: list[str] = []
        if "mean_depth" in qc:
            qc_lines.append(_kv("Mean Site Depth", f"{qc['mean_depth']}x"))
        if "covered_pct" in qc:
            qc_lines.append(_kv("Covered Cells (>=1x)", f"{qc['covered_pct']}%"))
        if "free_share" in qc:
            qc_lines.append(_kv("Free Panel Entries", f"{100.0 * float(qc['free_share']):.1f}%"))
        if "final_mean_dq" in qc:
            qc_lines.append(_kv("Final EM Mean |dq|", qc["final_mean_dq"]))
        if "final_sharp_share" in qc:
            qc_lines.append(_kv("Final Sharp Share", f"{100.0 * float(qc['final_sharp_share']):.1f}%"))
        if qc_lines:
            lines.extend(["", "[Data Quality]", *qc_lines])

    dynamic = payload.get("dynamic_panel")
    if isinstance(dynamic, dict):
        lines.extend([
            "", "[Dynamic Panel]",
            _kv("Donors", dynamic["donors"]),
            _kv("Window / Base Slots", f"{dynamic['max_panel_haps']} / {dynamic['reserve_base_haps']}"),
            _kv("Base Training Sources", dynamic["base_sources"] if dynamic["base_sources_declared"] else "undeclared"),
        ])
        for stage in dynamic["rounds"]:
            lines.append(_kv(
                f"Pass {stage['round']}",
                f"{stage['seconds']:.3f}s, candidates {stage['candidate_haps_min']}–{stage['candidate_haps_max']}, "
                f"uncovered {100 * stage['uncovered_fraction']:.2f}%, "
                f"{stage['audited_target_windows']} audited target windows, {stage['audited_columns']} audited columns, "
                f"{stage['leakage']} LOO leaks",
            ))

    checkpoint = payload.get("checkpoint")
    if isinstance(checkpoint, dict):
        lines.extend([
            "", "[Call Checkpoint]",
            _kv("Directory", checkpoint["path"]),
            _kv("Reused Chunks", checkpoint["reused_chunks"]),
            _kv("New Chunks", checkpoint["new_chunks"]),
            _kv("Reused SNP Sites", checkpoint["reused_sites"]),
        ])

    timings = payload.get("timings_s")
    peak_rss = payload.get("peak_rss_mib")
    if (isinstance(timings, dict) and timings) or peak_rss is not None:
        rt_lines: list[str] = []
        if isinstance(timings, dict):
            label_map = {
                "prep": "Prep Time",
                "load": "Load Time",
                "fit": "Emission Fit Time",
                "em": "EM Time",
                "hmm": "HMM Time",
                "sv": "SV Time",
                "write": "VCF Write Time",
                "checkpoint_prep": "Checkpoint Setup",
                "checkpoint_reuse": "Checkpoint Reuse",
                "new_compute": "New HMM/SV Time",
                "checkpoint_assembly": "Checkpoint Assembly",
                "total": "Total Wall Time",
            }
            for key, sec in timings.items():
                lbl = label_map.get(key, f"{key.title()} Time")
                rt_lines.append(_kv(lbl, f"{format_duration(float(sec))} ({float(sec):.3f}s)"))
        if peak_rss is not None:
            rt_lines.append(_kv("Peak Memory (RSS)", f"{float(peak_rss):.2f} MiB"))
        lines.extend(["", "[Runtime & Memory]", *rt_lines])

    lines.append(rule)
    return "\n".join(lines) + "\n"


def _write_text_atomic(path: str | Path, text: str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out)
    return out


def write_summary_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a structured JSON run summary."""
    return _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")


def write_summary_txt(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a human-readable plain-text run summary."""
    return _write_text_atomic(path, format_summary_txt(payload))
