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


def format_rss() -> str:
    """Format current and peak RSS telemetry when available."""
    cur = current_rss_mib()
    peak = peak_rss_mib()
    parts: list[str] = []
    if cur is not None:
        parts.append(f"rss={cur:.1f}MiB")
    if peak is not None:
        parts.append(f"peak={peak:.1f}MiB")
    return " ".join(parts)


def write_summary_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a structured JSON run summary."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out
