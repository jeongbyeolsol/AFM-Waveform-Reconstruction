"""Config handling, seeding, run directories and provenance for the progressive track."""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a mapping")
    return cfg


def set_dotted(cfg: dict, key: str, value) -> None:
    parts = key.split(".")
    node = cfg
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def get_dotted(cfg: dict, key: str, default=None):
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def apply_overrides(cfg: dict, overrides: list[str]) -> list[dict]:
    """`key.sub=value` strings; value parsed as YAML (so lists / numbers / null work)."""
    applied = []
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        val = yaml.safe_load(v)
        set_dotted(cfg, k.strip(), val)
        applied.append({k.strip(): val})
    return applied


def apply_smoke(cfg: dict) -> list[dict]:
    """Apply the `smoke:` block (dotted keys) when train.smoke is true; return what was applied."""
    if not get_dotted(cfg, "train.smoke", False):
        return []
    applied = []
    for k, v in (cfg.get("smoke") or {}).items():
        set_dotted(cfg, k, copy.deepcopy(v))
        applied.append({k: v})
    return applied


# ---------------------------------------------------------------------------
# Seeds / provenance
# ---------------------------------------------------------------------------
def seed_everything(seed: int, deterministic: bool = True) -> dict:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    info = dict(seed=seed, python_random=True, numpy_global=True, torch_manual_seed=True)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    info["torch_deterministic_algorithms"] = bool(deterministic)
    info["note"] = ("CPU float32 runs with the same thread count are expected to be repeatable; "
                    "bitwise determinism across devices/thread counts is not guaranteed.")
    return info


def _git(args: list[str], cwd: Path) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def provenance(repo: Path) -> dict:
    import h5py
    import scipy
    import torch

    status = _git(["status", "--porcelain"], repo)
    try:  # BLAS / OpenMP pools actually loaded (NumPy/SciPy interpolation and metrics)
        import scipy.interpolate  # noqa: F401
        import threadpoolctl

        pools = [{k: d.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                 for d in threadpoolctl.threadpool_info()]
    except Exception as e:  # noqa: BLE001
        pools = f"unavailable: {e}"
    env = {k: os.environ.get(k) for k in ("CONDA_DEFAULT_ENV", "CONDA_PREFIX", "HSA_OVERRIDE_GFX_VERSION",
                                          "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    return dict(
        executable=sys.executable, environment=env, threadpools=pools,
        torch_interop_threads=torch.get_num_interop_threads(),
        python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__,
        torch=torch.__version__, scipy=scipy.__version__, h5py=h5py.__version__, yaml=yaml.__version__,
        torch_threads=torch.get_num_threads(), commit=_git(["rev-parse", "HEAD"], repo),
        branch=_git(["rev-parse", "--abbrev-ref", "HEAD"], repo),
        dirty=None if status is None else bool(status),
        dirty_files=None if status is None else status.splitlines()[:200],
        argv=sys.argv, cwd=os.getcwd(), time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


# ---------------------------------------------------------------------------
# Run directory / IO
# ---------------------------------------------------------------------------
def make_run_dir(output: str | Path, tag: str, run_id: str | None = None) -> Path:
    """results/progressive/<run_id>; never overwrites an existing run."""
    output = Path(output)
    if run_id is None:
        run_id = time.strftime("%Y%m%d-%H%M%S") + f"_{tag}"
    run_dir = output / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, np.generic):
        return _clean(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, Path):
        return str(v)
    return v


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(_clean(obj), fp, indent=2, allow_nan=False)


def save_yaml(obj, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as fp:
        yaml.safe_dump(_clean(obj), fp, sort_keys=False, allow_unicode=True)


def save_csv(rows: list[dict], path: str | Path) -> None:
    import csv

    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:  # non-finite floats / None are written as "NA"
            w.writerow({k: ("NA" if x is None else x) for k, x in _clean(r).items()})


# ---------------------------------------------------------------------------
# Progress bars (tqdm, stderr only; never written to run.log)
# ---------------------------------------------------------------------------
_PROGRESS: dict = {"disable": True, "line": False, "interval": 30.0}   # library default: quiet (tests, imports)
_ANSI = None


def set_progress(mode, interval: float = 30.0) -> dict:
    """mode:
    'auto' : live tqdm bars only when stderr is a terminal (off when piped / redirected)
    True   : live tqdm bars always (carriage-return redraws; avoid when output is saved to a file)
    'log'  : line mode for pipes / log files: plain newline-terminated '<time> PROGRESS ...' lines,
             at most one per `interval` seconds per bar plus a final line (no '\r' redraws)
    False  : off
    """
    if interval is None or float(interval) <= 0:
        raise ValueError("run.progress_interval must be > 0 seconds")
    _PROGRESS.update(line=False, interval=float(interval))
    if mode in (None, "auto"):
        _PROGRESS["disable"] = None          # tqdm: disable on non-TTY
    elif mode == "log":
        _PROGRESS.update(disable=False, line=True)
    elif isinstance(mode, bool):
        _PROGRESS["disable"] = not mode
    else:
        raise ValueError(f"run.progress must be auto|log|true|false, got {mode!r}")
    return dict(mode=mode, interval_s=_PROGRESS["interval"], line_mode=_PROGRESS["line"],
                stderr_isatty=sys.stderr.isatty())


class _LineFile:
    """File-like target for tqdm in line mode: every refresh becomes ONE newline-terminated line.

    tqdm writes '\r<bar>' (and '\r<spaces>' to clear); here carriage returns, ANSI cursor moves
    and blank clears are dropped, and the remaining status text is written as a full line."""

    def __init__(self, stream):
        self.stream = stream
        self._last = None          # same count twice in a row (e.g. 100% then close) prints once

    def write(self, s: str) -> None:
        global _ANSI
        if _ANSI is None:
            import re

            _ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
        text = _ANSI.sub("", s).replace("\r", "\n")
        for part in text.split("\n"):
            part = part.strip()
            key = part.split(" [", 1)[0]          # desc + percentage + n/total (rate/elapsed ignored)
            if part and key != self._last:
                self._last = key
                self.stream.write(f"{time.strftime('%H:%M:%S')} PROGRESS {part}\n")
        self.flush()

    def flush(self) -> None:
        self.stream.flush()


_LINE_TQDM = None


def _line_tqdm_cls():
    """tqdm subclass for line mode: every refresh (incl. set_postfix / set_postfix_str) is
    throttled to one line per `mininterval`; the first and the final (close) lines always print."""
    global _LINE_TQDM
    if _LINE_TQDM is None:
        from tqdm import tqdm

        class _LineTqdm(tqdm):
            def refresh(self, nolock=False, lock_args=None):
                now = self._time()
                last = getattr(self, "_line_last", None)
                if last is not None and now - last < self.mininterval:
                    return False
                self._line_last = now
                return super().refresh(nolock=nolock, lock_args=lock_args)

        _LINE_TQDM = _LineTqdm
    return _LINE_TQDM


def progress(iterable=None, **kw):
    """tqdm wrapper honouring set_progress(); display only, no effect on computation."""
    from tqdm import tqdm

    if _PROGRESS["line"]:
        total = kw.get("total")
        if total is None and iterable is not None and hasattr(iterable, "__len__"):
            total = len(iterable)
        fmt = ("{desc}: {percentage:3.0f}% {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"
               if total is not None else "{desc}: {n_fmt} [{elapsed}, {rate_fmt}{postfix}]")
        kw.update(file=_LineFile(sys.stderr), mininterval=_PROGRESS["interval"],
                  maxinterval=max(_PROGRESS["interval"], 10.0), miniters=1, leave=True, dynamic_ncols=False,
                  bar_format=fmt)
        return _line_tqdm_cls()(iterable, disable=False, **kw)
    kw.setdefault("dynamic_ncols", True)
    kw.setdefault("mininterval", 0.5)
    return tqdm(iterable, disable=_PROGRESS["disable"], file=sys.stderr, **kw)


class _TqdmSafeHandler(logging.StreamHandler):
    """Console handler that prints through tqdm.write so log lines do not break active bars."""

    def emit(self, record):
        try:
            from tqdm import tqdm

            tqdm.write(self.format(record), file=self.stream)
            self.flush()
        except Exception:  # noqa: BLE001
            self.handleError(record)


def get_logger(run_dir: Path | None, name: str = "progressive") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = _TqdmSafeHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if run_dir is not None:
        fh = logging.FileHandler(Path(run_dir) / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger
