"""Stage 0.5-A: point-wise P (interpolation_residual / linear / xmp / zero_init, legacy encoding)
retrained on the Stage 0 spatial split, out-of-fold (OOF) cross-fitting and the P-prediction cache.

Reused (unchanged): progressive.model.build_model, progressive.train.train_model (teacher forcing,
full_mse, AdamW, grad clip, milestone checkpoints epoch_EEE.pt), progressive.forward.build_forward /
budget_code, progressive.data.AffineNorm, progressive.utils.seed_everything.

P inference (sparse only):  z = (Y - mu_P) / sigma_P at Omega_K, zero elsewhere, m = Omega_K mask,
c = budget_code(K) -> model output r (normalized units, [B, N]) -> Xhat^P = mu_P + sigma_P r (V)
-> hard DC in V: Xhat^P[Omega_K] = Y exactly -> ehat = Xhat^P - Interp_lin(Y) (V); ehat[Omega_K] = 0
exactly. mu_P, sigma_P are the train-only normalization of THAT model (full P: all train centers;
fold model f: its own training centers). The progressive validation loop applies DC in normalized
units; Stage 0.5 applies it in V so that observed values are copied bit-exactly.

OOF (2-fold, spatial blocks): every TRAIN-labelled split block (Stage 0 block grid) gets a fold id
(seeded permutation, greedy balance of train-center counts). Model M_f predicts the positions whose
block has fold f and is trained on train centers of the other fold(s) that are farther than `buffer`
(Chebyshev, grid cells) from every fold-f cell. F and B share the XY fold.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from src.progressive.data import AffineNorm
from src.progressive.forward import ForwardProcess, budget_code, build_forward
from src.progressive.model import build_model, count_parameters
from src.progressive.train import train_model
from src.progressive.utils import _clean, save_csv, save_json, seed_everything

from .probes import interp_linear_sparse
from .sparse import SparseView, require_sparse

TRAIN_KEYS = ("batch_size", "epochs", "lr", "weight_decay", "grad_clip", "loss", "state_mode", "include_full_budget",
              "exclude_budgets", "save_epochs", "max_batches_per_epoch", "val_budgets", "extra_val_criteria",
              "schedule_lr")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_hash(norm: AffineNorm) -> str:
    return hashlib.sha256(np.array([norm.mean, norm.std], dtype=np.float64).tobytes()).hexdigest()


def p_forward(cfg_forward: dict, n: int) -> ForwardProcess:
    fwd = build_forward(cfg_forward, n)
    if fwd.pattern != "nested_uniform" or not fwd.include_endpoints:
        raise ValueError("Stage 0.5 P uses nested_uniform with endpoints (Stage 0 contract)")
    return fwd


def train_cfg(cfg_p_train: dict) -> dict:
    """The progressive train section actually passed to train_model (Stage 0.5-only keys removed)."""
    out = {k: cfg_p_train[k] for k in TRAIN_KEYS if k in cfg_p_train}
    if out.get("state_mode", "teacher_forced") != "teacher_forced" or out.get("loss", "full_mse") != "full_mse":
        raise ValueError("Stage 0.5 P: teacher_forced + full_mse only")
    return out


def train_p(name: str, x_train_v: np.ndarray, x_val_v: np.ndarray, cfg: dict, fwd: ForwardProcess, out_dir: Path,
            device: torch.device, seed: int, logger, meta: dict) -> dict:
    """Fresh initialization (seed) -> train on x_train_v (float [M, N] V) -> milestone checkpoints.
    x_val_v is used ONLY for the per-epoch logging curve inside train_model (never for selection:
    the primary checkpoint is the fixed epoch `p_train.primary_epoch`)."""
    n = fwd.n
    norm = AffineNorm.fit(x_train_v)
    seed_info = seed_everything(seed, bool(cfg["p_train"].get("deterministic", True)))
    model = build_model(cfg["p_model"], n).to(device)
    init_sha = weights_sha256(model.state_dict())
    ct = train_cfg(cfg["p_train"])
    meta = dict(meta, model_cfg=cfg["p_model"], norm=norm.to_dict(), n_train_waves=int(x_train_v.shape[0]),
                train_cfg=ct, seed=int(seed), name=name)
    t0 = time.perf_counter()
    info = train_model(model, norm.apply(np.asarray(x_train_v, np.float64)).astype(np.float32),
                       norm.apply(np.asarray(x_val_v, np.float64)).astype(np.float32), fwd, ct, cfg["p_model"]["cond"],
                       out_dir, device, seed, _clean(dict(meta=meta)), logger)
    ms = {}
    for m in info["milestones"]:
        st = torch.load(m["exact_checkpoint"], map_location="cpu", weights_only=True)["model_state"]
        ms[int(m["epoch"])] = dict(path=m["exact_checkpoint"], sha256=m["exact_sha256"], weights_sha256=weights_sha256(st),
                                   val_score_norm=m["exact_val_score"])
    primary = int(cfg["p_train"]["primary_epoch"])
    if primary not in ms:
        raise RuntimeError(f"primary epoch {primary} has no milestone checkpoint (save_epochs={ct.get('save_epochs')})")
    hist = [dict(model=name, epoch=h["epoch"], train_loss_norm=h["train_loss"], val_missing_rmse_norm=h["val_missing_rmse_norm"],
                 batches=h["batches"], epoch_seconds=h["epoch_seconds"],
                 **{f"val_K{k}_norm": v for k, v in h["val_per_budget"].items()}) for h in info["history"]]
    save_csv(hist, out_dir / "history.csv")
    summary = dict(name=name, norm=norm.to_dict(), norm_sha256=norm_hash(norm), n_train_waves=int(x_train_v.shape[0]),
                   n_logging_waves=int(x_val_v.shape[0]), seed=seed_info, init_param_sha256=init_sha,
                   n_params=count_parameters(model), optimizer_updates=info["cost"]["optimizer_updates"],
                   updates_per_epoch=info["history"][0]["batches"] if info["history"] else None,
                   train_seconds=time.perf_counter() - t0, train_device=str(device),
                   peak_memory_bytes=info.get("peak_memory_bytes"), milestones=ms, primary_epoch=primary,
                   best_epoch_by_logging_curve=info["best_epoch"],
                   best_note="best.pt is written by train_model but NEVER used; primary = fixed epoch",
                   train_budgets=info["train_budgets"], val_logging_budgets=info["val_budgets"])
    save_json(summary, out_dir / "p_summary.json")
    return dict(summary=summary, history=hist)


def weights_sha256(state_dict: dict) -> str:
    """Run-independent hash of the parameter tensors only (the checkpoint FILE hash also covers run metadata)."""
    h = hashlib.sha256()
    for k, t in sorted(state_dict.items()):
        h.update(k.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_p(ckpt: str | Path, cfg_model: dict, n: int, device: torch.device, expect_sha: str | None = None):
    ckpt = Path(ckpt)
    sha = file_sha256(ckpt)
    if expect_sha is not None and sha != expect_sha:
        raise RuntimeError(f"checkpoint hash mismatch for {ckpt}")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = build_model(cfg_model, n)
    model.load_state_dict(state["model_state"])
    model.to(device).eval()
    return model, dict(path=str(ckpt), sha256=sha, epoch=int(state["epoch"]), meta=state.get("meta"))


class PPredictor:
    """Sparse-only P inference (see module docstring). Deterministic for a fixed device / batch split."""

    def __init__(self, model, norm: AffineNorm, fwd: ForwardProcess, cond_mode: str, device: torch.device,
                 batch: int = 2048, tag: str = ""):
        self.model, self.norm, self.fwd, self.cond, self.device, self.batch, self.tag = (
            model, norm, fwd, cond_mode, device, int(batch), tag)

    @torch.no_grad()
    def predict(self, view: SparseView) -> dict:
        """view [B, Q, K] -> xhat [B, Q, N], ehat [B, Q, N] (float64, V)."""
        view = require_sparse(view)
        b, q, k = view.values.shape
        n = view.n
        vals = view.values.reshape(b * q, k)
        z = np.zeros((b * q, n), np.float32)
        z[:, view.idx] = ((vals - self.norm.mean) / self.norm.std).astype(np.float32)
        m = torch.as_tensor(view.mask, device=self.device)
        c_val = float(budget_code(k, n, self.fwd.schedule.k_min, self.cond))
        out = np.empty((b * q, n), np.float64)
        for i in range(0, b * q, self.batch):
            zz = torch.as_tensor(z[i:i + self.batch], device=self.device)
            mm = m.expand(zz.shape[0], n)
            c = torch.full((zz.shape[0],), c_val, device=self.device)
            out[i:i + self.batch] = self.model(zz, mm, c).double().cpu().numpy()
        xhat = self.norm.mean + self.norm.std * out
        xhat[:, view.idx] = vals                                   # hard DC in V (exact copy)
        xhat = xhat.reshape(b, q, n)
        p = interp_linear_sparse(view)
        ehat = xhat - p
        return dict(xhat=xhat, ehat=ehat)


# ---------------------------------------------------------------------------
# OOF folds
# ---------------------------------------------------------------------------
def assign_folds(labels: np.ndarray, block_size: int, train_center_blocks: np.ndarray, n_folds: int, seed: int,
                 train_code: int = 0) -> dict:
    """Fold id per TRAIN-labelled split block; returns fold_map [ny, nx] (-1 outside train cells) and a
    table. Greedy balance of train-center counts over a seeded block permutation (ties -> lower fold)."""
    ny, nx = labels.shape
    bs = int(block_size)
    nby, nbx = -(-ny // bs), -(-nx // bs)
    trc = np.asarray(train_center_blocks)
    cnt = np.zeros((nby, nbx), np.int64)
    np.add.at(cnt, ((trc // nx) // bs, (trc % nx) // bs), 1)
    blocks = []
    for by in range(nby):
        for bx in range(nbx):
            cell = labels[by * bs:(by + 1) * bs, bx * bs:(bx + 1) * bs]
            if (cell == train_code).any():
                blocks.append((by, bx))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    load = np.zeros(n_folds, np.int64)
    fold_of = {}
    for i in order:
        by, bx = blocks[i]
        f = int(np.argmin(load))
        fold_of[(by, bx)] = f
        load[f] += cnt[by, bx]
    fold_map = np.full(labels.shape, -1, np.int64)
    for (by, bx), f in fold_of.items():
        sl = (slice(by * bs, (by + 1) * bs), slice(bx * bs, (bx + 1) * bs))
        fold_map[sl] = np.where(labels[sl] == train_code, f, -1)
    table = [dict(block_row=by, block_col=bx, fold=f, n_train_centers=int(cnt[by, bx])) for (by, bx), f in
             sorted(fold_of.items())]
    return dict(fold_map=fold_map, table=table, centers_per_fold=load.tolist(), seed=int(seed), n_folds=int(n_folds),
                block_size=bs, rule="seeded permutation of train split blocks, greedy assignment to the fold with "
                                    "fewer train centers so far (ties -> lower fold id)")


def fold_training_centers(fold_map: np.ndarray, center_blocks: np.ndarray, f: int, buffer: int) -> dict:
    """Training centers of M_f: train centers NOT in fold f and farther than `buffer` (Chebyshev) from
    every fold-f cell. Returns kept / removed center blocks."""
    nx = fold_map.shape[1]
    cb = np.asarray(center_blocks)
    fc = fold_map.ravel()[cb]
    near = binary_dilation(fold_map == f, structure=np.ones((2 * buffer + 1,) * 2, bool)) if buffer > 0 else (fold_map == f)
    other = fc != f
    keep = other & ~near.ravel()[cb]
    return dict(keep=cb[keep], removed_buffer=cb[other & ~keep], predicted_centers=cb[fc == f],
                n_other=int(other.sum()), nx=nx)


def min_chebyshev(a_blocks: np.ndarray, b_blocks: np.ndarray, nx: int) -> int | None:
    """Minimum Chebyshev grid distance between two block sets (None if either is empty)."""
    a, b = np.asarray(a_blocks), np.asarray(b_blocks)
    if a.size == 0 or b.size == 0:
        return None
    ar, ac = a // nx, a % nx
    best = None
    for i in range(0, b.size, 2048):
        br, bc = b[i:i + 2048] // nx, b[i:i + 2048] % nx
        d = np.maximum(np.abs(ar[:, None] - br[None]), np.abs(ac[:, None] - bc[None])).min()
        best = int(d) if best is None else min(best, int(d))
    return best


# ---------------------------------------------------------------------------
# prediction cache: ehat[J_K] per (tag, segment, K), rows = unique positions (sorted storage blocks)
# ---------------------------------------------------------------------------
class PredictionCache:
    """Disk (.npy memmap) cache of ehat at missing indices, float32 [U, N - K] (V). Provenance key:
    positions sha, K, mask sha, checkpoint sha(s), fold id per row, normalization sha(s), epoch.
    An existing cache file is reused only if its provenance JSON is identical."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.stats = dict(built=0, reused=0, rows_predicted=0, bytes=0, seconds=0.0)

    def path(self, tag: str, seg: str, k: int) -> Path:
        return self.root / tag / f"{seg}_K{k}.npy"

    def get_or_build(self, tag: str, seg: str, k: int, prov: dict, build) -> np.ndarray:
        p = self.path(tag, seg, k)
        pj = p.with_suffix(".json")
        prov = json.loads(json.dumps(_clean(prov)))
        if p.exists() and pj.exists() and json.loads(pj.read_text()) == prov:
            self.stats["reused"] += 1
            return np.load(p, mmap_mode="r")
        p.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        arr = build()
        np.save(p, arr.astype(np.float32))
        pj.write_text(json.dumps(prov, indent=1))
        self.stats["built"] += 1
        self.stats["rows_predicted"] += int(arr.shape[0])
        self.stats["bytes"] += int(p.stat().st_size)
        self.stats["seconds"] += time.perf_counter() - t0
        return np.load(p, mmap_mode="r")

    def total_bytes(self) -> int:
        return int(sum(f.stat().st_size for f in self.root.rglob("*.npy")))
