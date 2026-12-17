"""Checkpoint metadata, v0.1 migration and compatibility checks (v0.2).

A checkpoint stores `meta` (plain JSON-able types) describing everything that gives
the weights their meaning:
    model   : resolved model kwargs, input_spec, parameter count
    cond    : conditioning mode + definition string + version, N and TRAINING K_min
    forward : pattern, endpoint policy, priority seed, priority order, training schedule
    train   : actual training budgets, loss, state mode (teacher_forced | rollout) ...
    norm    : train-only affine normalization;  split_hash; data provenance; seed; code
    encoding: (v0.4) input representation: legacy, or SPD version / bounds / delta / mode /
              mask channel / eps law + noise seed policy / schedule type, bounds, alpha init.
              Checkpoints without it (v0.1-v0.3) are legacy. The learned alpha of a given
              checkpoint is stored next to the weights (state['spd_schedule']) and must match
              the alpha computed from the loaded rho (check_spd_schedule).
At load time `check_compat` compares the checkpoint against the current run and
raises CheckpointIncompatible listing every mismatch. Evaluation-only settings
(eval.budgets, eval.heldout_budgets, eval.reverse_steps, eval.reverse_budgets) may
change; training settings (forward.*, model.*, conditioning) may not. The
conditioning of a loaded model is ALWAYS computed from the checkpoint's own N /
K_min / mode, never re-derived from the current config.
"""
from __future__ import annotations

import numpy as np

from .forward import budget_code, mask_at_budget
from .model import ResidualMLP, count_parameters, resolve_model_cfg
from .spd import describe_encoding, resolve_encoding_cfg, schedule_state, spd_encoder_of
from .unroll import resolve_unroll_cfg

CKPT_VERSION = "progressive-ckpt-v2"
COND_VERSION = "budget_code-v1"
COND_DEFINITIONS = {
    "log_budget": "c = log(N/K) / log(N/K_min)",
    "linear_budget": "c = (N-K) / (N-K_min)",
    "none": "c = 0",
}


class CheckpointIncompatible(ValueError):
    pass


def mask_rule(pattern: str) -> str:
    if pattern == "independent_uniform":
        return "independent: round_half_up(linspace(0, N-1, K)) per K"
    return "nested: first K entries of the stored priority order"


def build_meta(model, model_cfg: dict, n: int, fwd, train_budgets: list[int], cfg_train: dict, cond_mode: str,
               norm: dict, split_hash: str, data_prov: dict, seed: int, code: dict) -> dict:
    fd = fwd.to_dict()
    return dict(
        ckpt_version=CKPT_VERSION,
        model=dict(cfg=resolve_model_cfg(model_cfg), input_spec=getattr(model, "input_spec", type(model).__name__),
                   n_params=count_parameters(model)),
        cond=dict(mode=cond_mode, definition=COND_DEFINITIONS[cond_mode], version=COND_VERSION, n=int(n),
                  k_min=int(fwd.schedule.k_min)),
        forward=dict(fd, mask_rule=mask_rule(fwd.pattern)),
        train=dict(budgets=[int(k) for k in train_budgets], loss=cfg_train.get("loss", "full_mse"),
                   state_mode=cfg_train.get("state_mode", "teacher_forced"),
                   rollout={k: cfg_train.get(k) for k in ("rollout_prob", "rollout_steps", "rollout_warmup_epochs",
                                                           "rollout_weight", "rollout_method")},
                   unroll=(resolve_unroll_cfg(cfg_train.get("unroll")) if cfg_train.get("state_mode") == "unrolled"
                           else None),
                   extra_val_criteria=list(cfg_train.get("extra_val_criteria") or []),
                   include_full_budget=bool(cfg_train.get("include_full_budget", False)),
                   schedule_lr=cfg_train.get("schedule_lr"),          # v0.4.1 training provenance only
                   save_epochs=list(cfg_train.get("save_epochs") or []),
                   exclude_budgets=list(cfg_train.get("exclude_budgets") or [])),
        norm=dict(norm), split_hash=split_hash, data=data_prov, seed=int(seed), code=code,
        encoding=describe_encoding(spd_encoder_of(model).cfg if spd_encoder_of(model) is not None
                                   else dict(mode="legacy"), seed),
    )


def canonical_model_cfg(cfg: dict) -> dict:
    """Canonical comparison form of a (resolved or raw) model cfg; does not modify `cfg`.
    v0.4 SPD descriptions without `amplitude` become amplitude=1.0 (v0.4.1)."""
    return resolve_model_cfg(dict(cfg))


def encoding_of(meta: dict) -> dict:
    """Resolved encoding of a checkpoint; v0.1-v0.3 checkpoints (no entry) are legacy.
    v0.4 SPD checkpoints (no `amplitude`) canonicalize to amplitude=1.0."""
    return resolve_encoding_cfg((meta.get("model") or {}).get("cfg", {}).get("input_encoding"))


def check_spd_schedule(ck: dict, model, atol: float = 1e-6) -> dict | None:
    """Verify the stored per-checkpoint alpha equals the alpha of the loaded weights.

    Returns the effective {alpha, rho} (None for non-learned encodings). Raises
    CheckpointIncompatible if a learned schedule has no stored value or they differ."""
    eff = schedule_state(spd_encoder_of(model))
    stored = ck.get("spd_schedule")
    if eff is None:
        if stored is not None:
            raise CheckpointIncompatible("checkpoint stores a learned schedule but the model has none")
        return None
    if stored is None or abs(stored["alpha"] - eff["alpha"]) > atol or abs(stored["rho"] - eff["rho"]) > atol:
        raise CheckpointIncompatible(f"stored schedule {stored} != loaded weights {eff}")
    return eff


def migrate_v01(ck: dict) -> dict:
    """Explicit migration of a v0.1 checkpoint (no `meta`).

    v0.1 stored model_cfg, n, forward (incl. schedule budgets and priority order), norm,
    split_hash, cond_mode and train_budgets. Training K_min is the last schedule budget
    (the v0.1 schedule always ended at K_min); v0.1 only had the 2N-input `mlp` and the
    same budget_code definitions. If any of these fields is missing, refuse.
    """
    required = ("model_cfg", "n", "forward", "norm", "split_hash", "cond_mode", "train_budgets")
    missing = [k for k in required if k not in ck]
    if missing:
        raise CheckpointIncompatible(
            f"checkpoint has no v0.2 metadata and lacks v0.1 fields {missing}; it cannot be migrated safely. "
            "Retrain with the current code (python experiments/01_progressive_benchmark.py ...).")
    mcfg = resolve_model_cfg(ck["model_cfg"])
    if mcfg["name"] != "mlp":
        raise CheckpointIncompatible("v0.1 checkpoint with a model other than 'mlp' is unexpected; retrain")
    sched = ck["forward"]["schedule"]
    return dict(
        ckpt_version="progressive-ckpt-v1 (migrated)", migrated_from="v0.1",
        model=dict(cfg=mcfg, input_spec=ResidualMLP.input_spec, n_params=None),
        cond=dict(mode=ck["cond_mode"], definition=COND_DEFINITIONS[ck["cond_mode"]], version=COND_VERSION,
                  n=int(ck["n"]), k_min=int(sched["budgets"][-1])),
        forward=dict(ck["forward"], mask_rule=mask_rule(ck["forward"]["pattern"])),
        train=dict(budgets=[int(k) for k in ck["train_budgets"]], loss=ck.get("loss"), state_mode="teacher_forced"),
        norm=ck["norm"], split_hash=ck["split_hash"], data=None, seed=ck.get("seed"), code=None,
    )


def load_meta(ck: dict) -> dict:
    if "meta" in ck:
        meta = ck["meta"]
        if meta.get("ckpt_version") != CKPT_VERSION:
            raise CheckpointIncompatible(f"unknown checkpoint version {meta.get('ckpt_version')!r}")
        return meta
    return migrate_v01(ck)


def check_compat(meta: dict, *, n: int, fwd, cond_mode: str, model_cfg: dict, norm, split_hash: str,
                 eval_budgets: list[int]) -> None:
    """Raise CheckpointIncompatible with every mismatch between checkpoint and current run."""
    p: list[str] = []
    if meta["cond"]["n"] != n:
        p.append(f"waveform length N: checkpoint {meta['cond']['n']} vs data {n}")
    if meta["split_hash"] != split_hash:
        p.append("split hash differs (data files / seed / split config changed)")
    if not (np.isclose(meta["norm"]["mean"], norm.mean) and np.isclose(meta["norm"]["std"], norm.std)):
        p.append(f"normalization differs: checkpoint {meta['norm']['mean']:.6g}/{meta['norm']['std']:.6g} "
                 f"vs train stats {norm.mean:.6g}/{norm.std:.6g}")
    cur_model = resolve_model_cfg(model_cfg)
    ck_model = canonical_model_cfg(meta["model"]["cfg"])
    ck_enc, cur_enc = encoding_of(meta), resolve_encoding_cfg(model_cfg.get("input_encoding"))
    if ck_enc != cur_enc:
        p.append(f"input encoding differs: checkpoint {ck_enc} vs current {cur_enc} "
                 "(an SPD checkpoint needs the same model.input_encoding; legacy checkpoints need mode=legacy)")
    if cur_model != ck_model:
        p.append(f"model config differs: checkpoint {ck_model} vs current {cur_model} "
                 "(evaluate with the checkpoint's model settings)")
    ck_f = meta["forward"]
    cur_f = fwd.to_dict()
    for key in ("pattern", "include_endpoints"):
        if ck_f.get(key) != cur_f[key]:
            p.append(f"forward.{key}: checkpoint {ck_f.get(key)!r} vs current {cur_f[key]!r}")
    if ck_f.get("order") != cur_f["order"]:
        p.append("priority order differs (pattern / priority_seed / N changed)")
    if list(ck_f["schedule"]["budgets"]) != list(fwd.schedule.budgets):
        p.append(f"training schedule differs: checkpoint {ck_f['schedule']['budgets']} vs current "
                 f"{list(fwd.schedule.budgets)} (use eval.reverse_budgets for evaluation-only paths)")
    if meta["cond"]["k_min"] != fwd.schedule.k_min:
        p.append(f"training K_min differs: checkpoint {meta['cond']['k_min']} vs current {fwd.schedule.k_min} "
                 "(changes c(K) for every K)")
    if meta["cond"]["mode"] != cond_mode:
        p.append(f"conditioning mode: checkpoint {meta['cond']['mode']} vs current {cond_mode}")
    # same-K semantics: observation mask and conditioning value
    order = None if ck_f.get("order") is None else np.asarray(ck_f["order"])
    for k in eval_budgets:
        if not 1 <= k <= n or meta["cond"]["n"] != n:
            continue
        m_ck = mask_at_budget(n, k, ck_f["pattern"], order)
        if not np.array_equal(m_ck, fwd.mask(k)):
            p.append(f"K={k}: observation mask differs from the checkpoint's mask rule")
        c_ck = float(budget_code(k, meta["cond"]["n"], meta["cond"]["k_min"], meta["cond"]["mode"]))
        c_cur = float(budget_code(k, n, fwd.schedule.k_min, cond_mode))
        if not np.isclose(c_ck, c_cur):
            p.append(f"K={k}: conditioning c(K) {c_cur:.6g} (current config) != {c_ck:.6g} (checkpoint)")
    if p:
        raise CheckpointIncompatible("checkpoint incompatible with this run:\n  - " + "\n  - ".join(dict.fromkeys(p)))
