"""Optuna architecture/hyper-parameter search for the SMILES LM, then a longer final run of the best config.

Every trial trains for the same wall-clock budget (--trial_minutes of pure training time), so the search finds
the best model *for a given compute budget* (small models get more steps, big models fewer). Objective (lower is
better) = mean of canonical and randomised-SMILES validation loss (nats/token) on held-out molecules.

All state lives under --out (on Drive) so a crashed/preempted VM can simply re-run the same command to resume:
  optuna.db (study), trials.csv / trials.jsonl (one row per finished trial), best_trial.pt, final/smiles_lm.pt, study.log
"""
import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import optuna
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import DEFAULTS, build_model, load_data, load_train_keys, log, train  # noqa: E402
from model import count_params  # noqa: E402

BASELINE = dict(d_model=256, n_layers=4, head_dim=32, ff_mult=2.0, mlp="gelu", pos="learned", dropout=0.1,
                lr=5e-4, weight_decay=0.01, batch_size=512, warmup_steps=1000)   # = Kaggle v2 LM (8 heads)
SEED_CONFIGS = [
    BASELINE,
    dict(d_model=512, n_layers=8, head_dim=64, ff_mult=4.0, mlp="swiglu", pos="rope", dropout=0.0,
         lr=1e-3, weight_decay=0.1, batch_size=512, warmup_steps=500),
    dict(d_model=384, n_layers=6, head_dim=64, ff_mult=4.0, mlp="gelu", pos="learned", dropout=0.0,
         lr=1e-3, weight_decay=0.01, batch_size=512, warmup_steps=500),
]
MAX_PARAMS = 120e6


def suggest(trial):
    p = dict(
        d_model=trial.suggest_categorical("d_model", [256, 384, 512, 640, 768]),
        n_layers=trial.suggest_int("n_layers", 4, 12),
        head_dim=trial.suggest_categorical("head_dim", [32, 64]),
        ff_mult=trial.suggest_categorical("ff_mult", [2.0, 3.0, 4.0]),
        mlp=trial.suggest_categorical("mlp", ["gelu", "swiglu"]),
        pos=trial.suggest_categorical("pos", ["learned", "rope"]),
        dropout=trial.suggest_categorical("dropout", [0.0, 0.05, 0.1]),
        lr=trial.suggest_float("lr", 2e-4, 3e-3, log=True),
        weight_decay=trial.suggest_categorical("weight_decay", [0.0, 0.01, 0.1]),
        batch_size=trial.suggest_categorical("batch_size", [256, 512, 1024]),
        warmup_steps=trial.suggest_categorical("warmup_steps", [200, 500, 1000]),
    )
    return p


def to_hp(p):
    hp = {k: v for k, v in p.items() if k != "head_dim"}
    hp["n_heads"] = p["d_model"] // p["head_dim"]
    return hp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with lm_data.npz / vocab.json / corpus.parquet")
    ap.add_argument("--out", required=True, help="results dir (on Drive)")
    ap.add_argument("--hours", type=float, default=10.0, help="total wall-clock budget incl. final run")
    ap.add_argument("--trial_minutes", type=float, default=15.0)
    ap.add_argument("--final_minutes", type=float, default=90.0)
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of training molecules used in trials")
    ap.add_argument("--study", default="smiles_lm_v3")
    ap.add_argument("--max_trials", type=int, default=1000)
    a = ap.parse_args()
    t_start = time.time()
    deadline = t_start + a.hours * 3600
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    local_db = Path("/content/optuna.db")
    if (out / "optuna.db").exists() and not local_db.exists():
        shutil.copy(out / "optuna.db", local_db)
    storage = optuna.storages.RDBStorage(f"sqlite:///{local_db}", heartbeat_interval=60, grace_period=180)
    study = optuna.create_study(
        study_name=a.study, storage=storage, direction="minimize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=4, interval_steps=1))
    optuna.storages.fail_stale_trials(study)
    if len(study.trials) == 0:
        for cfg in SEED_CONFIGS:
            study.enqueue_trial(cfg)

    data, vocab = load_data(a.data, subsample=a.subsample)
    train_keys = load_train_keys(a.data)
    gpu = torch.cuda.get_device_name(0)
    log(f"GPU {gpu} | study {a.study} | {len(study.trials)} existing trials | deadline in {a.hours:.1f} h")

    def objective(trial):
        p = suggest(trial)
        hp = to_hp(p)
        hp["subsample"] = a.subsample
        n_params = count_params(build_model({**DEFAULTS, **hp}, len(vocab))[0])
        trial.set_user_attr("n_params", n_params)
        if n_params > MAX_PARAMS:
            raise optuna.TrialPruned(f"too many params {n_params / 1e6:.0f}M")

        def report(i, m):
            trial.report(m["objective"], i)
            if trial.should_prune():
                raise optuna.TrialPruned(f"pruned at report {i}: obj {m['objective']:.4f}")

        try:
            m, model, c = train(hp, data, vocab, a.trial_minutes, report=report, n_reports=8, gen_n=1000,
                                train_keys=train_keys, tag=f"trial {trial.number}")
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            raise optuna.TrialPruned("CUDA OOM")
        for k in ("val_canon", "val_rand", "np_canon", "validity", "uniqueness", "novelty", "seq_per_s", "step", "seen"):
            if k in m:
                trial.set_user_attr(k, m[k])
        try:
            best_val = study.best_value
        except ValueError:
            best_val = math.inf
        if m["objective"] < best_val:
            from train import save_ckpt
            save_ckpt(out / "best_trial.pt", model, c, vocab, hp, m, m["history"])
        del model
        gc.collect(); torch.cuda.empty_cache()
        return m["objective"]

    def after_trial(study, ft):
        row = dict(number=ft.number, state=ft.state.name, value=ft.value,
                   minutes=(ft.duration.total_seconds() / 60 if ft.duration else None), **ft.params, **ft.user_attrs)
        with open(out / "trials.jsonl", "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        try:
            df = study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs"))
            df.sort_values("value").to_csv(out / "trials.csv", index=False)
        except Exception as e:
            log(f"trials.csv failed: {e!r}")
        shutil.copy(local_db, out / "optuna.db")
        try:
            log(f"trial {ft.number} {ft.state.name} value={ft.value} | best so far #{study.best_trial.number} "
                f"{study.best_value:.4f} {study.best_params}")
        except ValueError:
            pass

    final_reserve = (a.final_minutes + 15) * 60
    per_trial = (a.trial_minutes + 4) * 60   # + eval / generation overhead
    n_done = 0
    while time.time() + per_trial + final_reserve < deadline and n_done < a.max_trials:
        study.optimize(objective, n_trials=1, callbacks=[after_trial], catch=(FloatingPointError, RuntimeError))
        n_done += 1

    # ---------------- final run of the best config ----------------
    best = study.best_trial
    final_dir = out / "final"
    if (final_dir / "smiles_lm.pt").exists():
        log("final model already exists - done")
        return
    remaining_min = (deadline - time.time()) / 60 - 12
    minutes = max(10.0, min(a.final_minutes, remaining_min))
    p = {k: best.params[k] for k in best.params}
    hp = to_hp(p)
    hp["subsample"] = 1.0
    log(f"FINAL: best trial #{best.number} obj {best.value:.4f} params {p} -> training {minutes:.0f} min on full data")
    if a.subsample < 1.0:
        del data; gc.collect(); torch.cuda.empty_cache()
        data, vocab = load_data(a.data, subsample=1.0)
    m, model, c = train(hp, data, vocab, minutes, n_reports=max(4, int(minutes // 10)), gen_n=5000,
                        train_keys=train_keys, ckpt_path=final_dir / "smiles_lm.pt", tag="final")
    json.dump({"best_trial": best.number, "best_trial_value": best.value, "params": p,
               "final_metrics": {k: v for k, v in m.items() if k != "history"}},
              open(final_dir / "summary.json", "w"), indent=1, default=str)
    log(f"ALL DONE in {(time.time() - t_start) / 3600:.2f} h -> {final_dir / 'smiles_lm.pt'}")


if __name__ == "__main__":
    main()

