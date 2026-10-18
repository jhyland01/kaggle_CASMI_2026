"""VM-side queue runner: executes the runs of a plan JSON sequentially, resumably.

  python runner.py --plan /content/lm/plan_v4.json --data /content/ws/data/lm_v1 --out /content/results

Per run <out>/<name>/: model.pt (weights + resume counters, rewritten every report), progress.json (history),
metrics.json + DONE when finished. Finished runs are skipped, an unfinished model.pt is resumed. A plan entry may set
"best_of": [run names] instead of "hp" -> it takes the hp of the finished run with the lowest objective.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import DEFAULTS, load_data, load_train_keys, log, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    plan = json.load(open(a.plan))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data, vocab = load_data(a.data)
    train_keys = load_train_keys(a.data)
    log(f"GPU {torch.cuda.get_device_name(0)} | plan {[r['name'] for r in plan['runs']]}")
    for run in plan["runs"]:
        d = out / run["name"]
        if (d / "DONE").exists():
            log(f"[{run['name']}] already done - skipping")
            continue
        d.mkdir(parents=True, exist_ok=True)
        if "best_of" in run:
            cands = []
            for n in run["best_of"]:
                mp = out / n / "metrics.json"
                if mp.exists():
                    m = json.load(open(mp))
                    cands.append((m.get("best_objective", m["objective"]), n, m["hparams"]))
            if not cands:
                log(f"[{run['name']}] no finished candidates in {run['best_of']} - skipping")
                continue
            obj, src, hp = min(cands)
            hp = {k: v for k, v in hp.items()}
            hp.update(run.get("hp_override", {}))
            log(f"[{run['name']}] using hp of {src} (objective {obj:.4f})")
            json.dump({"source_run": src, "source_objective": obj, "candidates": [(o, n) for o, n, _ in cands]},
                      open(d / "selection.json", "w"), indent=1)
        else:
            hp = run["hp"]
        minutes = run["minutes"]
        n_reports = max(4, int(round(minutes / run.get("report_every_min", 5))))

        def progress(history, d=d):
            tmp = d / "progress.json.tmp"
            json.dump(history, open(tmp, "w"))
            os.replace(tmp, d / "progress.json")

        t0 = time.time()
        m, model, c = train(hp, data, vocab, minutes, n_reports=n_reports, gen_n=run.get("gen_n", 2000),
                            train_keys=train_keys, ckpt_path=d / "model.pt", tag=run["name"], progress_cb=progress)
        m = {k: v for k, v in m.items() if k != "history"}
        m["hparams"] = {**DEFAULTS, **hp}
        m["wall_min"] = (time.time() - t0) / 60
        json.dump(m, open(d / "metrics.json", "w"), indent=1)
        (d / "DONE").write_text("ok")
        log(f"[{run['name']}] DONE objective {m['objective']:.4f} | val canon {m['val_canon']:.4f} | NP {m['np_canon']:.4f} | "
            f"validity {m.get('validity')}")
        del model
        torch.cuda.empty_cache()
    (out / "ALL_DONE").write_text("ok")
    log("ALL RUNS DONE")


if __name__ == "__main__":
    main()
