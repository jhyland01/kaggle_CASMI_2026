"""Time-budgeted SMILES-LM training with all data resident on the GPU.

Throughput design (vs the Kaggle v2 notebook):
  * tokenised variants live in one int16 GPU tensor; batches are gathered on-GPU (no DataLoader / Python tokenising)
  * length bucketing: draw k*B molecules, sort by length, split into k batches -> little padding
  * bf16 autocast, flash attention (causal, no padding mask), fused AdamW, no per-step host syncs
  * LR schedule is a function of elapsed *training* time, so every model gets the same compute budget

CLI (single run):  python train.py --data <dir with lm_data.npz> --out <dir> --minutes 15 --d_model 512 ...
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BOS, EOS, PAD, MAX_LEN  # noqa: E402
from model import DecoderConfig, SmilesDecoder, count_params  # noqa: E402

DEFAULTS = dict(
    d_model=256, n_layers=4, n_heads=8, ff_mult=2.0, mlp="gelu", pos="learned", dropout=0.1,  # = Kaggle v2 LM
    lr=5e-4, min_lr_ratio=0.02, weight_decay=0.01, batch_size=512, micro_batch=0, warmup_steps=500, max_grad_norm=1.0,
    augment_p=0.5, w_coconut=1.0, w_train_other=1.0, w_train_e180=0.3, w_chembl=1.0, w_pubchem=1.0,
    core_cooldown=0.0, subsample=1.0, bucket_k=8, compile=False, seed=0,
)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class GPUData:
    def __init__(self, npz_path, device, subsample=1.0, seed=0):
        d = np.load(npz_path)
        self.device = device
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.tok = T(d["train_tok"])                       # int16
        self.start = T(d["train_start"])                   # int64
        self.len = T(d["train_len"].astype(np.int64))
        self.vstart = T(d["train_vstart"])
        self.vcount = T(d["train_vcount"].astype(np.int64))
        self.source = T(d["train_source"].astype(np.int64))
        n = len(d["train_vcount"])
        self.keep = torch.ones(n, dtype=torch.bool, device=device)
        if subsample < 1.0:
            g = torch.Generator(device="cpu").manual_seed(seed)
            self.keep = (torch.rand(n, generator=g) < subsample).to(device)
        self.evals = {}
        for name in ("val_canon", "val_rand", "np_canon", "np_rand"):
            self.evals[name] = (T(d[f"{name}_tok"]), T(d[f"{name}_start"]), T(d[f"{name}_len"].astype(np.int64)))
        self.n_mols = int(self.keep.sum())

    SOURCES = ["coconut", "train_other", "train_e180", "chembl", "pubchem"]

    def set_weights(self, w_coconut, w_train_other, w_train_e180, w_chembl=1.0, w_pubchem=1.0):
        w = torch.tensor([w_coconut, w_train_other, w_train_e180, w_chembl, w_pubchem], device=self.device,
                         dtype=torch.float64)[self.source]
        w = w * self.keep
        self.cdf = torch.cumsum(w, 0)
        self.cdf = self.cdf / self.cdf[-1]
        share = {k: round(float((w * (self.source == i)).sum() / w.sum()), 4) for i, k in enumerate(self.SOURCES)
                 if bool((self.source == i).any())}
        return share

    def gather(self, tok, st, ln):
        """(st, ln) of B sequences that include BOS..EOS -> x (B,L), y (B,L) right padded, L multiple of 8."""
        Lmax = int(ln.max()) - 1
        L = min(((Lmax + 7) // 8) * 8, MAX_LEN)
        ar = torch.arange(L + 1, device=self.device)
        idx = (st[:, None] + ar[None]).clamp_(max=tok.numel() - 1)
        seq = tok[idx].long()
        seq = torch.where(ar[None] < ln[:, None], seq, torch.full_like(seq, PAD))
        return seq[:, :-1], seq[:, 1:]

    def batches(self, B, k, augment_p):
        """Yield k length-bucketed training batches."""
        N = B * k
        u = torch.rand(N, device=self.device, dtype=torch.float64)
        mol = torch.searchsorted(self.cdf, u).clamp_(max=self.cdf.numel() - 1)
        cnt = self.vcount[mol]
        aug = (torch.rand(N, device=self.device) < augment_p) & (cnt > 1)
        rnd = 1 + (torch.rand(N, device=self.device) * (cnt - 1)).long()
        vi = torch.where(aug, torch.minimum(rnd, cnt - 1), torch.zeros_like(cnt))
        seq = self.vstart[mol] + vi
        st, ln = self.start[seq], self.len[seq]
        order = torch.argsort(ln).view(k, B)
        for j in torch.randperm(k).tolist():
            o = order[j]
            yield self.gather(self.tok, st[o], ln[o])


@torch.no_grad()
def eval_loss(model, data, name, B=1024):
    tok, st, ln = data.evals[name]
    order = torch.argsort(ln)
    model.eval()
    tot = torch.zeros((), device=data.device, dtype=torch.float64)
    n = 0
    for i in range(0, len(order), B):
        o = order[i:i + B]
        x, y = data.gather(tok, st[o], ln[o])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        tot += F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=PAD, reduction="sum")
        n += int((y != PAD).sum())
    model.train()
    return float(tot) / max(n, 1)


def gen_metrics(model, id_to_tok, n=1000, train_keys=None, batch=500, temperature=1.0):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    smis = []
    for i in range(0, n, batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rows = model.sample(min(batch, n - i), BOS, EOS, temperature=temperature, max_len=MAX_LEN - 1)
        smis += ["".join(id_to_tok.get(t, "") for t in r) for r in rows]
    keys = []
    for s in smis:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            try:
                keys.append(Chem.MolToInchiKey(m)[:14])
            except Exception:
                pass
    validity = len(keys) / max(len(smis), 1)
    uniq = len(set(keys)) / max(len(keys), 1)
    novel = (sum(k not in train_keys for k in set(keys)) / max(len(set(keys)), 1)) if train_keys is not None else float("nan")
    return dict(validity=validity, uniqueness=uniq, novelty=novel), smis[:10]


def build_model(hp, vocab_size):
    c = DecoderConfig(vocab_size=vocab_size, d_model=hp["d_model"], n_layers=hp["n_layers"], n_heads=hp["n_heads"],
                      ff_mult=hp["ff_mult"], mlp=hp["mlp"], pos=hp["pos"], dropout=hp["dropout"], max_len=MAX_LEN, pad_id=PAD)
    return SmilesDecoder(c), c


def train(hp, data, vocab, minutes, report=None, n_reports=8, gen_n=1000, train_keys=None, ckpt_path=None, tag="",
          progress_cb=None):
    """Train for `minutes` of pure training time. `report(i, metrics)` is called n_reports times (may raise to prune).
    Returns (metrics, model, decoder_config)."""
    hp = {**DEFAULTS, **hp}
    torch.manual_seed(hp["seed"])
    dev = data.device
    share = data.set_weights(hp["w_coconut"], hp["w_train_other"], hp["w_train_e180"], hp["w_chembl"], hp["w_pubchem"])
    model, c = build_model(hp, len(vocab))
    model.to(dev)
    n_params = count_params(model)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": hp["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=hp["lr"], betas=(0.9, 0.95), fused=True)
    fwd = torch.compile(model, dynamic=True) if hp["compile"] else model
    budget = minutes * 60.0
    log(f"[{tag}] params {n_params / 1e6:.2f}M | budget {minutes:.1f} min | mols {data.n_mols:,} | share {share} | hp {json.dumps(hp)}")

    rewarm = {"from": 0, "steps": hp["warmup_steps"]}

    def lr_at(step, frac):
        warm = min(1.0, (step - rewarm["from"] + 1) / rewarm["steps"])
        cos = hp["min_lr_ratio"] + (1 - hp["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * min(frac, 1.0)))
        return hp["lr"] * warm * cos

    step, seen, tokens = 0, 0, 0
    run_loss = torch.zeros((), device=dev)
    run_n = 0
    train_time, next_report, ri = 0.0, budget / n_reports, 0
    history = []
    if ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ts = ck.get("train_state")
        ck_hp = ck.get("hparams") or {}
        same_hp = bool(ck_hp) and all(hp.get(k) == v for k, v in ck_hp.items()) and \
            all(hp[k] == DEFAULTS.get(k) for k in hp if k not in ck_hp)
        if ts and same_hp and abs(ts["minutes"] - minutes) < 1e-6 and ts["n_reports"] == n_reports:
            model.load_state_dict(ck["state_dict"])
            step, seen, tokens, train_time, ri = ts["step"], ts["seen"], ts["tokens"], ts["train_time"], ts["ri"]
            history = ck.get("history", [])
            next_report = (ri + 1) * budget / n_reports
            rewarm.update({"from": step, "steps": 200})
            log(f"[{tag}] RESUMED from {ckpt_path}: step {step}, {train_time / 60:.1f}/{minutes:.0f} min, report {ri}/{n_reports}")
        del ck
    t_last = time.time()
    model.train()
    done = False
    mb = hp["micro_batch"] if hp.get("micro_batch", 0) > 0 else (256 if n_params > 60_000_000 else hp["batch_size"])
    in_cooldown = False
    while not done:
        if hp.get("core_cooldown", 0.0) > 0 and not in_cooldown and (train_time / budget) >= (1.0 - hp["core_cooldown"]):
            in_cooldown = True
            c_share = data.set_weights(hp["w_coconut"], hp["w_train_other"], hp["w_train_e180"], 0.0, 0.0)
            log(f"[{tag}] core_cooldown triggered at {train_time / 60:.1f} min -> share {c_share}")
        for x, y in data.batches(hp["batch_size"], hp["bucket_k"], hp["augment_p"]):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, train_time / budget)
            opt.zero_grad(set_to_none=True)
            B = x.shape[0]
            step_loss = torch.zeros((), device=dev)
            for i in range(0, B, mb):
                xb, yb = x[i:i + mb], y[i:i + mb]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = fwd(xb)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1), ignore_index=PAD)
                w_mb = xb.shape[0] / B
                (loss * w_mb).backward()
                step_loss += loss.detach() * w_mb
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp["max_grad_norm"])
            opt.step()
            run_loss += step_loss
            run_n += 1
            step += 1
            seen += B
            tokens += x.numel()
            if step % 50 == 0:
                torch.cuda.synchronize()
                now = time.time()
                train_time += now - t_last
                t_last = now
                if not math.isfinite(float(run_loss)):
                    raise FloatingPointError("non-finite training loss")
                if train_time >= next_report or train_time >= budget:
                    ri += 1
                    final = train_time >= budget
                    m = dict(step=step, seen=seen, train_min=train_time / 60, train_loss=float(run_loss) / run_n,
                             val_canon=eval_loss(model, data, "val_canon"), val_rand=eval_loss(model, data, "val_rand"),
                             np_canon=eval_loss(model, data, "np_canon"), seq_per_s=seen / train_time,
                             tok_per_s=tokens / train_time, lr=lr_at(step, train_time / budget))
                    m["objective"] = 0.5 * (m["val_canon"] + m["val_rand"])
                    history.append(m)
                    run_loss.zero_(); run_n = 0
                    log(f"[{tag}] {ri}/{n_reports} step {step} | {m['train_min']:.1f} min | train {m['train_loss']:.4f} | "
                        f"val canon {m['val_canon']:.4f} rand {m['val_rand']:.4f} | NP {m['np_canon']:.4f} | "
                        f"obj {m['objective']:.4f} | {m['seq_per_s']:.0f} seq/s | lr {m['lr']:.2e}")
                    if ckpt_path is not None:
                        save_ckpt(ckpt_path, model, c, vocab, hp, m, history,
                                  train_state=dict(step=step, seen=seen, tokens=tokens, train_time=train_time, ri=ri,
                                                   minutes=minutes, n_reports=n_reports, finished=final))
                        prev_best = min((h["objective"] for h in history[:-1]), default=math.inf)
                        if m["objective"] < prev_best:
                            save_ckpt(Path(ckpt_path).with_name("best.pt"), model, c, vocab, hp, m, history)
                            log(f"[{tag}] new best objective {m['objective']:.4f} -> best.pt")
                        if progress_cb is not None:
                            progress_cb(history)
                    if report is not None and not final:
                        report(ri, m)
                    next_report += budget / n_reports
                    t_last = time.time()  # exclude eval time from the budget
                    if final:
                        done = True
                        break
    final_m = dict(history[-1])
    final_m.update(n_params=n_params, minutes=minutes)
    try:
        g, examples = gen_metrics(model, {i: t for t, i in vocab.items()}, n=gen_n, train_keys=train_keys)
        final_m.update(g)
        log(f"[{tag}] generation: {g} | e.g. {examples[:3]}")
    except Exception as e:  # rdkit problems must not kill a trial
        log(f"[{tag}] gen_metrics failed: {e!r}")
    final_m["history"] = history
    if ckpt_path is not None:
        save_ckpt(ckpt_path, model, c, vocab, hp, final_m, history,
                  train_state=dict(step=step, seen=seen, tokens=tokens, train_time=train_time, ri=ri,
                                   minutes=minutes, n_reports=n_reports, finished=True))
        bp = Path(ckpt_path).with_name("best.pt")
        if bp.exists():
            bh = min(history, key=lambda h: h["objective"])
            final_m.update({f"best_{k}": bh[k] for k in ("objective", "val_canon", "val_rand", "np_canon", "train_min")})
            try:
                bmodel, _ = build_model(hp, len(vocab))
                bmodel.load_state_dict(torch.load(bp, map_location="cpu", weights_only=False)["state_dict"])
                bmodel.to(dev)
                g, _ = gen_metrics(bmodel, {i: t for t, i in vocab.items()}, n=gen_n, train_keys=train_keys)
                final_m.update({f"best_{k}": v for k, v in g.items()})
                log(f"[{tag}] best checkpoint ({bh['train_min']:.0f} min, obj {bh['objective']:.4f}) generation: {g}")
                del bmodel
            except Exception as e:
                log(f"[{tag}] best gen_metrics failed: {e!r}")
    return final_m, model, c


def save_ckpt(path, model, c, vocab, hp, metrics, history, train_state=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "format": "smiles_decoder_v3",
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "decoder_config": c.to_dict(),
        "token_to_id": vocab,
        "special_ids": {"pad": PAD, "bos": BOS, "eos": EOS},
        "hparams": hp,
        "metrics": {k: v for k, v in metrics.items() if k != "history"},
        "history": history,
        "train_state": train_state,
        "model_source": open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.py")).read(),
    }, tmp)
    os.replace(tmp, path)


def load_data(data_dir, device="cuda", subsample=1.0, seed=0):
    data_dir = Path(data_dir)
    vocab = json.load(open(data_dir / "vocab.json"))
    t0 = time.time()
    data = GPUData(data_dir / "lm_data.npz", torch.device(device), subsample=subsample, seed=seed)
    log(f"data on GPU in {time.time() - t0:.0f}s | {data.n_mols:,} train molecules | {data.tok.numel():,} tokens | vocab {len(vocab)}")
    return data, vocab


def load_train_keys(data_dir):
    import pandas as pd
    return set(pd.read_parquet(Path(data_dir) / "corpus.parquet", columns=["inchikey14"])["inchikey14"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--gen_n", type=int, default=500)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=(lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v), default=v)
    a = vars(ap.parse_args())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data, vocab = load_data(a["data"], subsample=a["subsample"], seed=a["seed"])
    hp = {k: a[k] for k in DEFAULTS}
    m, _, _ = train(hp, data, vocab, a["minutes"], gen_n=a["gen_n"], train_keys=load_train_keys(a["data"]),
                    ckpt_path=(Path(a["out"]) / "smiles_lm.pt") if a["out"] else None, tag="single")
    print(json.dumps({k: v for k, v in m.items() if k != "history"}, indent=1))
