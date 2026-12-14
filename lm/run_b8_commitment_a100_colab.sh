#!/bin/zsh
# Bulletproof one-command Colab A100/H100/G4/L4 runner for the 4-Arm Commitment Tuning (J_q / GARL)
# & Latent-Space Reasoning Research Suite for Backbone-8.
#
# Run from your macOS terminal (outside sandbox WebSocket proxy):
#   bash lm/run_b8_commitment_a100_colab.sh run
#
# Optional GPU preference (default: A100 -> H100 -> G4 -> L4; pass GPU=A100_ONLY to keep retrying A100):
#   GPU=A100_ONLY bash lm/run_b8_commitment_a100_colab.sh run
#
# Other modes:
#   bash lm/run_b8_commitment_a100_colab.sh status   # inspect GPU + live log tail
#   bash lm/run_b8_commitment_a100_colab.sh fetch    # chunked 12 MB download of logs + JSON + all 4 checkpoints
#   bash lm/run_b8_commitment_a100_colab.sh stop     # stop VM cleanly
set -euo pipefail

ROOT="${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SCR="${CASMI_SCRATCH:-$ROOT/scratch}"
COLAB="$ROOT/lm/colabx"
SESS="casmi_b8commit"
OUT_LOCAL="$ROOT/results/b8_commitment_suite"
mkdir -p "$OUT_LOCAL"

CMD="${1:-run}"
GPU_PREF="${GPU:-AUTO}"

provision_gpu() {
  "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  if [ "$GPU_PREF" = "A100_ONLY" ]; then
    for attempt in 1 2 3 4 5; do
      echo "=== Provisioning Colab A100 (attempt $attempt/5) ==="
      if "$COLAB" new --gpu A100 --high-mem -s "$SESS" || "$COLAB" new --gpu A100 -s "$SESS"; then
        return 0
      fi
      echo "A100 temporarily busy; sleeping 60s before retry..."
      sleep 60
    done
    return 1
  elif [ "$GPU_PREF" = "L4" ]; then
    echo "=== Provisioning Colab L4 (24 GB Ada BF16) ==="
    "$COLAB" new --gpu L4 -s "$SESS"
  else
    echo "=== Provisioning fastest available Colab GPU (A100 -> H100 -> G4 -> L4) ==="
    "$COLAB" new --gpu A100 --high-mem -s "$SESS" \
      || "$COLAB" new --gpu A100 -s "$SESS" \
      || "$COLAB" new --gpu H100 -s "$SESS" \
      || "$COLAB" new --gpu G4 -s "$SESS" \
      || "$COLAB" new --gpu L4 -s "$SESS"
  fi
}

pack_and_upload_and_boot() {
  echo "=== [1/4] Packing code + zero-leakage CC-BY-NC shard ==="
  STAGE="$SCR/colab_b8commit_stage"
  CHUNKS="$SCR/colab_b8commit_chunks"
  rm -rf "$STAGE" "$CHUNKS"
  mkdir -p "$STAGE/lm" "$STAGE/route2" "$STAGE/training" "$STAGE/b8_v4_data" "$CHUNKS"
  cp "$ROOT/lm/"{common.py,model.py,kmd_vernier.py,s2s_prep.py,s2s_train.py,dca_residual.py,backbone8_eval_950.py,b8_latent_commitment.py} "$STAGE/lm/"
  cp "$ROOT/route2/"{v93_dark_matter_denovo.py,denovo_disagreement_court_v145.py} "$STAGE/route2/"
  touch "$STAGE/lm/__init__.py" "$STAGE/route2/__init__.py"
  cp "$ROOT/training/train_b8_commitment_latent_a100.py" "$STAGE/training/"
  cp "$SCR/b8_v4_ccbync_data/"{b8_v4_train_shard.npz,b8_v4_train_smiles.parquet,eval_zero_leak_bundle.pkl.gz,manifest.json} "$STAGE/b8_v4_data/"
  tar -czf "$SCR/b8_commit_bundle.tar.gz" -C "$STAGE" lm route2 training b8_v4_data
  split -b 12m "$SCR/b8_commit_bundle.tar.gz" "$CHUNKS/b8_chunk_"
  ls -lh "$CHUNKS"

  echo "=== [2/4] Chunked upload (12 MB parts) & Kaggle token ==="
  for cf in "$CHUNKS"/b8_chunk_*; do
    bn="$(basename "$cf")"
    echo "  uploading $bn..."
    "$COLAB" upload -s "$SESS" "$cf" "/content/$bn"
  done
  "$COLAB" upload -s "$SESS" "$HOME/.kaggle/access_token" /content/.kaggle_tok

  echo "=== [3/4] Bootstrapping & launching detached 4-Arm suite ==="
  "$COLAB" exec -s "$SESS" --timeout 300 -f "$SCR/colab_b8_commit_bootstrap.py"
}

fetch_all_chunked() {
  echo "=== [4/4] Fetching logs, JSON summary, and checkpoints (12 MB chunked download!) to $OUT_LOCAL ==="
  "$COLAB" download -s "$SESS" /content/b8_commit_master.log "$OUT_LOCAL/b8_commit_master.log" || true
  "$COLAB" download -s "$SESS" /content/results/b8_commitment_suite/commitment_suite_summary.json "$OUT_LOCAL/commitment_suite_summary.json" || true

  SPLIT_PY="$SCR/_colab_split_dl.py"
  cat <<'EOF' > "$SPLIT_PY"
import hashlib, json, subprocess
from pathlib import Path
src_dir = Path("/content/results/b8_commitment_suite")
dl_dir = Path("/content/dl_chunks")
if dl_dir.exists():
    for p in dl_dir.glob("*"):
        p.unlink()
dl_dir.mkdir(parents=True, exist_ok=True)
manifest = {}
for ck in sorted(src_dir.glob("*.pt")):
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    pref = str(dl_dir / f"{ck.name}.part_")
    subprocess.run(["split", "-b", "12m", str(ck), pref], check=True)
    parts = sorted(p.name for p in dl_dir.glob(f"{ck.name}.part_*"))
    manifest[ck.name] = {"size": ck.stat().st_size, "sha256": sha, "parts": parts}
(dl_dir / "dl_manifest.json").write_text(json.dumps(manifest, indent=2))
print("SPLIT_READY:", list(manifest.keys()), "total_parts=", sum(len(v["parts"]) for v in manifest.values()))
EOF
  "$COLAB" exec -s "$SESS" --timeout 180 -f "$SPLIT_PY" || true
  "$COLAB" download -s "$SESS" /content/dl_chunks/dl_manifest.json "$OUT_LOCAL/dl_manifest.json" || true

  if [ -f "$OUT_LOCAL/dl_manifest.json" ]; then
    TMP_DL="$OUT_LOCAL/_parts"
    rm -rf "$TMP_DL"
    mkdir -p "$TMP_DL"
    python3 - "$OUT_LOCAL/dl_manifest.json" <<'PY' | while read -r ck part; do
import json, sys
m = json.load(open(sys.argv[1]))
for ck, info in m.items():
    for p in info["parts"]:
        print(ck, p)
PY
      echo "  downloading $part..."
      "$COLAB" download -s "$SESS" "/content/dl_chunks/$part" "$TMP_DL/$part"
    done

    python3 - "$OUT_LOCAL/dl_manifest.json" "$TMP_DL" "$OUT_LOCAL" <<'PY'
import hashlib, json, sys
from pathlib import Path
m = json.load(open(sys.argv[1]))
tmp, out = Path(sys.argv[2]), Path(sys.argv[3])
for ck, info in m.items():
    dst = out / ck
    h = hashlib.sha256()
    with open(dst, "wb") as f:
        for p in info["parts"]:
            b = (tmp / p).read_bytes()
            h.update(b)
            f.write(b)
    ok = (h.hexdigest() == info["sha256"] and dst.stat().st_size == info["size"])
    print(f"  assembled {ck}: {dst.stat().st_size/1e6:.1f} MB | sha256_ok={ok}")
    assert ok, f"SHA-256 mismatch on {ck}!"
PY
    rm -rf "$TMP_DL"
  fi
  ls -lh "$OUT_LOCAL"
}

if [ "$CMD" = "run" ]; then
  cleanup() {
    echo ""
    echo "[cleanup] Stopping Colab session '$SESS' to guarantee zero idle CU burn..."
    "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
    "$COLAB" usage || true
  }
  trap cleanup EXIT INT TERM

  provision_gpu
  pack_and_upload_and_boot

  POLL_PY="$SCR/_colab_poll_b8commit.py"
  cat <<'EOF' > "$POLL_PY"
from pathlib import Path
import os, subprocess
subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"], check=False)
p = Path("/content/b8_commit_master.log")
lines = p.read_text(errors="replace").replace("\r", "\n").splitlines() if p.exists() else []
print("\n".join(lines[-30:]))
alive = False
pid_f = Path("/content/b8_commit.pid")
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
done = Path("/content/results/b8_commitment_suite/ALL_DONE.flag").exists()
print(f"__STATUS__ alive={alive} done={done}")
EOF

  echo "=== Monitoring remote training (syncing live_status.log + per-arm JSON every 60s) ==="
  while true; do
    sleep 60
    STAMP="--- $(date -u '+%H:%M:%S UTC') ---"
    echo "$STAMP"
    OUT=$("$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY" 2>&1 || true)
    echo "$OUT" | tail -n 32
    { echo "$STAMP"; echo "$OUT"; } > "$OUT_LOCAL/live_status.log"
    "$COLAB" download -s "$SESS" /content/results/b8_commitment_suite/commitment_suite_summary.json "$OUT_LOCAL/commitment_suite_summary.json" >/dev/null 2>&1 || true
    if echo "$OUT" | grep -q "__STATUS__ alive=False done=True"; then
      echo "=== All 4 arms finished cleanly! ==="
      break
    fi
    if echo "$OUT" | grep -q "__STATUS__ alive=False done=False"; then
      echo "=== Remote process stopped before ALL_DONE.flag — fetching master log ==="
      break
    fi
  done
  fetch_all_chunked
  echo "=== COMPLETE! (trap will now stop Colab session '$SESS') ==="

elif [ "$CMD" = "status" ]; then
  POLL_PY="$SCR/_colab_poll_b8commit.py"
  "$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY"

elif [ "$CMD" = "fetch" ]; then
  fetch_all_chunked

elif [ "$CMD" = "stop" ]; then
  "$COLAB" stop -s "$SESS" || true
  "$COLAB" usage || true

else
  echo "Unknown command: $CMD (expected run|status|fetch|stop)"
  exit 1
fi
