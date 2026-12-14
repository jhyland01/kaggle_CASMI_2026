#!/bin/zsh
# One-command Colab A100/G4 launcher for `B8-v4-CCBYNC-PAFT` + `B10-v2-CCBYNC-PAFT`.
# Expands neural de novo chemical coverage by +140k+ spotless 0-NIST/0-CASMI CC-BY-NC molecules
# with strict 0-overlap against ALL eval sets (UNSEEN_159, DM-200, valNP150, expA, Fold-0).
#
# Run directly from your local macOS terminal:
#   bash lm/run_b8_v4_ccbync_colab.sh
#
# Safety:
#   - Automatically stops the Colab VM on exit / error / Ctrl+C so zero compute units leak.
#   - Saves all FP16 drop-in checkpoints & eval reports to results/b8_v4_ccbync/.
set -euo pipefail

ROOT="${CASMI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
SCR="${CASMI_SCRATCH:-$ROOT/scratch}"
COLAB="$ROOT/lm/colabx"
SESS="casmi_b8v4"
OUT_LOCAL="$ROOT/results/b8_v4_ccbync"
mkdir -p "$OUT_LOCAL"

cleanup() {
  echo ""
  echo "[cleanup] Stopping Colab session '$SESS' to prevent idle CU burn..."
  "$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
  "$COLAB" usage || true
}
trap cleanup EXIT INT TERM

echo "=== [1/5] Packing code + zero-leakage CC-BY-NC shard ==="
STAGE="$SCR/colab_b8v4_stage"
rm -rf "$STAGE"
mkdir -p "$STAGE/lm" "$STAGE/route2" "$STAGE/training" "$STAGE/b8_v4_data"
cp "$ROOT/lm/"{common.py,model.py,kmd_vernier.py,s2s_prep.py,s2s_train.py,dca_residual.py,backbone8_eval_950.py} "$STAGE/lm/"
cp "$ROOT/route2/"{v93_dark_matter_denovo.py,denovo_disagreement_court_v145.py} "$STAGE/route2/"
touch "$STAGE/lm/__init__.py" "$STAGE/route2/__init__.py"
cp "$ROOT/training/train_b8_v4_ccbync_paft_colab.py" "$STAGE/training/"
cp "$SCR/b8_v4_ccbync_data/"{b8_v4_train_shard.npz,b8_v4_train_smiles.parquet,eval_zero_leak_bundle.pkl.gz,manifest.json} "$STAGE/b8_v4_data/"
tar -czf "$SCR/b8_v4_bundle.tar.gz" -C "$STAGE" lm route2 training b8_v4_data
ls -lh "$SCR/b8_v4_bundle.tar.gz"

echo "=== [2/5] Provisioning fastest available Colab GPU (A100 -> G4 -> H100 -> L4) ==="
"$COLAB" stop -s "$SESS" >/dev/null 2>&1 || true
"$COLAB" new --gpu A100 -s "$SESS" \
  || "$COLAB" new --gpu G4 -s "$SESS" \
  || "$COLAB" new --gpu H100 -s "$SESS" \
  || "$COLAB" new --gpu L4 -s "$SESS"

echo "=== [3/5] Uploading bundle & Kaggle token ==="
"$COLAB" upload -s "$SESS" "$SCR/b8_v4_bundle.tar.gz" /content/b8_v4_bundle.tar.gz
"$COLAB" upload -s "$SESS" "$HOME/.kaggle/access_token" /content/.kaggle_tok

echo "=== [4/5] Bootstrapping & launching B8-v4 + B10-v2 CC-BY-NC PAFT ==="
"$COLAB" exec -s "$SESS" --timeout 300 -f "$SCR/colab_b8_v4_bootstrap.py"

echo "=== Monitoring remote training (live tail every 60s) ==="
POLL_PY="$SCR/_colab_poll_b8v4.py"
cat <<'EOF' > "$POLL_PY"
from pathlib import Path
import os
p = Path("/content/b8_v4_master.log")
lines = p.read_text(errors="replace").replace("\r", "\n").splitlines() if p.exists() else []
print("\n".join(lines[-28:]))
alive = False
pid_f = Path("/content/b8_v4.pid")
if pid_f.exists():
    try:
        os.kill(int(pid_f.read_text().strip()), 0)
        alive = True
    except Exception:
        alive = False
done = Path("/content/results/b8_v4_ccbync/ALL_DONE.flag").exists()
print(f"__STATUS__ alive={alive} done={done}")
EOF

while true; do
  sleep 60
  echo "--- $(date -u '+%H:%M:%S UTC') ---"
  OUT=$("$COLAB" exec -s "$SESS" --timeout 60 -f "$POLL_PY" 2>&1 || true)
  echo "$OUT" | tail -n 30
  if echo "$OUT" | grep -q "__STATUS__ alive=False done=True"; then
    echo "=== B8-v4 + B10-v2 CC-BY-NC training finished cleanly! ==="
    break
  fi
  if echo "$OUT" | grep -q "__STATUS__ alive=False done=False"; then
    echo "=== Remote process stopped without ALL_DONE.flag — downloading master log ==="
    break
  fi
done

echo "=== [5/5] Downloading results & FP16 drop-in checkpoints to $OUT_LOCAL ==="
"$COLAB" download -s "$SESS" /content/b8_v4_master.log "$OUT_LOCAL/b8_v4_master.log" || true
"$COLAB" download -s "$SESS" /content/results/b8_v4_ccbync/all_summaries.json "$OUT_LOCAL/all_summaries.json" || true
"$COLAB" download -s "$SESS" /content/results/b8_v4_ccbync/backbone8_v4_ccbync_paft_summary.json "$OUT_LOCAL/backbone8_v4_ccbync_paft_summary.json" || true
"$COLAB" download -s "$SESS" /content/results/b8_v4_ccbync/backbone8_v4_ccbync_paft_fp16.pt "$OUT_LOCAL/backbone8_v4_ccbync_paft_fp16.pt" || true
"$COLAB" download -s "$SESS" /content/results/b8_v4_ccbync/backbone10_v2_ccbync_paft_summary.json "$OUT_LOCAL/backbone10_v2_ccbync_paft_summary.json" || true
"$COLAB" download -s "$SESS" /content/results/b8_v4_ccbync/backbone10_v2_ccbync_paft_fp16.pt "$OUT_LOCAL/backbone10_v2_ccbync_paft_fp16.pt" || true

ls -lh "$OUT_LOCAL"
echo "=== DONE! (trap will now stop Colab session '$SESS') ==="
