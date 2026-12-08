#!/usr/bin/env bash
# Fast RunPod bootstrap: stream train.parquet directly via Kaggle API, prepare with relaxed
# biological spectrum cap (6 tims + 24 other), and run 2-stage HybridGraphSpecMol training.
set -euo pipefail

WORK_DIR="${WORK_DIR:-/workspace/casmi26_hybrid}"
SRC_DIR="${SRC_DIR:-$(cd "$(dirname "$0")/src" && pwd)}"
DATA_DIR="${WORK_DIR}/data"
CACHE_DIR="${CACHE_DIR:-${WORK_DIR}/prepared_cache}"
mkdir -p "${WORK_DIR}"
RUN_DIR="$(mktemp -d "${WORK_DIR}/run_hybrid.XXXXXXXX")"
MAX_TIMS="${MAX_TIMS:-6}"
MAX_OTHER="${MAX_OTHER:-24}"
FIT1_SEC="${FIT1_SEC:-840}"   # ~14 min Stage 1 (hybrid_base.pt)
FIT2_SEC="${FIT2_SEC:-540}"   # ~9 min Stage 2 (4x biological oversample -> hybrid_np.pt)

mkdir -p "${DATA_DIR}" "${CACHE_DIR}"
echo "Run directory: ${RUN_DIR}"

python3 -m pip install -q --upgrade pip
python3 -m pip install -q "kaggle>=2.0.0" "rdkit==2026.3.3" pyarrow pandas numpy

# 1. Stream train.parquet directly from Kaggle CDN
if [ ! -f "${DATA_DIR}/train.parquet" ]; then
  if [ ! -f "${HOME}/.kaggle/kaggle.json" ] && [ ! -f "${HOME}/.kaggle/credentials.json" ] && [ -z "${KAGGLE_API_TOKEN:-}" ] && [ -z "${KAGGLE_KEY:-}" ]; then
    echo "ERROR: Set KAGGLE_API_TOKEN or place ~/.kaggle/kaggle.json (or credentials.json) before running." >&2
    exit 1
  fi
  chmod 700 "${HOME}/.kaggle" 2>/dev/null || true
  chmod 600 "${HOME}/.kaggle/"*.json 2>/dev/null || true
  (
    download_dir="$(mktemp -d "${DATA_DIR}/.download.XXXXXXXX")"
    trap 'rm -f "${download_dir}/train.parquet" "${download_dir}/train.parquet.zip"; rmdir "${download_dir}"' EXIT
    echo "[1/4] Downloading train.parquet via Kaggle CLI..."
    kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -f train.parquet -p "${download_dir}"
    if [ -f "${download_dir}/train.parquet.zip" ]; then
      unzip -o -q "${download_dir}/train.parquet.zip" -d "${download_dir}"
    fi
    mv "${download_dir}/train.parquet" "${DATA_DIR}/train.parquet"
  )
fi

export PYTHONPATH="${SRC_DIR}:${PYTHONPATH:-}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

# 2. Verify graph + hybrid unit contracts
echo "[2/4] Running contract tests..."
python3 -m unittest -v "${SRC_DIR}/test_graph_contract.py"

# 3. Serialize preparation and cache validation across invocations.
if ! mkdir "${CACHE_DIR}/.prepare-lock" 2>/dev/null; then
  echo "Preparation cache is in use; retry after the other invocation completes." >&2
  exit 1
fi
trap 'rmdir "${CACHE_DIR}/.prepare-lock"' EXIT
if [ -f "${CACHE_DIR}/prepared.pt" ]; then
  python3 -c "import sys, torch; from pathlib import Path; from train_graph_sweep import validate_cache; validate_cache(torch.load(Path(sys.argv[1]), weights_only=False), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[1]).parent)" "${CACHE_DIR}/prepared.pt" "${DATA_DIR}/train.parquet" "${MAX_TIMS}" "${MAX_OTHER}"
else
  echo "[3/4] Preparing prepared.pt (max_tims=${MAX_TIMS}, max_other=${MAX_OTHER})..."
  python3 -u "${SRC_DIR}/train_graph_sweep.py" prepare \
    --train "${DATA_DIR}/train.parquet" \
    --root "${CACHE_DIR}" \
    --max-tims-spectra "${MAX_TIMS}" \
    --max-other-spectra "${MAX_OTHER}"
fi

ln -s "$(cd "${CACHE_DIR}" && pwd)/prepared.pt" "${RUN_DIR}/prepared.pt"
cp "${CACHE_DIR}/split.json" "${CACHE_DIR}/retrieval_catalogue.npz" "${RUN_DIR}/"

python3 - "${SRC_DIR}" "${RUN_DIR}/source_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

sources = Path(sys.argv[1])
manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(sources.glob('*.py'))}
Path(sys.argv[2]).write_text(json.dumps({'files': manifest}, indent=2) + '\n')
PY

rmdir "${CACHE_DIR}/.prepare-lock"
trap - EXIT

# Shared shape/precision knobs (defaults = the original recipe). MAX_ATOMS scales with the batch.
BATCH="${BATCH:-128}"; NEGS="${NEGS:-24}"; AMP="${AMP:-fp16}"
MAX_ATOMS="${MAX_ATOMS:-$(( BATCH * (NEGS + 1) * 98304 / (128 * 25) ))}"
LR1="${LR1:-3e-4}"; LR2="${LR2:-1e-4}"; LR3="${LR3:-1e-4}"
EXTRA_FIT_ARGS="${EXTRA_FIT_ARGS:-}"
SHAPE_ARGS="--arch hybrid --batch ${BATCH} --negs ${NEGS} --max-atoms ${MAX_ATOMS} --amp ${AMP} ${EXTRA_FIT_ARGS}"
echo "fit shape: ${SHAPE_ARGS} | lr ${LR1}/${LR2}/${LR3}"

# 4. Stage 1: Hybrid Base (40% FP bit-drop / 20% full-FP zero, GPU spectrum jitter)
echo "[4/4] Stage 1 fit -> hybrid_base.pt (${FIT1_SEC}s)..."
python3 -u "${SRC_DIR}/train_graph_sweep.py" fit \
  --root "${RUN_DIR}" --train "${DATA_DIR}/train.parquet" \
  --max-tims-spectra "${MAX_TIMS}" --max-other-spectra "${MAX_OTHER}" \
  ${SHAPE_ARGS} \
  --lr ${LR1} --fit-seconds "${FIT1_SEC}" --out-name hybrid_base.pt

# Stage 2: 4x biological/NP oversampled cooldown
echo "[4/4] Stage 2 bio-oversampled cooldown -> hybrid_np.pt (${FIT2_SEC}s)..."
python3 -u "${SRC_DIR}/train_graph_sweep.py" fit \
  --root "${RUN_DIR}" --train "${DATA_DIR}/train.parquet" \
  --max-tims-spectra "${MAX_TIMS}" --max-other-spectra "${MAX_OTHER}" \
  ${SHAPE_ARGS} \
  --lr ${LR2} --bio-oversample 4.0 --init-ckpt "${RUN_DIR}/hybrid_base.pt" \
  --fit-seconds "${FIT2_SEC}" --no-benchmark --out-name hybrid_np.pt

echo "DONE. Checkpoints saved under ${RUN_DIR}/hybrid_base.pt and ${RUN_DIR}/hybrid_np.pt"

# Stage 3 (optional): 1-edit analog hard negatives (analysis/build_analog_pools.py output).
# Set ANALOG_POOLS=/path/analog_pools.pt; ANALOG_MAX_NEGS 32 ~ 5.7 GB extra VRAM (use 16 on a 16 GB GPU).
if [ -n "${ANALOG_POOLS:-}" ]; then
  FIT3_SEC="${FIT3_SEC:-900}"
  echo "[5/5] Featurising analog pools ${ANALOG_POOLS}..."
  python3 -u "${SRC_DIR}/train_graph_sweep.py" prepare-analogs \
    --root "${RUN_DIR}" --analog-pools "${ANALOG_POOLS}" --analog-max-negs "${ANALOG_MAX_NEGS:-32}"
  echo "[5/5] Stage 3 analog hard-negative fine-tune -> hybrid_analog.pt (${FIT3_SEC}s)..."
  python3 -u "${SRC_DIR}/train_graph_sweep.py" fit \
    --root "${RUN_DIR}" --train "${DATA_DIR}/train.parquet" \
    --max-tims-spectra "${MAX_TIMS}" --max-other-spectra "${MAX_OTHER}" \
    ${SHAPE_ARGS} \
    --lr ${LR3} --bio-oversample 4.0 --init-ckpt "${RUN_DIR}/hybrid_np.pt" \
    --analog-frac "${ANALOG_FRAC:-0.5}" --analog-pos-boost "${ANALOG_POS_BOOST:-3.0}" \
    --fit-seconds "${FIT3_SEC}" --no-benchmark --out-name hybrid_analog.pt
  echo "DONE. Analog checkpoint: ${RUN_DIR}/hybrid_analog.pt"
fi
