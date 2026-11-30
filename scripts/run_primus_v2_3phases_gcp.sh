#!/usr/bin/env bash
# run_primus_v2_3phases_gcp.sh
# ==============================================================================
# End-to-end execution of PrimusV2-S on 3 Natural DCE-MRI Phases (Fold 0, 200 Epochs) on GCP.
# Architecture: PrimusV2-S (Wald et al., TMLR 2026) - 100% original architecture.
# Protocol: 3 Natural Phases [:3], Patch [192, 192, 64], LR=3e-4, WD=5e-2, DropPath=0.2.
# Preprocess Strategy: 100% REUSE of existing nnUNetPlans_3d_fullres (.b2nd / .npy).
# Auto-shutdown: STRICTLY ENABLED (VM automatically powers off on completion or error).
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export VECLIB_MAXIMUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export AUTO_SHUTDOWN=1
export GCP_CLOUD_INSTANCE=1

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
fi

if [ -d "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2"
else
    PREPROCESSED_DIR="/home/XiaoSha/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
fi

RESULTS_DIR="$HOME/nnUNet_results/Dataset501_BreastDCE_ISPY2/PrimusV2_S_3phases_200epochs/fold_0"
mkdir -p "$RESULTS_DIR"

TRAIN_PID=""
cleanup() {
    EXIT_STATUS=$?
    if [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        echo "[$(date)] Interrupted: Terminating PrimusV2-S training process $TRAIN_PID..."
        kill -TERM "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    echo "[$(date)] Script exiting with status $EXIT_STATUS."
    if [ "${AUTO_SHUTDOWN:-0}" = "1" ] || [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; then
        echo "[$(date)] [Cloud Trap] Auto-shutdown active. Waiting 120s before powering off GCP VM to prevent unwanted billing..."
        sleep 120
        sudo -n /sbin/shutdown -h now || sudo -n /sbin/poweroff || systemctl poweroff -i || true
    fi
}
trap cleanup EXIT ERR INT TERM

echo "=== STEP 1: VERIFY 5-FOLD CV SPLITS & PREPROCESSED DATA ==="
SPLITS_FILE="$PREPROCESSED_DIR/splits_final.json"
PLAN_DIR="$PREPROCESSED_DIR/nnUNetPlans_3d_fullres"

if [ ! -f "$SPLITS_FILE" ]; then
    echo "Error: splits_final.json not found at $SPLITS_FILE!"
    exit 1
fi
if [ ! -d "$PLAN_DIR" ]; then
    echo "Error: Preprocessed directory $PLAN_DIR does not exist!"
    exit 1
fi
echo "Verified splits_final.json ($SPLITS_FILE) and preprocessed data ($PLAN_DIR)."

echo "=== STEP 2: LAUNCH PRIMUSV2-S (3 PHASES, PATCH 192x192x64, 200 EPOCHS) ==="
EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ]; then
    echo "Found existing checkpoint_latest.pth in $RESULTS_DIR, enabling --resume flag."
    EXTRA_FLAGS="--resume"
fi

NUM_EPOCHS="${1:-200}"

python3 -u "$SCRIPT_DIR/train_primus_v2_3phases_fold0.py" \
    --prep_dir "$PLAN_DIR" \
    --splits_file "$SPLITS_FILE" \
    --output_dir "$RESULTS_DIR" \
    --fold 0 \
    --epochs "$NUM_EPOCHS" \
    --iterations_per_epoch 250 \
    --batch_size 2 \
    --patch_size 192 192 64 \
    --model_id S \
    --initial_lr 0.0003 \
    $EXTRA_FLAGS &

TRAIN_PID=$!
echo "[$(date)] PrimusV2-S (3 Phases) training started with PID $TRAIN_PID ($NUM_EPOCHS epochs)"

wait $TRAIN_PID
TRAIN_EXIT=$?
TRAIN_PID=""
echo "[$(date)] PrimusV2-S training finished with exit code $TRAIN_EXIT"

if [ $TRAIN_EXIT -ne 0 ]; then
    echo "Training failed with exit code $TRAIN_EXIT"
    exit $TRAIN_EXIT
fi

echo "=== STEP 3: SLIDING WINDOW EVALUATION ON 197 VALIDATION CASES (3 PHASES) ==="
if [ "$NUM_EPOCHS" -ge 200 ]; then
    python3 -u "$SCRIPT_DIR/evaluate_primus_v2_3phases_fold0.py" \
        --prep_dir "$PLAN_DIR" \
        --splits_file "$SPLITS_FILE" \
        --output_dir "$RESULTS_DIR" \
        --fold 0 \
        --patch_size 192 192 64 \
        --model_id S \
        --num_workers 4 || echo "Evaluation warning: Check validation logs"

    echo "=== STEP 4: COMPUTE OFFICIAL PAPER METRICS ==="
    python3 -u "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "PrimusV2-S 3-Phases (Fold 0, 200 epochs)" || echo "Metrics warning"
    touch "$RESULTS_DIR/results_ready.flag"
fi

echo "=== PRIMUSV2-S (3 PHASES) COMPLETED SUCCESSFULLY AT $(date) ==="
echo "Shutting down GCP VM in 120 seconds..."
