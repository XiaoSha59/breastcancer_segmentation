#!/usr/bin/env bash
# run_primus_v2_1000ep_gcp.sh
# ==============================================================================
# Official DKFZ PrimusV2-S (5 DCE-MRI Phases, 1000 Epochs, [192,192,64], bs=2)
# on I-SPY2 Fold 0 (GCP VM2 NVIDIA L4 24GB).
# - Architecture: 100% official nnUNet_PrimusV2S_Trainer (MIC-DKFZ/nnUNet)
# - Schedule: 1000 epochs (50-epoch linear warmup + PolyLRScheduler_offset), Full 8 DA
# - Plans: nnUNetPlans ([192, 192, 64], batch_size=2), reuses 64GB .b2nd + splits_final.json
# - GCP L4 Mode: GCP_CLOUD_INSTANCE=1 enables cuDNN + 2-layer auto-shutdown protection.
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$HOME/breast_env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$HOME/breast_env/bin/activate"
    echo "Activated Python venv: $HOME/breast_env"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
export nnUNet_n_proc_DA="${nnUNet_n_proc_DA:-4}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export nnUNet_compile=False
export BLOSC_PREFETCH=0
export GCP_CLOUD_INSTANCE="${GCP_CLOUD_INSTANCE:-1}"
export AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet_results}"

echo "=============================================================================="
echo "  PRIMUSV2-S (5 PHASES, 1000 EPOCHS, NNUNETV2 FULL DA) - GCP VM2 (L4)       "
echo "=============================================================================="

if command -v nvidia-smi &> /dev/null; then
    nvidia-smi
fi

TRAIN_PID=""
GUARD_PID=""
CLEANUP_DONE=0
cleanup() {
    EXIT_STATUS=$?
    if [ "$CLEANUP_DONE" = "1" ]; then
        return
    fi
    CLEANUP_DONE=1
    if [ -n "$GUARD_PID" ] && kill -0 "$GUARD_PID" 2>/dev/null; then
        kill "$GUARD_PID" 2>/dev/null || true
    fi
    if [ -n "$TRAIN_PID" ] && kill -0 "$TRAIN_PID" 2>/dev/null; then
        echo "[$(date)] Terminating active training PID $TRAIN_PID..."
        kill -TERM "$TRAIN_PID" 2>/dev/null || true
        wait "$TRAIN_PID" 2>/dev/null || true
    fi
    echo "[$(date)] Script exiting with status $EXIT_STATUS."
    if [ "${AUTO_SHUTDOWN:-0}" = "1" ] || [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; then
        echo "[$(date)] [Cloud Trap] Auto-shutdown active. Waiting 120s before powering off GCP VM..."
        sleep 120
        sudo -n /sbin/shutdown -h now || sudo -n /sbin/poweroff || sudo -n systemctl poweroff -i || true
    else
        echo "[$(date)] [Server Mode] System remains running (zero auto-shutdown)."
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

if [ -d "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "/home/XiaoSha/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="/home/XiaoSha/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
else
    echo "Error: Could not find Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres!"
    exit 1
fi

export nnUNet_preprocessed="$(dirname "$PREPROCESSED_DIR")"
echo "Exported nnUNet_preprocessed=$nnUNet_preprocessed"

echo "=== STEP 1: PRESERVE & VERIFY 5-FOLD CV SPLITS ==="
SPLITS_FILE="$PREPROCESSED_DIR/splits_final.json"
if [ -f "$SPLITS_FILE" ]; then
    cp "$SPLITS_FILE" "$SPLITS_FILE.bak"
elif [ -f "$PROJECT_DIR/splits_final.json" ]; then
    cp "$PROJECT_DIR/splits_final.json" "$SPLITS_FILE"
    cp "$SPLITS_FILE" "$SPLITS_FILE.bak"
else
    echo "Error: splits_final.json not found!"
    exit 1
fi

if [ ! -f "$PREPROCESSED_DIR/nnUNetPlans.json" ]; then
    echo "nnUNetPlans.json not found. Running nnUNetv2_plan_experiment (planning only, NO re-preprocess)..."
    nnUNetv2_plan_experiment -d 501 -c 3d_fullres
fi
if [ -f "$SPLITS_FILE.bak" ]; then
    cp "$SPLITS_FILE.bak" "$SPLITS_FILE"
fi

python3 -c "
import json
p = json.load(open('$PREPROCESSED_DIR/nnUNetPlans.json'))['configurations']['3d_fullres']
s = json.load(open('$SPLITS_FILE'))[0]
assert len(s['train']) == 785 and len(s['val']) == 197, (len(s['train']), len(s['val']))
print('Verified nnUNetPlans -> data_identifier:', p['data_identifier'], '| batch_size:', p['batch_size'], '| patch_size:', p['patch_size'], '| Fold 0:', len(s['train']), '/', len(s['val']))
"

RESULTS_DIR="$nnUNet_results/Dataset501_BreastDCE_ISPY2/nnUNet_PrimusV2S_Trainer_1000epochs__nnUNetPlans__3d_fullres/fold_0"
mkdir -p "$RESULTS_DIR"

echo "=== STEP 2: INSTALL SAFEGUARDS & REGISTER 1000-EPOCH PRIMUSV2-S TRAINER ==="
python3 "$SCRIPT_DIR/add_trainer_primus_1000epochs.py"

EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]; then
    echo "Found existing checkpoint in $RESULTS_DIR. Resuming with --c..."
    EXTRA_FLAGS="--c"
fi

echo "=== STEP 3: LAUNCH nnUNetv2_train (PRIMUSV2-S, 5 PHASES, 1000 EPOCHS, FULL DA) ==="
nnUNetv2_train 501 3d_fullres 0 -tr nnUNet_PrimusV2S_Trainer_1000epochs -p nnUNetPlans $EXTRA_FLAGS &
TRAIN_PID=$!
echo "[$(date)] nnUNetv2_train started with PID $TRAIN_PID"

if [ -f "$SCRIPT_DIR/safety_guard.py" ] && { [ "${AUTO_SHUTDOWN:-0}" = "1" ] || [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; }; then
    python3 -u "$SCRIPT_DIR/safety_guard.py" $TRAIN_PID > "$HOME/safety_guard_primus_1000ep.log" 2>&1 &
    GUARD_PID=$!
    echo "[$(date)] [Layer 2 Guard] Watchdog started with PID $GUARD_PID monitoring PID $TRAIN_PID"
fi

set +e
wait $TRAIN_PID
TRAIN_EXIT=$?
set -e
TRAIN_PID=""
if [ -n "$GUARD_PID" ] && kill -0 "$GUARD_PID" 2>/dev/null; then
    kill "$GUARD_PID" 2>/dev/null || true
    GUARD_PID=""
fi
echo "[$(date)] nnUNetv2_train finished with exit code $TRAIN_EXIT"
if [ $TRAIN_EXIT -ne 0 ]; then
    exit $TRAIN_EXIT
fi

if [ ! -f "$RESULTS_DIR/validation/summary.json" ] && [ -f "$RESULTS_DIR/checkpoint_final.pth" ]; then
    echo "Notice: Running validation pass on checkpoint_final.pth..."
    nnUNetv2_train 501 3d_fullres 0 -tr nnUNet_PrimusV2S_Trainer_1000epochs -p nnUNetPlans --val
fi

echo "=== STEP 4: EXTRACT OFFICIAL PAPER METRICS ==="
python3 -u "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "PrimusV2-S (Official 25.79M, 5 Phases, nnUNetv2 Full DA, 1000 epochs)" || echo "Warning: Paper metrics extraction completed with notices"

echo "=== PRIMUSV2-S (1000 EPOCHS) COMPLETED SUCCESSFULLY AT $(date) ==="
