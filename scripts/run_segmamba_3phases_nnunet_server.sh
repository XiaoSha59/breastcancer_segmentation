#!/usr/bin/env bash
# run_segmamba_3phases_nnunet_server.sh
# ==============================================================================
# Official ge-xing/SegMamba (3 Natural Phases [:3], ToM bimamba_type="v3" + nnUNetv2 Full DA) on I-SPY2 Fold 0.
# - Architecture: 100% verbatim ge-xing/SegMamba (GSC + TriOrientatedMamba v3 + UnetrUpBlock, in_chans=3)
# - Training: nnUNetv2 Full 8 online DA, SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5) + PolyLR, 200 epochs
# - Plans: nnUNetPlans ([192, 192, 64], batch_size=2; divisible by nslices=[64,32,16,8])
# - VRAM / Speed Toggle: SEGMAMBA_USE_CHECKPOINT=0 (default: max speed / no grad checkpoint) or 1 (save VRAM)
# - Server Mode (node1): zero auto-shutdown, cuDNN off by default; supports GCP L4 via GCP_CLOUD_INSTANCE=1 AUTO_SHUTDOWN=1
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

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
export SEGMAMBA_USE_CHECKPOINT="${SEGMAMBA_USE_CHECKPOINT:-0}"
export GCP_CLOUD_INSTANCE="${GCP_CLOUD_INSTANCE:-0}"
export AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet_results}"

echo "=============================================================================="
echo "  SEGMAMBA (3 PHASES - OFFICIAL ToM v3 + NNUNETV2 FULL DA, 192x192x64)        "
echo "  SEGMAMBA_USE_CHECKPOINT=$SEGMAMBA_USE_CHECKPOINT (0=no checkpoint/fast, 1=save VRAM)"
echo "=============================================================================="

if command -v nvidia-smi &> /dev/null; then
    TARGET_GPU="${CUDA_VISIBLE_DEVICES:-0}"
    MEM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TARGET_GPU" 2>/dev/null || echo "0")
    if [ "${GCP_CLOUD_INSTANCE:-0}" != "1" ] && [ "$MEM_USED" -gt 2500 ]; then
        echo "[CRITICAL SAFETY WARNING] GPU $TARGET_GPU is BUSY (${MEM_USED} MiB VRAM used)!"
        exit 1
    fi
    nvidia-smi
fi

TRAIN_PID=""
cleanup() {
    EXIT_STATUS=$?
    echo "[$(date)] Script exiting with status $EXIT_STATUS."
    if [ "${AUTO_SHUTDOWN:-0}" = "1" ] && [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; then
        echo "[$(date)] [Cloud Trap] Auto-shutdown active. Waiting 120s before powering off GCP VM..."
        sleep 120
        sudo -n /sbin/shutdown -h now || sudo -n /sbin/poweroff || systemctl poweroff -i || true
    else
        echo "[$(date)] [Server Mode] System remains running (zero auto-shutdown)."
    fi
}
trap cleanup EXIT ERR INT TERM

if [ -d "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2"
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

python3 -c "import json; p=json.load(open('$PREPROCESSED_DIR/nnUNetPlans.json'))['configurations']['3d_fullres']; s=json.load(open('$SPLITS_FILE'))[0]; print('Verified nnUNetPlans -> data_identifier:', p['data_identifier'], '| Fold 0:', len(s['train']), 'train /', len(s['val']), 'val')"

RESULTS_DIR="$nnUNet_results/Dataset501_BreastDCE_ISPY2/nnUNetTrainer_SegMamba_3phases_200epochs__nnUNetPlans__3d_fullres/fold_0"
mkdir -p "$RESULTS_DIR"

echo "=== STEP 2: INSTALL OFFICIAL SEGMAMBA + SAFEGUARDS & REGISTER 3-PHASE TRAINER ==="
python3 "$SCRIPT_DIR/add_trainer_segmamba_3phases_200epochs.py"

EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]; then
    echo "Found existing checkpoint in $RESULTS_DIR. Resuming with --c..."
    EXTRA_FLAGS="--c"
fi

echo "=== STEP 3: LAUNCH nnUNetv2_train (SEGMAMBA 3 PHASES, 200 EPOCHS, FULL DA) ==="
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_SegMamba_3phases_200epochs -p nnUNetPlans $EXTRA_FLAGS &
TRAIN_PID=$!
echo "[$(date)] nnUNetv2_train started with PID $TRAIN_PID"

if [ -f "$SCRIPT_DIR/safety_guard.py" ] && [ "${AUTO_SHUTDOWN:-0}" = "1" ] && [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; then
    python3 -u "$SCRIPT_DIR/safety_guard.py" $TRAIN_PID > "$HOME/safety_guard_segmamba_3p_nnunet.log" 2>&1 &
    GUARD_PID=$!
    echo "[$(date)] [Layer 2 Guard] Watchdog started with PID $GUARD_PID monitoring PID $TRAIN_PID"
fi

wait $TRAIN_PID
TRAIN_EXIT=$?
echo "[$(date)] nnUNetv2_train finished with exit code $TRAIN_EXIT"
if [ $TRAIN_EXIT -ne 0 ]; then
    exit $TRAIN_EXIT
fi

echo "=== STEP 4: EXTRACT OFFICIAL PAPER METRICS ==="
python3 -u "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "SegMamba (3 Natural Phases, Official ToM v3, nnUNetv2 Full DA, 200 epochs)" || echo "Warning: Paper metrics extraction completed with notices"

echo "=== SEGMAMBA (3 PHASES, OFFICIAL NNUNETV2) COMPLETED SUCCESSFULLY AT $(date) ==="
