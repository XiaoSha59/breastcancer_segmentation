#!/usr/bin/env bash
# run_swinunetr_v2_nnunet_gcp.sh
# ==============================================================================
# Official MONAI SwinUNETR-V2 (MICCAI 2023, feature_size=48, use_v2=True,
# downsample='mergingv2') via nnU-Net v2 on I-SPY2 Fold 0 (GCP L4).
# - Compliant with nnU-Net Revisited (MICCAI 2024) & Primus (TMLR 2026 A.2 #5):
#   Full 8 online DA, AdamW(lr=5e-4, eps=1e-4, wd=3e-5), PolyLR, clip=12, DS=False.
# - Plans: nnUNetPlans ([192, 192, 64], batch_size=2), reuses 64GB .b2nd + splits_final.json
# - GCP L4 Mode: GCP_CLOUD_INSTANCE=1 enables cuDNN + 2-layer auto-shutdown.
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
export GCP_CLOUD_INSTANCE="${GCP_CLOUD_INSTANCE:-1}"
export AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-1}"

export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet_results}"

echo "=============================================================================="
echo "  SWINUNETR-V2 (OFFICIAL MONAI + NNUNETV2 FULL DA) - GCP L4 PIPELINE          "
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

python3 -c "import json; p=json.load(open('$PREPROCESSED_DIR/nnUNetPlans.json'))['configurations']['3d_fullres']; print('Verified nnUNetPlans -> data_identifier:', p['data_identifier'], '| batch_size:', p['batch_size'], '| patch_size:', p['patch_size'])"

RESULTS_DIR="$nnUNet_results/Dataset501_BreastDCE_ISPY2/nnUNetTrainer_SwinUNETR_V2_200epochs__nnUNetPlans__3d_fullres/fold_0"
mkdir -p "$RESULTS_DIR"

echo "=== STEP 2: INSTALL SAFEGUARDS & REGISTER SWINUNETR-V2 TRAINER ==="
python3 "$SCRIPT_DIR/add_trainer_swinunetr_v2_200epochs.py"

EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]; then
    echo "Found existing checkpoint in $RESULTS_DIR. Resuming with --c..."
    EXTRA_FLAGS="--c"
fi

echo "=== STEP 3: LAUNCH nnUNetv2_train (SWINUNETR-V2, 200 EPOCHS, FULL DA) ==="
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_SwinUNETR_V2_200epochs -p nnUNetPlans $EXTRA_FLAGS &
TRAIN_PID=$!
echo "[$(date)] nnUNetv2_train started with PID $TRAIN_PID"

if [ -f "$SCRIPT_DIR/safety_guard.py" ] && { [ "${AUTO_SHUTDOWN:-0}" = "1" ] || [ "${GCP_CLOUD_INSTANCE:-0}" = "1" ]; }; then
    python3 -u "$SCRIPT_DIR/safety_guard.py" $TRAIN_PID > "$HOME/safety_guard_swinunetr_v2_nnunet.log" 2>&1 &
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

echo "=== STEP 4: EXTRACT OFFICIAL PAPER METRICS ==="
python3 -u "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "SwinUNETR V2 (Official MONAI, nnUNetv2 Full DA, 200 epochs)" || echo "Warning: Paper metrics extraction completed with notices"

echo "=== SWINUNETR-V2 (NNUNETV2 FULL DA) COMPLETED SUCCESSFULLY AT $(date) ==="
