#!/usr/bin/env bash
# run_resenc_5phases_192_server.sh
# ==============================================================================
# Official ResEnc-UNet L (5 DCE-MRI Phases, patch_size=[192,192,64], batch_size=2)
# on I-SPY2 Fold 0 (200 Epochs, University Server node1 RTX 4090 24GB).
# - Architecture: 100% official ResidualEncoderUNet (MIC-DKFZ/nnUNet, in_channels=5)
# - Training: nnUNetv2 Full 8 DA, SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5) + PolyLR
# - Plans: nnUNetResEncUNetLPlans locked to [192, 192, 64], batch_size=2 (matches 3-phase run)
# - Data: 100% REUSE of existing 64GB Dataset501_BreastDCE_ISPY2 .b2nd + splits_final.json
# - Server Safety: zero auto-shutdown, breast_env venv, nnUNet_compile=False, cuDNN off
# - Validation: 197-case perform_actual_validation() on checkpoint_final.pth + HD95/ASSD
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$HOME/breast_env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$HOME/breast_env/bin/activate"
    echo "Activated Python venv: $HOME/breast_env"
fi

# Resource Allocation & node1 PyTorch 2.6 safety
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
export TORCH_CUDNN_V8_API_ENABLED=0
export BLOSC_PREFETCH=0
export GCP_CLOUD_INSTANCE="${GCP_CLOUD_INSTANCE:-0}"

# nnU-Net environment paths
export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet_results}"

echo "=============================================================================="
echo "  RESENC-UNET L (5 PHASES, 192x192x64, BS=2) - UNIVERSITY SERVER (NODE1)      "
echo "=============================================================================="

if command -v nvidia-smi &> /dev/null; then
    TARGET_GPU="${CUDA_VISIBLE_DEVICES:-0}"
    MEM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TARGET_GPU" 2>/dev/null || echo "0")
    if [ "${GCP_CLOUD_INSTANCE:-0}" != "1" ] && [ "$MEM_USED" -gt 2500 ]; then
        echo "[CRITICAL SAFETY WARNING] GPU $TARGET_GPU is currently BUSY (${MEM_USED} MiB VRAM used)!"
        echo "Please verify running jobs with nvidia-smi before proceeding."
        exit 1
    fi
    echo "Verified GPU $TARGET_GPU is idle (${MEM_USED} MiB used). Safe to allocate."
    nvidia-smi
fi

cleanup() {
    EXIT_STATUS=$?
    echo "[$(date)] Script exiting with status $EXIT_STATUS."
    echo "[$(date)] [Server Mode] System remains running (zero auto-shutdown)."
}
trap cleanup EXIT ERR INT TERM

# Locate preprocessed data directory
if [ -d "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$HOME/breastcancer_segmentation/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/breastcancer_segmentation/data/preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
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

# Deploy nnUNetResEncUNetLPlans.json (patch_size=[192,192,64], batch_size=2)
PLANS_SRC="$SCRIPT_DIR/nnUNetResEncUNetLPlans.json"
if [ ! -f "$PLANS_SRC" ]; then
    echo "Error: Missing $PLANS_SRC!"
    exit 1
fi
cp -f "$PLANS_SRC" "$PREPROCESSED_DIR/nnUNetResEncUNetLPlans.json"
mkdir -p "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2" 2>/dev/null || true
if [ "$PREPROCESSED_DIR" != "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2" ]; then
    cp -f "$PLANS_SRC" "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetResEncUNetLPlans.json" 2>/dev/null || true
    cp -f "$SPLITS_FILE" "$HOME/nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/splits_final.json" 2>/dev/null || true
fi

python3 -c "
import json
p = json.load(open('$PREPROCESSED_DIR/nnUNetResEncUNetLPlans.json'))['configurations']['3d_fullres']
s = json.load(open('$SPLITS_FILE'))[0]
assert p['batch_size'] == 2 and p['patch_size'] == [192, 192, 64], p
assert len(s['train']) == 785 and len(s['val']) == 197, (len(s['train']), len(s['val']))
print('Verified nnUNetResEncUNetLPlans -> bs:', p['batch_size'], '| patch:', p['patch_size'], '| Fold 0:', len(s['train']), '/', len(s['val']))
"

RESULTS_DIR="$nnUNet_results/Dataset501_BreastDCE_ISPY2/nnUNetTrainer_ResEncL192_200epochs__nnUNetResEncUNetLPlans__3d_fullres/fold_0"
mkdir -p "$RESULTS_DIR"

echo "=== STEP 2: REGISTER 5-PHASE RESENC-L (192x192x64, BS=2) TRAINER ==="
python3 "$SCRIPT_DIR/add_trainer_resenc_5phases_192_200epochs.py"

echo "=== STEP 3: CHECK CHECKPOINT & LAUNCH TRAINING ==="
EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]; then
    echo "Found existing checkpoint in $RESULTS_DIR. Resuming training with --c..."
    EXTRA_FLAGS="--c"
fi

echo "[$(date)] Starting nnUNetv2_train for ResEnc-UNet L (5 phases, 192x192x64, bs=2)..."
nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_ResEncL192_200epochs -p nnUNetResEncUNetLPlans $EXTRA_FLAGS

if [ ! -f "$RESULTS_DIR/validation/summary.json" ] && [ -f "$RESULTS_DIR/checkpoint_final.pth" ]; then
    echo "Notice: Running validation pass on checkpoint_final.pth..."
    nnUNetv2_train 501 3d_fullres 0 -tr nnUNetTrainer_ResEncL192_200epochs -p nnUNetResEncUNetLPlans --val
fi

echo "=== STEP 4: COMPUTE OFFICIAL PAPER METRICS (DICE, HD95, ASSD) ==="
python3 "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "ResEnc-UNet L (Official nnUNetv2, 5 Phases, 192x192x64, bs=2, 200 epochs)"

echo "=============================================================================="
echo "  RESENC-UNET L (5 PHASES, 192x192x64, BS=2) COMPLETE AT $(date)              "
echo "=============================================================================="
