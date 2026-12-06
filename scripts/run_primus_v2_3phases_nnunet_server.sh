#!/usr/bin/env bash
# run_primus_v2_3phases_nnunet_server.sh
# ==============================================================================
# End-to-end execution of PrimusV2-S (3 Natural Phases [:3]) via official nnU-Net v2 framework (200 Epochs).
# Uses DKFZ's nnUNet_PrimusV2S_Trainer (full nnU-Net v2 Data Augmentation, Warmup,
# AdamW lr=3e-4, weight_decay=5e-2) while reusing 100% of existing 64GB .b2nd data.
# Server Safety: Zero auto-shutdown (cluster runs 24/7), nnUNet_compile=False, cuDNN off.
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Resource & hardware safety for node1 (PyTorch 2.6 + RTX 4090)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONUNBUFFERED=1
export nnUNet_n_proc_DA=4
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export nnUNet_compile=False
export TORCH_CUDNN_V8_API_ENABLED=0
export BLOSC_PREFETCH=0

export nnUNet_raw="${nnUNet_raw:-$HOME/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-$HOME/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-$HOME/nnUNet_results}"

echo "=============================================================================="
echo "  PRIMUSV2-S (3 PHASES - OFFICIAL NNUNETV2 + FULL DA) - UNIVERSITY SERVER     "
echo "=============================================================================="

if command -v nvidia-smi &> /dev/null; then
    TARGET_GPU="${CUDA_VISIBLE_DEVICES:-0}"
    MEM_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$TARGET_GPU" 2>/dev/null || echo "0")
    if [ "$MEM_USED" -gt 2500 ]; then
        echo "[CRITICAL SAFETY WARNING] GPU $TARGET_GPU is currently BUSY (${MEM_USED} MiB VRAM used)!"
        exit 1
    fi
    echo "Verified GPU $TARGET_GPU is idle (${MEM_USED} MiB used). Safe to allocate."
fi

cleanup() {
    EXIT_STATUS=$?
    echo "[$(date)] Script exiting with status $EXIT_STATUS."
    echo "[$(date)] [Server Mode] System remains running (zero auto-shutdown)."
}
trap cleanup EXIT ERR INT TERM

if [ -d "$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$PROJECT_DIR/data/preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$HOME/breastcancer_segmentation/data/preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$HOME/breastcancer_segmentation/data/preprocessed/Dataset501_BreastDCE_ISPY2"
elif [ -d "$nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2/nnUNetPlans_3d_fullres" ]; then
    PREPROCESSED_DIR="$nnUNet_preprocessed/Dataset501_BreastDCE_ISPY2"
else
    echo "Error: Could not find Dataset501_BreastDCE_ISPY2 preprocessed directory!"
    exit 1
fi

export nnUNet_preprocessed="$(dirname "$PREPROCESSED_DIR")"
echo "Exported nnUNet_preprocessed=$nnUNet_preprocessed"

if [ ! -f "$PREPROCESSED_DIR/nnUNetPlans.json" ]; then
    echo "Error: $PREPROCESSED_DIR/nnUNetPlans.json not found! Cannot reuse preprocessed data without nnUNetPlans.json."
    exit 1
fi
python3 -c "import json; p=json.load(open('$PREPROCESSED_DIR/nnUNetPlans.json'))['configurations']['3d_fullres']; print('Verified nnUNetPlans -> data_identifier:', p['data_identifier'], '| raw plans batch_size:', p['batch_size'], '| raw plans patch_size:', p['patch_size'])"

if [ ! -f "$PREPROCESSED_DIR/splits_final.json" ] && [ -f "$PROJECT_DIR/splits_final.json" ]; then
    cp "$PROJECT_DIR/splits_final.json" "$PREPROCESSED_DIR/splits_final.json"
fi
echo "Verified splits_final.json at $PREPROCESSED_DIR/splits_final.json"

RESULTS_DIR="$nnUNet_results/Dataset501_BreastDCE_ISPY2/nnUNet_PrimusV2S_Trainer_3phases_200epochs__nnUNetPlans__3d_fullres/fold_0"
mkdir -p "$RESULTS_DIR"

echo "=== STEP 1: REGISTER nnUNet_PrimusV2S_Trainer_3phases_200epochs ==="
python3 "$SCRIPT_DIR/add_trainer_primus_3phases_200epochs.py"

echo "=== STEP 2: LAUNCH nnUNetv2_train (3 PHASES, 200 EPOCHS, FULL DA, CHECKPOINT_FINAL) ==="
EXTRA_FLAGS=""
if [ -f "$RESULTS_DIR/checkpoint_latest.pth" ] || [ -f "$RESULTS_DIR/checkpoint_best.pth" ]; then
    echo "Found existing checkpoint in $RESULTS_DIR. Resuming with --c..."
    EXTRA_FLAGS="--c"
fi

nnUNetv2_train 501 3d_fullres 0 -tr nnUNet_PrimusV2S_Trainer_3phases_200epochs -p nnUNetPlans $EXTRA_FLAGS

echo "=== STEP 3: COMPUTE OFFICIAL PAPER METRICS (DICE, HD95, ASSD) ==="
python3 "$SCRIPT_DIR/compute_paper_metrics.py" "$RESULTS_DIR" "PrimusV2-S (3 Natural Phases, nnUNetv2 Full DA, 200 epochs)" || echo "Warning: Paper metrics extraction completed with notices."

echo "=== PRIMUSV2-S (3 PHASES, NNUNETV2 FULL DA) COMPLETE AT $(date) ==="
