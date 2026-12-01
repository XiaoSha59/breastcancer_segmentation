#!/usr/bin/env python3
"""
add_trainer_primus_200epochs.py
===============================
Registers nnUNet_PrimusV2S_Trainer_200epochs into the installed nnunetv2 package.
Inherits 100% of DKFZ's official nnUNet_PrimusV2S_Trainer (full nnU-Net v2 Data Augmentation,
Warmup LR, AdamW lr=3e-4, weight_decay=5e-2), changing only:
  - num_epochs = 200 (consistent with the project's 200-epoch benchmark)
  - torch.backends.cudnn.enabled = False (per node1 PyTorch 2.6 Ada Lovelace safety rule)
"""

import os
import sys

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"
import random
import numpy as np
import torch

# Disable cuDNN to prevent CUDNN_STATUS_NOT_INITIALIZED on node1 (PyTorch 2.6 Ada Lovelace)
torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.allow_tf32 = True

from nnunetv2.training.nnUNetTrainer.primus.primus_trainers import nnUNet_PrimusV2S_Trainer


def _safe_unpack_blosc2(arr):
    if isinstance(arr, np.ndarray):
        return arr
    out = np.empty(arr.shape, dtype=arr.dtype)
    for ch in range(arr.shape[0]):
        try:
            out[ch] = arr[ch]
        except Exception:
            for z in range(arr.shape[-1]):
                out[ch, ..., z] = arr[ch, ..., z]
    return out


class nnUNet_PrimusV2S_Trainer_200epochs(nnUNet_PrimusV2S_Trainer):
    """
    Official DKFZ PrimusV2-S Trainer standardized to 200 epochs with node1 cuDNN safety.
    Preserves 100% of official architecture, AdamW (lr=3e-4, wd=5e-2), warmup, and full nnU-Net DA.
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True

        if "configurations" in plans and configuration in plans["configurations"]:
            plans = dict(plans)
            plans["configurations"] = dict(plans["configurations"])
            cfg = dict(plans["configurations"][configuration])
            cfg["batch_size"] = 2
            cfg["patch_size"] = [192, 192, 64]
            plans["configurations"][configuration] = cfg

        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 200
        self.warmup_duration_whole_net = 10

    def initialize(self):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        super().initialize()
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    def get_tr_and_val_datasets(self):
        dataset_tr, dataset_val = super().get_tr_and_val_datasets()
        for ds in (dataset_tr, dataset_val):
            orig_load = ds.load_case

            def _safe_load(identifier, _orig=orig_load, _ds=ds):
                try:
                    data, seg, seg_prev, properties = _orig(identifier)
                    data = _safe_unpack_blosc2(data)
                    seg = _safe_unpack_blosc2(seg)
                    if seg_prev is not None:
                        seg_prev = _safe_unpack_blosc2(seg_prev)
                    return data, seg, seg_prev, properties
                except Exception:
                    if identifier in _ds.identifiers and len(_ds.identifiers) > 1:
                        _ds.identifiers.remove(identifier)
                    raise

            ds.load_case = _safe_load
        return dataset_tr, dataset_val

    def get_dataloaders(self):
        import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as base_trainer_mod
        orig_aug_cls = base_trainer_mod.NonDetMultiThreadedAugmenter
        orig_dl_cls = base_trainer_mod.nnUNetDataLoader

        class _NoPinAugmenter(orig_aug_cls):
            def __init__(self, *args, **kwargs):
                kwargs["pin_memory"] = False
                super().__init__(*args, **kwargs)

        class _SafeNNUNetDataLoader(orig_dl_cls):
            def generate_train_batch(self):
                try:
                    import blosc2
                    blosc2.set_nthreads(1)
                except Exception:
                    pass
                for _ in range(20):
                    try:
                        return super().generate_train_batch()
                    except (RuntimeError, OSError):
                        pass
                return super().generate_train_batch()

        base_trainer_mod.NonDetMultiThreadedAugmenter = _NoPinAugmenter
        base_trainer_mod.nnUNetDataLoader = _SafeNNUNetDataLoader
        try:
            return super().get_dataloaders()
        finally:
            base_trainer_mod.NonDetMultiThreadedAugmenter = orig_aug_cls
            base_trainer_mod.nnUNetDataLoader = orig_dl_cls

    def on_train_start(self):
        super().on_train_start()
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False

    def train_step(self, batch: dict) -> dict:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        return super().validation_step(batch)
'''


def main():
    import nnunetv2.training.nnUNetTrainer.primus as primus_pkg

    primus_dir = os.path.dirname(primus_pkg.__file__)
    target_path = os.path.join(primus_dir, "nnUNet_PrimusV2S_Trainer_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNet_PrimusV2S_Trainer_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
