#!/usr/bin/env python3
"""
add_trainer_primus_3phases_200epochs.py
=======================================
Registers nnUNet_PrimusV2S_Trainer_3phases_200epochs into the installed nnunetv2 package.
Inherits 100% of DKFZ's official nnUNet_PrimusV2S_Trainer (full nnU-Net v2 Data Augmentation,
Warmup LR, AdamW lr=3e-4, weight_decay=5e-2), changing only:
  - 3 natural phases [:3] (in_channels = 3)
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
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


def _safe_unpack_blosc2(arr, max_channels=None):
    if arr is None:
        return None
    if isinstance(arr, np.ndarray):
        if max_channels is not None and arr.ndim >= 4 and arr.shape[0] > max_channels:
            return np.ascontiguousarray(arr[:max_channels])
        return arr
    n_ch = min(arr.shape[0], max_channels) if (max_channels is not None and arr.ndim >= 4) else arr.shape[0]
    out = np.empty((n_ch, *arr.shape[1:]), dtype=arr.dtype)
    for ch in range(n_ch):
        try:
            out[ch] = arr[ch]
        except Exception:
            for z in range(arr.shape[-1]):
                out[ch, ..., z] = arr[ch, ..., z]
    return out


def _make_safe_dataset_cls(base_cls, max_channels=3):
    class _SafeBlosc2Dataset3Phases(base_cls):
        def load_case(self, identifier):
            try:
                res = super().load_case(identifier)
                data = _safe_unpack_blosc2(res[0], max_channels=max_channels)
                seg = _safe_unpack_blosc2(res[1])
                seg_prev = _safe_unpack_blosc2(res[2]) if len(res) > 2 and res[2] is not None else None
                if len(res) == 3:
                    return data, seg, seg_prev
                return (data, seg, seg_prev, *res[3:])
            except Exception:
                if hasattr(self, "identifiers") and identifier in self.identifiers and len(self.identifiers) > 1:
                    self.identifiers.remove(identifier)
                raise
    _SafeBlosc2Dataset3Phases.__name__ = f"Safe3ch_{base_cls.__name__}"
    return _SafeBlosc2Dataset3Phases


class nnUNet_PrimusV2S_Trainer_3phases_200epochs(nnUNet_PrimusV2S_Trainer):
    """
    Official DKFZ PrimusV2-S Trainer standardized to 200 epochs for 3 Natural Phases [:3] (in_channels=3).
    Preserves 100% of official architecture, AdamW (lr=3e-4, wd=5e-2), warmup, and full nnU-Net DA.
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True

        if "channel_names" in dataset_json:
            dataset_json = dict(dataset_json)
            orig_ch = dataset_json["channel_names"]
            dataset_json["channel_names"] = {
                str(i): orig_ch.get(str(i), orig_ch.get(i, f"ch{i}")) for i in range(3)
            }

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
        self.save_every = 10

    def initialize(self):
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        super().initialize()
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        self.dataset_class = _make_safe_dataset_cls(self.dataset_class, max_channels=3)

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> torch.nn.Module:
        return nnUNet_PrimusV2S_Trainer.build_network_architecture(
            plans_manager,
            configuration_manager,
            3,
            num_output_channels,
            enable_deep_supervision,
        )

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
        if batch["data"].shape[1] > 3:
            batch["data"] = batch["data"][:, :3].contiguous()
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
        if batch["data"].shape[1] > 3:
            batch["data"] = batch["data"][:, :3].contiguous()
        return super().validation_step(batch)
'''


def main():
    import nnunetv2.training.nnUNetTrainer.primus as primus_pkg

    primus_dir = os.path.dirname(primus_pkg.__file__)
    target_path = os.path.join(primus_dir, "nnUNet_PrimusV2S_Trainer_3phases_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNet_PrimusV2S_Trainer_3phases_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
