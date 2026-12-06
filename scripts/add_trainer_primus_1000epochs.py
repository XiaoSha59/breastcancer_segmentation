#!/usr/bin/env python3
"""
add_trainer_primus_1000epochs.py
================================
Installs scripts/nnunet_safeguards.py into Python site-packages and registers
nnUNet_PrimusV2S_Trainer_1000epochs into nnunetv2.

Official source references:
  - Architecture & Trainer: MIC-DKFZ/nnUNet (Wald et al., arXiv:2503.01835 / TMLR 2026)
    nnUNet_PrimusV2S_Trainer with exact author defaults:
      * 5 DCE-MRI phases (in_channels=5, num_classes=2)
      * num_epochs=1000, warmup_duration_whole_net=50 (5% linear warmup)
      * AdamW(lr=3e-4, weight_decay=5e-2, betas=(0.9, 0.98)) + PolyLRScheduler_offset
      * Full 8 nnU-Net v2 online DA, Deep Supervision=False, grad_clip=1
      * patch_size=[192, 192, 64], batch_size=2
  - Hardware safeguards: GCP L4 (GCP_CLOUD_INSTANCE=1 -> cuDNN=True) / node1 fallback,
    Blosc2 safe channel unpack, pin_memory=False, save_every=10 for safe auto-resume.
"""

import os
import shutil

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"
import torch
torch.set_num_threads(4)

from nnunet_safeguards import (
    build_safe_dataloaders,
    enforce_cudnn_policy,
    enforce_plans_config,
    make_safe_dataset_cls,
)

enforce_cudnn_policy()

from nnunetv2.training.nnUNetTrainer.primus.primus_trainers import nnUNet_PrimusV2S_Trainer


class nnUNet_PrimusV2S_Trainer_1000epochs(nnUNet_PrimusV2S_Trainer):
    """
    Official DKFZ PrimusV2-S Trainer running the full 1000-epoch schedule
    (warmup_duration_whole_net=50, AdamW lr=3e-4, wd=5e-2, Full 8 online DA).
    Uses GCP_CLOUD_INSTANCE=1 for cuDNN acceleration on L4 GPUs while remaining safe on node1.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        enforce_cudnn_policy()
        plans = enforce_plans_config(plans, configuration, batch_size=2, patch_size=[192, 192, 64])
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
        self.warmup_duration_whole_net = 50
        self.save_every = 10

    def initialize(self):
        enforce_cudnn_policy()
        super().initialize()
        enforce_cudnn_policy()
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        self.dataset_class = make_safe_dataset_cls(self.dataset_class, max_channels=None)

    def get_dataloaders(self):
        return build_safe_dataloaders(super().get_dataloaders)

    def on_train_start(self):
        super().on_train_start()
        enforce_cudnn_policy()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        enforce_cudnn_policy()

    def train_step(self, batch: dict) -> dict:
        enforce_cudnn_policy()
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        enforce_cudnn_policy()
        return super().validation_step(batch)
'''


def main():
    import nnunetv2
    import nnunetv2.training.nnUNetTrainer.variants.network_architecture as arch_pkg

    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_helper = os.path.join(script_dir, "nnunet_safeguards.py")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_helper = os.path.join(site_packages, "nnunet_safeguards.py")

    if not os.path.isfile(src_helper):
        raise FileNotFoundError(f"Missing shared safeguard module at {src_helper}")

    shutil.copy2(src_helper, dst_helper)
    print(f"Installed nnunet_safeguards.py to: {dst_helper}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNet_PrimusV2S_Trainer_1000epochs.py")
    with open(target_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNet_PrimusV2S_Trainer_1000epochs at: {target_path}")


if __name__ == "__main__":
    main()
