#!/usr/bin/env python3
"""
add_trainer_resenc_5phases_192_200epochs.py
===========================================
Installs scripts/nnunet_safeguards.py into Python site-packages and registers
nnUNetTrainer_ResEncL192_200epochs into nnunetv2.

Official source references:
  - Architecture: 100% official ResidualEncoderUNet (dynamic-network-architectures /
    MIC-DKFZ/nnUNet, "nnU-Net Revisited", MICCAI 2024), 5 DCE-MRI phases, 2 classes.
  - Plans: nnUNetResEncUNetLPlans locked to patch_size=[192, 192, 64], batch_size=2
    for fair comparison across the 24GB RTX 4090 benchmark (node1, cudnn.enabled=False).
  - Schedule: 200 epochs x 250 iter, Full 8 nnU-Net v2 online DA, checkpoint_final val.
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

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_ResEncL192_200epochs(nnUNetTrainer):
    """
    Official ResidualEncoderUNet-L (5 DCE-MRI phases) standardized to:
    - patch_size=[192, 192, 64], batch_size=2 (matches 6 SOTA baselines on 24GB RTX 4090)
    - 200 epochs x 250 steps, default nnU-Net SGD(lr=1e-2, momentum=0.99, wd=3e-5) + PolyLR
    - Full 8 online DA, DC_and_CE_loss, Deep Supervision=True, checkpoint_final validation
    - node1 safeguards: cuDNN disabled globally, Blosc2 safe unpack, pin_memory=False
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
        self.num_epochs = 200
        self.save_every = 5
        self.enable_deep_supervision = True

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
    target_path = os.path.join(arch_dir, "nnUNetTrainer_ResEncL192_200epochs.py")
    with open(target_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainer_ResEncL192_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
