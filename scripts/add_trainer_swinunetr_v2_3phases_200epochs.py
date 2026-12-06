#!/usr/bin/env python3
"""
add_trainer_swinunetr_v2_3phases_200epochs.py
=============================================
Installs scripts/nnunet_safeguards.py into Python site-packages and registers
nnUNetTrainer_SwinUNETR_V2_3phases_200epochs into nnunetv2 (3 Natural Phases [:3], in_channels=3).

Official source references:
  - SwinUNETR-V2 (MICCAI 2023): He et al., LNCS 14223 ch. 40, pp. 416-426
  - MONAI official SwinUNETR: https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/BTCV
    and monai.networks.nets.SwinUNETR(..., feature_size=48, downsample='mergingv2', use_v2=True)
  - nnU-Net Revisited (MICCAI 2024) & Primus (TMLR 2026 Appendix A.2 #5):
    Integrated directly into nnU-Net v2 (Full 8 online DA, AdamW lr=5e-4, eps=1e-4,
    weight_decay=3e-5, grad_clip=12, PolyLR, Deep Supervision=False,
    perform_actual_validation with Gaussian sliding window + mirror TTA).
"""

import os
import shutil

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"

import inspect
import torch
from monai.networks.nets import SwinUNETR
from nnunet_safeguards import (
    build_safe_dataloaders,
    enforce_cudnn_policy,
    enforce_plans_config,
    make_safe_dataset_cls,
    restrict_dataset_json_channels,
)

enforce_cudnn_policy()

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainer_SwinUNETR_V2_3phases_200epochs(nnUNetTrainer):
    """
    Official MONAI SwinUNETR-V2 (feature_size=48, use_v2=True, downsample='mergingv2')
    standardized inside nnU-Net v2 for 3 Natural DCE-MRI Phases [:3] (in_channels=3):
    - Optimizer: AdamW(lr=5e-4, weight_decay=3e-5, eps=1e-4) + PolyLRScheduler
    - Full 8-transform nnU-Net v2 online DA, 200 epochs x 250 steps
    - batch_size=2, patch_size=[192, 192, 64] (divisible by 2^5=32), use_checkpoint=True
    - save_every=5 in-place checkpointing + Blosc2/node1/GCP safeguards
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
        dataset_json = restrict_dataset_json_channels(dataset_json, max_channels=3)
        plans = enforce_plans_config(plans, configuration, batch_size=2, patch_size=[192, 192, 64])
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 5e-4
        self.weight_decay = 3e-5
        self.num_epochs = 200
        self.save_every = 5
        self.enable_deep_supervision = False

    def initialize(self):
        enforce_cudnn_policy()
        super().initialize()
        enforce_cudnn_policy()
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        self.dataset_class = make_safe_dataset_cls(self.dataset_class, max_channels=3)

    def set_deep_supervision_enabled(self, enabled: bool):
        # SwinUNETR-V2 outputs single full-resolution logits (deep supervision disabled)
        pass

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = False,
    ) -> torch.nn.Module:
        sig = inspect.signature(SwinUNETR.__init__)
        kwargs = dict(
            in_channels=3,
            out_channels=num_output_channels,
            feature_size=48,
            use_checkpoint=True,
            spatial_dims=3,
            downsample="mergingv2",
            use_v2=True,
        )
        if "img_size" in sig.parameters:
            kwargs["img_size"] = tuple(configuration_manager.patch_size)
        return SwinUNETR(**kwargs)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            self.initial_lr,
            weight_decay=self.weight_decay,
            eps=1e-4,
        )
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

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
        if batch["data"].shape[1] > 3:
            batch["data"] = batch["data"][:, :3].contiguous()
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        enforce_cudnn_policy()
        if batch["data"].shape[1] > 3:
            batch["data"] = batch["data"][:, :3].contiguous()
        return super().validation_step(batch)
'''


def main():
    import nnunetv2
    import nnunetv2.training.nnUNetTrainer.variants.network_architecture as arch_pkg

    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_helper = os.path.join(script_dir, "nnunet_safeguards.py")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_helper = os.path.join(site_packages, "nnunet_safeguards.py")

    shutil.copy2(src_helper, dst_helper)
    print(f"Installed nnunet_safeguards.py to: {dst_helper}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNetTrainer_SwinUNETR_V2_3phases_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainer_SwinUNETR_V2_3phases_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
