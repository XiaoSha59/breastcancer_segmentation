#!/usr/bin/env python3
"""
add_trainer_mednext_v2_3phases_200epochs.py
===========================================
Installs the 100% verbatim official MIC-DKFZ/MedNeXt architecture package
(scripts/nnunet_mednext) into Python site-packages and registers
nnUNetTrainer_MedNeXt_L_k3_3phases_200epochs into nnunetv2 (3 Natural Phases [:3], in_channels=3).

Official source reference:
  - Architecture: https://github.com/MIC-DKFZ/MedNeXt
    (MedNextV1.py, blocks.py, create_mednext_v1.py -
     exp_r=[3,4,8,8,8,8,8,4,3], block_counts=[3,4,8,8,8,8,8,4,3],
     do_res=True, do_res_up_down=True, checkpoint_style='outside_block')
  - Optimizer & LR: nnUNetTrainerV2_MedNeXt_L_kernel3 (AdamW lr=1e-3, eps=1e-4)
  - Framework: nnU-Net v2 (Full 8 online DA, 200 epochs x 250 steps, checkpoint_final)
"""

import os
import shutil

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"
import torch
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel as DDP

from nnunet_safeguards import (
    build_safe_dataloaders,
    enforce_cudnn_policy,
    enforce_plans_config,
    make_safe_dataset_cls,
    restrict_dataset_json_channels,
)

enforce_cudnn_policy()

from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainer_MedNeXt_L_k3_3phases_200epochs(nnUNetTrainer):
    """
    Official MIC-DKFZ MedNeXt-L (kernel_size=3) inside nnU-Net v2 for 3 Natural Phases [:3]:
    - Exact author architecture via create_mednext_v1(L, kernel_size=3, num_input_channels=3)
    - Author optimizer: AdamW(lr=1e-3, weight_decay=3e-5, eps=1e-4) + PolyLR
    - Full 8-transform nnU-Net v2 online DA, 200 epochs, batch_size=2, patch=[192,192,64]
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
        self.initial_lr = 1e-3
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
        self.dataset_class = make_safe_dataset_cls(self.dataset_class, max_channels=3)

    def _get_deep_supervision_scales(self):
        if self.enable_deep_supervision:
            return [
                [1.0, 1.0, 1.0],
                [0.5, 0.5, 0.5],
                [0.25, 0.25, 0.25],
                [0.125, 0.125, 0.125],
                [0.0625, 0.0625, 0.0625],
            ]
        return None

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> torch.nn.Module:
        return create_mednext_v1(
            num_input_channels=3,
            num_classes=num_output_channels,
            model_id="L",
            kernel_size=3,
            deep_supervision=enable_deep_supervision,
        )

    def set_deep_supervision_enabled(self, enabled: bool):
        mod = self.network.module if isinstance(self.network, DDP) else self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        mod.do_ds = enabled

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
    src_pkg = os.path.join(script_dir, "nnunet_mednext")
    src_helper = os.path.join(script_dir, "nnunet_safeguards.py")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_pkg = os.path.join(site_packages, "nnunet_mednext")
    dst_helper = os.path.join(site_packages, "nnunet_safeguards.py")

    if not os.path.isdir(src_pkg):
        raise FileNotFoundError(f"Missing official nnunet_mednext source package at {src_pkg}")

    shutil.copy2(src_helper, dst_helper)
    print(f"Installed nnunet_safeguards.py to: {dst_helper}")

    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg)
    print(f"Installed verbatim official nnunet_mednext package to: {dst_pkg}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNetTrainer_MedNeXt_L_k3_3phases_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainer_MedNeXt_L_k3_3phases_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
