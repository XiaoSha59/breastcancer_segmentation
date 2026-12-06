#!/usr/bin/env python3
"""
add_trainer_umamba_3phases_200epochs.py
=======================================
Installs the 100% verbatim official bowang-lab/U-Mamba architecture package
(scripts/official_umamba/UMambaBot_3d.py + compat.py) into Python site-packages
and registers nnUNetTrainerUMambaBot_3phases_200epochs into nnunetv2 (3 Natural Phases [:3], in_channels=3).

Official source reference:
  - Architecture: https://github.com/bowang-lab/U-Mamba
    (umamba/nnunetv2/nets/UMambaBot_3d.py — UNetResEncoder + MambaLayer + UNetResDecoder,
     using official CUDA mamba_ssm.Mamba at bottleneck, NO synthetic PyTorch Mamba fallback)
  - Paper: https://arxiv.org/pdf/2401.04722 (Jun Ma et al., Bo Wang Lab)
  - Optimizer & Loss: nnUNetTrainer default SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5)
    + PolyLR + unweighted Dice & Cross-Entropy Deep Supervision (Paper Sec. 3.2)
"""

import os
import shutil

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"
import torch
from torch import nn
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel as DDP
torch.set_num_threads(4)

from nnunet_safeguards import (
    build_safe_dataloaders,
    enforce_cudnn_policy,
    enforce_plans_config,
    ensure_mamba_ssm_importable,
    make_safe_dataset_cls,
    restrict_dataset_json_channels,
)

enforce_cudnn_policy()
ensure_mamba_ssm_importable()

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from official_umamba.compat import build_official_umamba_bot_3d_from_plans


class nnUNetTrainerUMambaBot_3phases_200epochs(nnUNetTrainer):
    """
    Official bowang-lab/U-Mamba Bot 3D (arXiv:2401.04722) inside nnU-Net v2 for 3 Natural Phases [:3]:
    - Verbatim UMambaBot_3d (UNetResEncoder + official mamba_ssm.Mamba bottleneck + UNetResDecoder, in_channels=3)
    - Plans: nnUNetPlans ([192, 192, 64], batch_size=2 for 24GB GPUs)
    - Author optimizer: default nnUNetTrainer SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5) + PolyLR
    - Full 8-transform nnU-Net v2 online DA, 200 epochs, deep_supervision=True
    - save_every=5 checkpointing + Blosc2/node1/GCP safeguards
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

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        model = build_official_umamba_bot_3d_from_plans(
            plans_manager=plans_manager,
            configuration_manager=configuration_manager,
            num_input_channels=3,
            num_output_channels=num_output_channels,
            deep_supervision=enable_deep_supervision,
        )
        return model

    def set_deep_supervision_enabled(self, enabled: bool):
        mod = self.network.module if isinstance(self.network, DDP) else self.network
        if isinstance(mod, OptimizedModule):
            mod = mod._orig_mod
        mod.decoder.deep_supervision = enabled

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
    src_pkg = os.path.join(script_dir, "official_umamba")
    src_helper = os.path.join(script_dir, "nnunet_safeguards.py")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_pkg = os.path.join(site_packages, "official_umamba")
    dst_helper = os.path.join(site_packages, "nnunet_safeguards.py")

    if not os.path.isdir(src_pkg):
        raise FileNotFoundError(f"Missing official_umamba source package at {src_pkg}")
    if not os.path.isfile(src_helper):
        raise FileNotFoundError(f"Missing shared safeguard module at {src_helper}")

    shutil.copy2(src_helper, dst_helper)
    print(f"Installed nnunet_safeguards.py to: {dst_helper}")

    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg)
    print(f"Installed verbatim official_umamba package to: {dst_pkg}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNetTrainerUMambaBot_3phases_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainerUMambaBot_3phases_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
