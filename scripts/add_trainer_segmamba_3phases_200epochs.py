#!/usr/bin/env python3
"""
add_trainer_segmamba_3phases_200epochs.py
=========================================
Installs the 100% verbatim official ge-xing/SegMamba architecture package
(scripts/official_segmamba, including TriOrientatedMamba bimamba_type="v3")
into Python site-packages and registers nnUNetTrainer_SegMamba_3phases_200epochs
into nnunetv2 (3 Natural Phases [:3], in_chans=3).

Official source reference:
  - Architecture: https://github.com/ge-xing/SegMamba
    (model_segmamba/segmamba.py + TriOrientatedMamba bimamba_type="v3"
     from mamba/mamba_ssm/modules/mamba_simple.py, num_slices=[64,32,16,8])
  - Optimizer & LR: SGD(lr=1e-2, momentum=0.99, nesterov=True, weight_decay=3e-5) + PolyLR
    (SegMamba Paper Sec. 3.2 & 3_train.py — identical to nnUNetTrainer default)
  - Augmentation & Inference: nnU-Net v2 Full 8 online DA + Gaussian sliding window + mirror TTA
"""

import os
import shutil

TRAINER_CODE = '''import os
os.environ["nnUNet_compile"] = "False"
os.environ["BLOSC_PREFETCH"] = "0"
import torch
import torch.utils.checkpoint as cp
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
from official_segmamba.mamba_v3 import load_official_segmamba_class


def _wrap_activation_checkpoint(module: torch.nn.Module):
    """Wrap forward with gradient checkpointing during training without altering architecture."""
    orig_forward = module.forward

    def wrapped_forward(*args, **kwargs):
        if (
            module.training
            and torch.is_grad_enabled()
            and not kwargs
            and any(torch.is_tensor(a) and a.requires_grad for a in args)
        ):
            return cp.checkpoint(orig_forward, *args, use_reentrant=False)
        return orig_forward(*args, **kwargs)

    module.forward = wrapped_forward


class nnUNetTrainer_SegMamba_3phases_200epochs(nnUNetTrainer):
    """
    Official ge-xing/SegMamba (arXiv:2401.13560v4) inside nnU-Net v2 for 3 Natural Phases [:3]:
    - Verbatim SegMamba (GSC + TriOrientatedMamba bimamba_type="v3" + UnetrUpBlock, in_chans=3)
    - Patch size [192, 192, 64], batch_size=2 (matches dataset nnUNetPlans; divisible by nslices=[64,32,16,8])
    - Optional SEGMAMBA_USE_CHECKPOINT=1 saves activation VRAM on 24GB GPUs without editing segmamba.py
    - Author optimizer: default nnUNetTrainer SGD(lr=1e-2, momentum=0.99, nesterov=True, wd=3e-5) + PolyLR
    - Full 8-transform nnU-Net v2 online DA, 200 epochs, deep_supervision=False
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
        self.initial_lr = 1e-2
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

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = False,
    ) -> torch.nn.Module:
        SegMamba = load_official_segmamba_class()
        model = SegMamba(
            in_chans=3,
            out_chans=num_output_channels,
            depths=[2, 2, 2, 2],
            feat_size=[48, 96, 192, 384],
        )
        if os.environ.get("SEGMAMBA_USE_CHECKPOINT", "0") == "1":
            for mod in (
                model.vit.gscs[0],
                model.vit.stages[0],
                model.vit.gscs[1],
                model.vit.stages[1],
                model.decoder3,
                model.decoder2,
                model.decoder1,
            ):
                _wrap_activation_checkpoint(mod)
        return model

    def set_deep_supervision_enabled(self, enabled: bool):
        pass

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
    src_pkg = os.path.join(script_dir, "official_segmamba")
    src_helper = os.path.join(script_dir, "nnunet_safeguards.py")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_pkg = os.path.join(site_packages, "official_segmamba")
    dst_helper = os.path.join(site_packages, "nnunet_safeguards.py")

    if not os.path.isdir(src_pkg):
        raise FileNotFoundError(f"Missing official_segmamba source package at {src_pkg}")
    if not os.path.isfile(src_helper):
        raise FileNotFoundError(f"Missing shared safeguard module at {src_helper}")

    shutil.copy2(src_helper, dst_helper)
    print(f"Installed nnunet_safeguards.py to: {dst_helper}")

    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg)
    print(f"Installed verbatim official_segmamba package to: {dst_pkg}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNetTrainer_SegMamba_3phases_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainer_SegMamba_3phases_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
