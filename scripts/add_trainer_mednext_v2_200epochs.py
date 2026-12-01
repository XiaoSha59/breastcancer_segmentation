#!/usr/bin/env python3
"""
add_trainer_mednext_v2_200epochs.py
===================================
Installs the 100% verbatim official MIC-DKFZ/MedNeXt architecture package
(scripts/nnunet_mednext) into Python site-packages and registers
nnUNetTrainer_MedNeXt_L_k3_200epochs into nnunetv2.

Official source reference:
  - Architecture: https://github.com/MIC-DKFZ/MedNeXt
    (MedNextV1.py, blocks.py, create_mednext_v1.py - 61.78M params,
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
import numpy as np
import torch
from torch._dynamo import OptimizedModule
from torch.nn.parallel import DistributedDataParallel as DDP

def _enforce_cudnn_policy():
    if os.environ.get("GCP_CLOUD_INSTANCE") == "1":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True

_enforce_cudnn_policy()

from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


def _safe_unpack_blosc2(arr):
    if arr is None or isinstance(arr, np.ndarray):
        return arr
    out = np.empty(arr.shape, dtype=arr.dtype)
    for ch in range(arr.shape[0]):
        try:
            out[ch] = arr[ch]
        except Exception:
            for z in range(arr.shape[-1]):
                out[ch, ..., z] = arr[ch, ..., z]
    return out


def _make_safe_dataset_cls(base_cls):
    class _SafeBlosc2Dataset(base_cls):
        def load_case(self, identifier):
            try:
                res = super().load_case(identifier)
                data = _safe_unpack_blosc2(res[0])
                seg = _safe_unpack_blosc2(res[1])
                seg_prev = _safe_unpack_blosc2(res[2]) if len(res) > 2 and res[2] is not None else None
                if len(res) == 3:
                    return data, seg, seg_prev
                return (data, seg, seg_prev, *res[3:])
            except Exception:
                if hasattr(self, "identifiers") and identifier in self.identifiers and len(self.identifiers) > 1:
                    self.identifiers.remove(identifier)
                raise
    _SafeBlosc2Dataset.__name__ = f"Safe_{base_cls.__name__}"
    return _SafeBlosc2Dataset


class nnUNetTrainer_MedNeXt_L_k3_200epochs(nnUNetTrainer):
    """
    Official MIC-DKFZ MedNeXt-L (kernel_size=3, 61.78M params) inside nnU-Net v2:
    - Exact author architecture via create_mednext_v1(L, kernel_size=3)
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
        _enforce_cudnn_policy()

        if "configurations" in plans and configuration in plans["configurations"]:
            plans = dict(plans)
            plans["configurations"] = dict(plans["configurations"])
            cfg = dict(plans["configurations"][configuration])
            cfg["batch_size"] = 2
            cfg["patch_size"] = [192, 192, 64]
            plans["configurations"][configuration] = cfg

        super().__init__(plans, configuration, fold, dataset_json, device)
        self.initial_lr = 1e-3
        self.num_epochs = 200
        self.save_every = 5
        self.enable_deep_supervision = True

    def initialize(self):
        _enforce_cudnn_policy()
        super().initialize()
        _enforce_cudnn_policy()
        if self.dataset_class is None:
            from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        self.dataset_class = _make_safe_dataset_cls(self.dataset_class)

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
            num_input_channels=num_input_channels,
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
        _enforce_cudnn_policy()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        _enforce_cudnn_policy()

    def train_step(self, batch: dict) -> dict:
        _enforce_cudnn_policy()
        return super().train_step(batch)

    def validation_step(self, batch: dict) -> dict:
        _enforce_cudnn_policy()
        return super().validation_step(batch)
'''


def main():
    import nnunetv2
    import nnunetv2.training.nnUNetTrainer.variants.network_architecture as arch_pkg

    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_pkg = os.path.join(script_dir, "nnunet_mednext")
    site_packages = os.path.dirname(os.path.dirname(nnunetv2.__file__))
    dst_pkg = os.path.join(site_packages, "nnunet_mednext")

    if not os.path.isdir(src_pkg):
        raise FileNotFoundError(f"Missing official nnunet_mednext source package at {src_pkg}")

    if os.path.exists(dst_pkg):
        shutil.rmtree(dst_pkg)
    shutil.copytree(src_pkg, dst_pkg)
    print(f"Installed verbatim official nnunet_mednext package to: {dst_pkg}")

    arch_dir = os.path.dirname(arch_pkg.__file__)
    target_path = os.path.join(arch_dir, "nnUNetTrainer_MedNeXt_L_k3_200epochs.py")
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(TRAINER_CODE)
    print(f"Registered nnUNetTrainer_MedNeXt_L_k3_200epochs at: {target_path}")


if __name__ == "__main__":
    main()
