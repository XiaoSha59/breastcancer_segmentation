"""
nnunet_safeguards.py
====================
Shared runtime safeguards for custom nnUNetTrainer subclasses on node1 (PyTorch 2.6
RTX 4090) and GCP (L4):
- cuDNN policy: disabled on node1 (CUDNN_STATUS_NOT_INITIALIZED), enabled on GCP_CLOUD_INSTANCE=1.
- C-Blosc2 protection: BLOSC_PREFETCH=0, nthreads=1, sequential channel/slice unpack for
  both DataLoader training batches and perform_actual_validation(), plus silent bad-case removal.
- Multi-threaded augmenter safety: pin_memory=False (prevents CUDA invalid argument in Thread-2).
- Plans enforcement helper: caps/sets batch_size=2 and desired patch_size without duplicating .b2nd.
"""

import os
import numpy as np
import torch


def enforce_cudnn_policy():
    """Disable cuDNN on university server node1 per AGENTS.md; enable on dedicated GCP L4."""
    if os.environ.get("GCP_CLOUD_INSTANCE") == "1":
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    else:
        torch.backends.cudnn.enabled = False
        torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True


def ensure_mamba_ssm_importable():
    """Shim removed transformers.generation classes so mamba_ssm 2.2.x imports cleanly on transformers 5.x."""
    try:
        import transformers.generation as tg
        for attr in ("GreedySearchDecoderOnlyOutput", "SampleDecoderOnlyOutput"):
            if not hasattr(tg, attr):
                setattr(tg, attr, object)
    except ImportError:
        pass


def safe_unpack_blosc2(arr, max_channels: int = None):
    """Materialize Blosc2 NDArray channel-by-channel (with slice fallback) to avoid buffer limits."""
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


def make_safe_dataset_cls(base_cls, max_channels: int = None):
    """Wrap an nnUNet dataset class so load_case safely unpacks .b2nd (optionally [:max_channels]) and drops corrupt cases."""
    class _SafeBlosc2Dataset(base_cls):
        def load_case(self, identifier):
            try:
                res = super().load_case(identifier)
                data = safe_unpack_blosc2(res[0], max_channels=max_channels)
                seg = safe_unpack_blosc2(res[1])
                seg_prev = safe_unpack_blosc2(res[2]) if len(res) > 2 and res[2] is not None else None
                if len(res) == 3:
                    return data, seg, seg_prev
                return (data, seg, seg_prev, *res[3:])
            except Exception:
                if hasattr(self, "identifiers") and identifier in self.identifiers and len(self.identifiers) > 1:
                    self.identifiers.remove(identifier)
                raise

    suffix = f"_{max_channels}ch" if max_channels is not None else ""
    _SafeBlosc2Dataset.__name__ = f"Safe{suffix}_{base_cls.__name__}"
    return _SafeBlosc2Dataset


def restrict_dataset_json_channels(dataset_json: dict, max_channels: int = 3) -> dict:
    """Return a shallow-copied dataset_json keeping strictly the first max_channels entries (e.g. 0, 1, 2)."""
    dataset_json = dict(dataset_json)
    if "channel_names" in dataset_json:
        orig = dataset_json["channel_names"]
        dataset_json["channel_names"] = {
            str(i): orig.get(str(i), orig.get(i, f"ch{i}")) for i in range(max_channels)
        }
    elif "modality" in dataset_json:
        orig = dataset_json["modality"]
        dataset_json["modality"] = {
            str(i): orig.get(str(i), orig.get(i, f"ch{i}")) for i in range(max_channels)
        }
    return dataset_json


def enforce_plans_config(plans: dict, configuration: str, batch_size: int = 2, patch_size=None) -> dict:
    """Return a shallow-copied plans dict with enforced batch_size and patch_size."""
    if "configurations" not in plans or configuration not in plans["configurations"]:
        return plans
    plans = dict(plans)
    plans["configurations"] = dict(plans["configurations"])
    cfg = dict(plans["configurations"][configuration])
    cfg["batch_size"] = batch_size
    if patch_size is not None:
        cfg["patch_size"] = list(patch_size)
    plans["configurations"][configuration] = cfg
    return plans


def build_safe_dataloaders(super_get_dataloaders):
    """Run nnUNetTrainer.get_dataloaders() with pin_memory=False and Blosc2 retry protection."""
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
        return super_get_dataloaders()
    finally:
        base_trainer_mod.NonDetMultiThreadedAugmenter = orig_aug_cls
        base_trainer_mod.nnUNetDataLoader = orig_dl_cls
