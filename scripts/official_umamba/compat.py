"""Plans compatibility adapter for verbatim bowang-lab/U-Mamba on nnU-Net v2 (>= 2.4)."""

from torch import nn
from dynamic_network_architectures.building_blocks.helper import (
    convert_dim_to_conv_op,
    get_matching_instancenorm,
)
from nnunetv2.utilities.network_initialization import InitWeights_He
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager

from official_umamba.UMambaBot_3d import UMambaBot


def build_official_umamba_bot_3d_from_plans(
    plans_manager: PlansManager,
    configuration_manager: ConfigurationManager,
    num_input_channels: int,
    num_output_channels: int,
    deep_supervision: bool = True,
) -> nn.Module:
    """
    Instantiate verbatim official UMambaBot with the exact hyperparameters from
    bowang-lab/U-Mamba/umamba/nnunetv2/nets/UMambaBot_3d.py (get_umamba_bot_3d_from_plans),
    supporting both modern nnUNetv2 (network_arch_init_kwargs) and legacy Plans properties.
    """
    arch_kwargs = getattr(configuration_manager, "network_arch_init_kwargs", None)
    if arch_kwargs is not None:
        kernel_sizes = arch_kwargs["kernel_sizes"]
        strides = arch_kwargs["strides"]
        n_stages = arch_kwargs.get("n_stages", len(kernel_sizes))
        features_per_stage = list(arch_kwargs["features_per_stage"])
        n_conv_enc = list(
            arch_kwargs.get("n_conv_per_stage") or arch_kwargs.get("n_blocks_per_stage")
        )
        n_conv_dec = list(arch_kwargs["n_conv_per_stage_decoder"])
    else:
        kernel_sizes = configuration_manager.conv_kernel_sizes
        strides = configuration_manager.pool_op_kernel_sizes
        n_stages = len(kernel_sizes)
        features_per_stage = [
            min(
                configuration_manager.UNet_base_num_features * (2 ** i),
                configuration_manager.unet_max_num_features,
            )
            for i in range(n_stages)
        ]
        n_conv_enc = list(configuration_manager.n_conv_per_stage_encoder)
        n_conv_dec = list(configuration_manager.n_conv_per_stage_decoder)

    dim = len(kernel_sizes[0])
    conv_op = convert_dim_to_conv_op(dim)

    model = UMambaBot(
        input_channels=num_input_channels,
        n_stages=n_stages,
        features_per_stage=features_per_stage,
        conv_op=conv_op,
        kernel_sizes=kernel_sizes,
        strides=strides,
        n_conv_per_stage=n_conv_enc,
        num_classes=num_output_channels,
        n_conv_per_stage_decoder=n_conv_dec,
        conv_bias=True,
        norm_op=get_matching_instancenorm(conv_op),
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=deep_supervision,
    )
    model.apply(InitWeights_He(1e-2))
    return model
