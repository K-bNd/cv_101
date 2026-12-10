from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.drop import DropPath


def create_conv_block(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    stride: int,
    groups: int = 1,
    padding: Union[int, str] = 0,
    relu: bool = True,
    batch_norm: bool = True,
) -> list[nn.Module]:
    """Building block for Deep CNNs based on BatchNorm paper"""
    return [
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            groups=groups,
        ),
        nn.BatchNorm2d(out_channels) if batch_norm else nn.Identity(),
        nn.ReLU() if relu else nn.Identity(),
    ]


def init_cnn_weights(module: nn.Module) -> None:
    """He initialization for ReLU-based CNNs (He et al. 2015, arXiv:1502.01852).

    Designed for ``model.apply(init_cnn_weights)``:
    - Conv2d: Kaiming normal (``fan_out``, ``relu``) — matches torchvision ResNet
    - Linear: small normal (std 0.01), zero bias — classification head
    - BatchNorm2d / GroupNorm: weight 1, bias 0

    Args:
        module: a single module visited by ``nn.Module.apply``.
    """
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=0.01)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def zero_init_residual(model: nn.Module) -> None:
    """Zero the last BatchNorm gamma in every residual branch (arXiv:1812.01187).

    Each residual block then starts as an identity map, which stabilizes early
    training of deep ResNets. Call this *after* ``model.apply(init_cnn_weights)``
    (which resets every BN gamma to 1), never before.

    Args:
        model: the full model to scan for residual blocks.
    """
    for m in model.modules():
        if isinstance(m, (ResidualBlock, BottleneckBlock, GatherExpansionBlock)):
            for layer in reversed(m.conv):
                if isinstance(layer, nn.BatchNorm2d):
                    nn.init.zeros_(layer.weight)
                    break


# region ResNet


class ManualDownsamplingLayer(nn.Module):
    """Parameter-free downsampling"""

    def __init__(self, channels: int):
        super(ManualDownsamplingLayer, self).__init__()
        self.pad = channels // 4

    def forward(self, x: torch.Tensor):
        return F.pad(
            x[:, :, ::2, ::2], (0, 0, 0, 0, self.pad, self.pad), "constant", 0
        )


class ResidualBlock(nn.Module):
    """Residual learning block (ResNet-34) from the ResNet paper"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: Union[int, str] = 0,
        identity_shortcut: bool = False,
    ):
        super(ResidualBlock, self).__init__()
        if identity_shortcut:
            self.shortcut = (
                ManualDownsamplingLayer(out_channels)
                if in_channels != out_channels or stride != 1
                else nn.Identity()
            )
        else:
            if in_channels != out_channels or stride != 1:
                shortcut_layers: list[nn.Module] = []
                if stride != 1:
                    # tweak from 1812.01187
                    shortcut_layers.append(
                        nn.AvgPool2d(kernel_size=stride, stride=stride, ceil_mode=True)
                    )
                shortcut_layers.extend(
                    create_conv_block(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=1,
                        stride=1,
                        relu=False,
                    )
                )
                self.shortcut = nn.Sequential(*shortcut_layers)
            else:
                self.shortcut = nn.Identity()
        self.conv = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            *create_conv_block(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                relu=False,
            ),
        )

    def forward(self, x: torch.Tensor):
        return torch.nn.functional.relu(self.conv(x) + self.shortcut(x))


class BottleneckBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        reduce_dim: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        padding: Union[int, str] = 0,
    ):
        """Residual learning block (ResNet-50/101/152) from the ResNet paper
        - 1×1 convolution that reduces the channel dimension (serving as a "bottleneck")
        - 3×3 convolution that operates on this reduced channel space
        - 1×1 convolution that expands the channels back to a higher dimension
        """
        super(BottleneckBlock, self).__init__()
        if in_channels != out_channels or stride != 1:
            shortcut_layers: list[nn.Module] = []
            if stride != 1:
                # tweak from 1812.01187
                shortcut_layers.append(
                    nn.AvgPool2d(
                        kernel_size=stride, stride=stride, padding=0, ceil_mode=True
                    )
                )
            shortcut_layers.extend(
                create_conv_block(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    relu=False,
                )
            )
            self.shortcut = nn.Sequential(*shortcut_layers)
        else:
            self.shortcut = nn.Identity()
        self.conv = nn.Sequential(
            # reduce dimension from in_channels to desired_in_channels
            *create_conv_block(
                in_channels=in_channels,
                out_channels=reduce_dim,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            *create_conv_block(
                in_channels=reduce_dim,
                out_channels=reduce_dim,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            *create_conv_block(
                in_channels=reduce_dim,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                relu=False,
            ),
        )

    def forward(self, x: torch.Tensor):
        conv1 = self.conv(x)
        shortcut1 = self.shortcut(x)
        return torch.nn.functional.relu(conv1 + shortcut1)


# endregion

# region BiSeNetV2


class SegmentationHead(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scale_factor: int,
        hidden_channels: int = 128,
        num_classes: int = 3,
    ):
        super(SegmentationHead, self).__init__()
        self.upsample = nn.Upsample(
            scale_factor=scale_factor, mode="bilinear", align_corners=True
        )
        self.conv = nn.Sequential(
            *create_conv_block(
                in_channels, hidden_channels, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                hidden_channels,
                num_classes,
                kernel_size=1,
                stride=1,
                padding=0,
                batch_norm=False,
                relu=False,
            ),
        )

    def forward(self, x: torch.Tensor):
        x1 = self.conv(x)
        return self.upsample(x1)


class BilateralGuidedAggregation(nn.Module):
    def __init__(self, in_channels: int = 128):
        """Bilateral Guided Aggregation from the BiSeNetV2 paper"""
        super(BilateralGuidedAggregation, self).__init__()
        self.pool_1 = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        # going left to right on the Fig.6 from the paper
        self.conv_1 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=in_channels,
                relu=False,
            ),
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                relu=False,
                batch_norm=False,
            ),
        )
        self.conv_2 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                relu=False,
            ),
            self.pool_1,
        )
        self.conv_3 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                relu=False,
            ),
            nn.Upsample(scale_factor=4, align_corners=True, mode="bilinear"),
            nn.Sigmoid(),
        )
        self.conv_4 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=in_channels,
                relu=False,
            ),
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                relu=False,
                batch_norm=False,
            ),
            nn.Sigmoid(),
        )

    def forward(self, detail_branch_x: torch.Tensor, semantic_branch_x: torch.Tensor):
        """
        Detail branch shape: H/8 x W/8 x C
        Semantic branch shape: H/32 x W/32 x C
        """
        x1 = self.conv_1(detail_branch_x)
        x2 = self.conv_2(detail_branch_x)
        x3 = self.conv_3(semantic_branch_x)
        x4 = self.conv_4(semantic_branch_x)
        x5 = x1 * x3  # 𝐻 × 𝑊 × 𝐶
        x6 = x2 * x4  # 𝐻 / 4 × 𝑊 / 4 × 𝐶

        return x5 + nn.Upsample(scale_factor=4, align_corners=True, mode="bilinear")(x6)


class StemBlock(nn.Module):
    def __init__(self, out_channels):
        """Stem block from BiSeNetV2 paper"""
        super(StemBlock, self).__init__()
        self.conv_1 = nn.Sequential(
            *create_conv_block(
                in_channels=3,
                out_channels=out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.conv_2 = nn.Sequential(
            *create_conv_block(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
            ),
            *create_conv_block(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
        )
        self.conv_3 = nn.Sequential(
            *create_conv_block(
                in_channels=out_channels * 2,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
        )

    def forward(self, image: torch.Tensor):
        x = self.conv_1(image)
        x1 = self.pool(x)
        x2 = self.conv_2(x)
        x3 = torch.concat([x1, x2], dim=1)
        return self.conv_3(x3)


class ContextEmbeddingBlock(nn.Module):
    def __init__(self, in_channels: int):
        super(ContextEmbeddingBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv_1 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=1,
                stride=1,
                padding=0,
            )
        )
        self.conv_2 = nn.Sequential(
            *create_conv_block(
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
            )
        )

    def forward(self, x: torch.Tensor):
        x1 = self.bn(self.pool(x))
        x2 = self.conv_1(x1)
        x3 = self.conv_2(x + x2)
        return x3


class GatherExpansionBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        expansion_size: int = 6,
    ):
        """Gather-and-Expansion Layer from the BiSeNet V2 paper"""
        super(GatherExpansionBlock, self).__init__()
        self.shortcut = (
            nn.Sequential(
                *create_conv_block(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    relu=False,
                ),
                *create_conv_block(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    relu=False,
                ),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.conv = nn.Identity()
        if in_channels == out_channels:
            # GE block from Fig.5 (b)
            self.conv = nn.Sequential(
                *create_conv_block(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                *create_conv_block(
                    in_channels=out_channels,
                    out_channels=expansion_size * out_channels,
                    kernel_size=3,
                    groups=out_channels,
                    stride=1,
                    padding=1,
                    relu=False,
                ),
                *create_conv_block(
                    in_channels=expansion_size * out_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    relu=False,
                ),
            )
        else:
            # GE block from Fig.5 (c)
            self.conv = nn.Sequential(
                *create_conv_block(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                ),
                *create_conv_block(
                    in_channels=in_channels,
                    out_channels=expansion_size * in_channels,
                    kernel_size=3,
                    groups=in_channels,
                    stride=stride,
                    padding=1,
                    relu=False,
                ),
                *create_conv_block(
                    in_channels=expansion_size * in_channels,
                    out_channels=expansion_size * in_channels,
                    kernel_size=3,
                    groups=in_channels,
                    stride=1,
                    padding=1,
                    relu=False,
                ),
                *create_conv_block(
                    in_channels=expansion_size * in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    relu=False,
                ),
            )

    def forward(self, x: torch.Tensor):
        out = self.conv(x)
        return nn.ReLU()(out + self.shortcut(x))


# endregion

# region ConvNeXt

class ConvNeXtBlock(nn.Module):
    """Inverted bottleneck block from ConvNeXt (arXiv:2201.03545).

    Architecture (channel-last for norm/MLP):
        DWConv(7×7, groups=C) → LayerNorm(C) → Linear(C→4C) → GELU → Linear(4C→C)
        → layer_scale → drop_path → +x
    """

    def __init__(self, dim: int, drop_path_rate: float = 0.0):
        super(ConvNeXtBlock, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(normalized_shape=[dim])
        # pwconv1/pwconv2 are the pointwise (1x1) convs. Following the original ConvNeXt implementation, they are nn.Linear rather than nn.Conv2d(1x1)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.layer_scale = nn.Parameter(torch.ones(dim) * 1e-6)
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N,C,H,W) → (N,H,W,C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.layer_scale * x
        x = x.permute(0, 3, 1, 2)  # (N,H,W,C) → (N,C,H,W)
        return self.drop_path(x) + residual


class ConvNeXtDownsample(nn.Module):
    """Spatial downsampling between ConvNeXt stages.

    LayerNorm (channel-last) → Conv2d(k=2, s=2) halves spatial dims and projects channels.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(ConvNeXtDownsample, self).__init__()
        self.norm = nn.LayerNorm(normalized_shape=[in_channels])
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)  # (N,C,H,W) → (N,H,W,C)
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2)  # (N,H,W,C) → (N,C,H,W)
        return self.conv(x)
