import torch
import torch.nn as nn

from utils import create_conv_block, init_cnn_weights

from .model import ModelImplem


class VGG16(
    ModelImplem,
    pipeline_tag="image-classification",
    tags=["arxiv:1409.1556"],
):
    """VGG-16 architecture"""

    def __init__(self, in_channels: int = 3, num_classes: int = 10) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            # Conv-1
            *create_conv_block(
                in_channels=in_channels, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1
            ),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv-2
            *create_conv_block(
                in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1
            ),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv-3
            *create_conv_block(
                in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=256, out_channels=256, kernel_size=3, stride=1, padding=1
            ),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv-4
            *create_conv_block(
                in_channels=256, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Conv-5
            *create_conv_block(
                in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            *create_conv_block(
                in_channels=512, out_channels=512, kernel_size=3, stride=1, padding=1
            ),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        self.dense = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=512 * 7 * 7, out_features=4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=4096, out_features=4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(in_features=4096, out_features=num_classes),
        )
        self.apply(init_cnn_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(self.avgpool(self.forward_features(x)))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)
