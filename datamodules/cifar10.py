import lightning as L
from torch.utils.data import Subset, random_split, DataLoader
import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms import v2

from configs.config_models import TrainConfig

CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD = [0.247, 0.243, 0.261]


class CIFAR10DataModule(L.LightningDataModule):
    def __init__(self, config: TrainConfig, data_dir: str = "datasets/cifar10"):
        super().__init__()
        self.data_dir = data_dir
        self.config = config
        self.train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.RandomCrop(config.image_size, padding=4),
                v2.RandomHorizontalFlip(),
                v2.TrivialAugmentWide() if config.trivial_augment else v2.Identity(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=CIFAR10_MEAN, std=CIFAR10_STD
                ),
                v2.RandomErasing(p=config.random_erasing)
                if config.random_erasing > 0
                else v2.Identity(),
            ])

        self.test_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize(config.image_size),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(
                    mean=CIFAR10_MEAN, std=CIFAR10_STD
                ),
            ])

    def prepare_data(self):
        # download
        CIFAR10(self.data_dir, train=True, download=True)
        CIFAR10(self.data_dir, train=False, download=True)

    def setup(self, stage: str):
        # Assign train/val datasets for use in dataloaders
        if stage == "fit":
            cifar10_train_full = CIFAR10(
                self.data_dir, train=True, download=False, transform=self.train_transform
            )
            cifar10_val_full = CIFAR10(
                self.data_dir, train=True, download=False, transform=self.test_transform
            )
            train_subset, val_subset = random_split(
                range(len(cifar10_train_full)),
                [0.9, 0.1],
                generator=torch.Generator().manual_seed(42),
            )
            self.train_dataset = Subset(cifar10_train_full, train_subset.indices)
            self.val_dataset = Subset(cifar10_val_full, val_subset.indices)

        # Assign test dataset for use in dataloader(s)
        if stage == "test":
            self.test_dataset = CIFAR10(
                self.data_dir, train=False, download=False, transform=self.test_transform)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.config.num_workers,
            pin_memory=True,  # Usually good for GPU training
            persistent_workers=self.config.num_workers > 0,  # Avoid worker restart overhead
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )
