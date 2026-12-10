from collections import defaultdict
import os.path as osp
from typing import Literal, Optional, Callable
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import VisionDataset
import lightning as L
from torchvision.datasets.utils import verify_str_arg
from torchvision import tv_tensors
from PIL import Image
from nuimages import NuImages
from configs.config_models import TrainConfig


def detection_collate_fn(batch):
    return tuple(zip(*batch))


class NuImagesDataset(VisionDataset):
    def __init__(
        self,
        data_dir: str,
        version: str,
        task: Literal[
            "semantic_segmentation", "instance_segmentation", "object_detection"
        ],
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(
            data_dir, transform=transform, target_transform=target_transform
        )
        self.task_type = verify_str_arg(
            task,
            "task",
            ["semantic_segmentation", "instance_segmentation", "object_detection"],
        )
        self.version = verify_str_arg(
            version, "version", ["v1.0-train", "v1.0-val", "v1.0-test"]
        )
        self.nuim = NuImages(dataroot=data_dir, version=version, lazy=True)
        self.cat_token_to_id = {
            cat["token"]: idx for idx, cat in enumerate(self.nuim.category)
        }
        self.object_anns_by_sd: dict[str, list[dict]] = defaultdict(list)
        if self.task_type == "object_detection":
            for ann in self.nuim.object_ann:
                self.object_anns_by_sd[ann["sample_data_token"]].append(ann)

    def __len__(self):
        return len(self.nuim.sample)

    def __getitem__(self, index):
        sample = self.nuim.sample[index]
        key_camera_token = sample["key_camera_token"]
        sample_data = self.nuim.get("sample_data", key_camera_token)
        # making sure we load a keyframe
        self.nuim.check_sweeps(sample_data["filename"])
        im_path = osp.join(self.nuim.dataroot, sample_data["filename"])
        image = tv_tensors.Image(Image.open(im_path).convert("RGB"))
        h, w = image.shape[-2:]

        if self.transform is not None:
            image = self.transform(image)

        match self.task_type:
            case "semantic_segmentation":
                semantic_mask, _ = self.nuim.get_segmentation(key_camera_token)
                label = tv_tensors.Mask(semantic_mask)
            case "instance_segmentation":
                _, instance_mask = self.nuim.get_segmentation(key_camera_token)
                label = tv_tensors.Mask(instance_mask)
            case "object_detection":
                object_anns = self.object_anns_by_sd.get(key_camera_token, [])
                if object_anns:
                    bboxes = torch.tensor(
                        [obj["bbox"] for obj in object_anns], dtype=torch.float32
                    )
                    labels = torch.tensor(
                        [
                            self.cat_token_to_id[obj["category_token"]]
                            for obj in object_anns
                        ],
                        dtype=torch.long,
                    )
                else:
                    bboxes = torch.zeros((0, 4), dtype=torch.float32)
                    labels = torch.zeros((0,), dtype=torch.long)
                label = {
                    "boxes": tv_tensors.BoundingBoxes(
                        bboxes,
                        format=tv_tensors.BoundingBoxFormat.XYXY,
                        canvas_size=(h, w),
                    ),
                    "labels": labels,
                }

        if self.target_transform is not None:
            label = self.target_transform(label)

        return image, label


class NuImagesDataModule(L.LightningDataModule):
    def __init__(
        self,
        config: TrainConfig,
        task: Literal[
            "semantic_segmentation", "instance_segmentation", "object_detection"
        ],
        data_dir: str = "datasets/nuimages",
    ):
        super().__init__()
        # Define transforms
        self.config = config
        self.data_dir = data_dir
        self.task: Literal[
            "semantic_segmentation", "instance_segmentation", "object_detection"
        ] = task

        self.train_transform = None
        self.test_transform = None
        self.val_transform = None

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str | None = None) -> None:
        if stage == "fit" or stage is None:
            self.train_dataset = NuImagesDataset(
                self.data_dir,
                version="v1.0-train",
                task=self.task,
                transform=self.train_transform,
            )
            self.val_dataset = NuImagesDataset(
                self.data_dir,
                version="v1.0-val",
                task=self.task,
                transform=self.val_transform,
            )
        if stage == "test" or stage is None:
            self.test_dataset = NuImagesDataset(
                self.data_dir,
                version="v1.0-test",
                task=self.task,
                transform=self.test_transform,
            )

    def _collate_fn(self):
        return detection_collate_fn if self.task == "object_detection" else None

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=self._collate_fn(),
            num_workers=self.config.num_workers,
            pin_memory=True,  # Usually good for GPU training
            persistent_workers=self.config.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            collate_fn=self._collate_fn(),
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.batch_size,
            collate_fn=self._collate_fn(),
            num_workers=self.config.num_workers,
            pin_memory=True,
            persistent_workers=self.config.num_workers > 0,
        )
