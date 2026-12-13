from typing import Literal

import lightning as L
import torch

from datamodules import (
    CIFAR10DataModule,
    ImageNetDataModule,
    ImagenetteDataModule,
    MNISTDataModule,
    NuImagesDataModule,
    OxfordIITDataModule,
    VOCSegmentationDataModule,
)
from models import (
    VGG16,
    BiSeNetV2,
    LeNet,
    ModelImplem,
    ResNet34,
    ResNet50,
    SegNet,
    ConvNeXt,
    cifar_resnet20,
    cifar_resnet32,
    cifar_resnet44,
    cifar_resnet56,
    cifar_resnet110,
    vit5_base,
    vit5_large,
    vit5_small,
    vit5_xlarge,
)
from models.cifar_resnet import cifar_resnet1202
from task import BasicClassification, BasicSegmentation, BiSeNetV2Segmentation

if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability()[0]
    if capability >= 9:  # Hopper / Blackwell — BF16 Tensor Cores
        torch.set_float32_matmul_precision("medium")
    elif capability >= 8:  # Ampere — TF32 Tensor Cores
        torch.set_float32_matmul_precision("high")
    # else: Pascal/Volta/Turing — no TF32, keep default "highest"
from argparse import ArgumentParser

from lightning.pytorch.callbacks import (
    Callback,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from lightning.pytorch.loggers import WandbLogger
from yaml import FullLoader, load

from configs import (
    BiSeNetV2TrainConfig,
    ImageNetTrainConfig,
    TrainConfig,
    ViTTrainConfig,
)
from utils.model_card import create_model_card


def pick_dataset(
    dataset: str, config: TrainConfig | ImageNetTrainConfig | BiSeNetV2TrainConfig
) -> tuple[
    L.LightningDataModule,
    Literal["image-classification", "image-segmentation", "object-detection"],
]:
    """Init datamodule based on the dataset name
    Args:
        dataset (str): The name of the dataset
        config (TrainConfig): config info
    Returns:
        datamodule (L.LightningDataModule): The datamodule
        task_type (Literal["image-classification", "image-segmentation", "object-detection"]): The HF pipeline tag
    """
    task_type = "image-classification"
    match dataset:
        case "cifar10":
            datamodule = CIFAR10DataModule(config)
        case "imagenette":
            datamodule = ImagenetteDataModule(config)
        case "mnist":
            datamodule = MNISTDataModule(config)
        case "oxford":
            datamodule = OxfordIITDataModule(config)
            task_type = "image-segmentation"
        case "imagenet":
            datamodule = ImageNetDataModule(config)
        case "voc_seg":
            datamodule = VOCSegmentationDataModule(config=config)
            task_type = "image-segmentation"
        case "nuimages_sem_seg":
            datamodule = NuImagesDataModule(config, task="semantic_segmentation")
            task_type = "image-segmentation"
        case "nuimages_ins_seg":
            datamodule = NuImagesDataModule(config, task="instance_segmentation")
            task_type = "image-segmentation"
        case "nuimages_obj_det":
            datamodule = NuImagesDataModule(config, task="object_detection")
            task_type = "object-detection"
        case _:
            raise NotImplementedError(
                "The chosen dataset is invalid, please choose from the following: cifar10, imagenette, mnist, oxford"
            )

    return datamodule, task_type


def pick_model(model: str, in_channels: int, num_classes: int, image_size: int = 224) -> ModelImplem:
    """Init model based on the model name"""
    match model:
        case "lenet":
            return LeNet(in_channels, num_classes)
        case "vgg16":
            return VGG16(num_classes=num_classes)
        case "segnet":
            return SegNet(in_channels, num_classes)
        case "bisenetv2":
            return BiSeNetV2(in_channels, num_classes)
        case "resnet34":
            return ResNet34(in_channels, num_classes)
        case "resnet50":
            return ResNet50(in_channels, num_classes)
        case "cifar_resnet_20":
            return cifar_resnet20(in_channels, num_classes)
        case "cifar_resnet_32":
            return cifar_resnet32(in_channels, num_classes)
        case "cifar_resnet_44":
            return cifar_resnet44(in_channels, num_classes)
        case "cifar_resnet_56":
            return cifar_resnet56(in_channels, num_classes)
        case "cifar_resnet_110":
            return cifar_resnet110(in_channels, num_classes)
        case "cifar_resnet_1202":
            return cifar_resnet1202(in_channels, num_classes)
        case "convnext":
            return ConvNeXt(in_channels, num_classes)
        case "vit5_small":
            return vit5_small(img_size=image_size, in_chans=in_channels, num_classes=num_classes)
        case "vit5_base":
            return vit5_base(img_size=image_size, in_chans=in_channels, num_classes=num_classes)
        case "vit5_large":
            return vit5_large(img_size=image_size, in_chans=in_channels, num_classes=num_classes)
        case "vit5_xlarge":
            return vit5_xlarge(img_size=image_size, in_chans=in_channels, num_classes=num_classes)
        case _:
            raise NotImplementedError(
                "The chosen model is invalid, please choose from the following: lenet, basic_nn, vgg16, segnet, resnet34, resnet50, cifar_resnet_{20, 32, 44, 56, 110, 1202}"
            )


def get_config(
    model: str, dataset: str
) -> ImageNetTrainConfig | TrainConfig | BiSeNetV2TrainConfig | ViTTrainConfig:
    config_class = None
    match [dataset, model]:
        case ["imagenet", _]:
            config_class = ImageNetTrainConfig
        case [_, "bisenetv2"]:
            config_class = BiSeNetV2TrainConfig
        case [_, m] if m.startswith("vit"):
            config_class = ViTTrainConfig
        case _:
            config_class = TrainConfig
    with open(f"configs/{dataset}.yaml", "r") as f:
        return config_class(**load(f, Loader=FullLoader))


if __name__ == "__main__":
    parser = ArgumentParser()

    # Trainer arguments
    parser.add_argument("--dataset", type=str, default="imagenet")
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--upload_model", action="store_true")
    parser.add_argument("--hf_username", type=str, default="kevin-nd")

    # Parse the user inputs and defaults (returns a argparse.Namespace)
    args = parser.parse_args()
    config = get_config(args.model, args.dataset)
    datamodule, task_type = pick_dataset(args.dataset, config)
    model = pick_model(args.model, config.in_channels, config.num_classes, config.image_size)
    task = None
    match [task_type, args.model]:
        case ["image-classification", _]:
            task = BasicClassification(config)
        case ["image-segmentation", "bisenetv2"]:
            task = BiSeNetV2Segmentation(config)
        case ["image-segmentation", _]:
            task = BasicSegmentation(config)
        case _:
            raise NotImplementedError()

    task.select_model(model)
    config_dict = config.model_dump()
    config_dict["model_name"] = args.model
    wandb_logger = WandbLogger(project=args.dataset.capitalize())
    wandb_logger.experiment.config.update(config_dict)
    wandb_logger.watch(model)
    # wandb_logger.watch(task)
    match task_type:
        case "image-classification":
            ckpt_filename = "{epoch}-val_loss{val/loss:.2f}-val_top5{val/top5:.2f}"
        case "image-segmentation":
            ckpt_filename = "{epoch}-val_loss{val/loss:.2f}-val_iou{val/iou:.2f}"
        case _:
            ckpt_filename = "{epoch}-val_loss{val/loss:.2f}"
    checkpoint_callback = ModelCheckpoint(
        filename=ckpt_filename,
        monitor="val/loss",
        mode="min",
        save_top_k=5,
    )
    callbacks: list[Callback] = [
        LearningRateMonitor("epoch"),
        checkpoint_callback,
    ]
    if config.early_stopping:
        callbacks.append(
            EarlyStopping("val/loss", patience=config.early_stopping_patience)
        )

    trainer = L.Trainer(
        max_epochs=config.epochs,
        logger=wandb_logger,
        callbacks=callbacks,
        gradient_clip_val=config.gradient_clip_val,
    )
    trainer.fit(model=task, datamodule=datamodule)
    trainer.test(
        task,
        datamodule=datamodule,
        ckpt_path="best" if checkpoint_callback.best_model_path else None,
    )

    if args.upload_model:
        repo_id = f"{args.hf_username}/{args.model}_{args.dataset}"
        test_metrics = {
            k: v.item()
            for k, v in trainer.callback_metrics.items()
            if k.startswith("test/")
        }
        wandb_url = wandb_logger.experiment.url if wandb_logger.experiment else None
        card = create_model_card(
            args.model, args.dataset, task_type, config, test_metrics, wandb_url
        )  # task_type is already the HF pipeline tag
        task.model.push_to_hub(repo_id)
        card.push_to_hub(repo_id)
