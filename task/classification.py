import warnings
from typing import Callable, Optional

import lightning as L
import torch.nn.functional as F
from timm.optim import create_optimizer_v2
from torch import nn, optim
from torchmetrics import Accuracy
from torchvision.transforms import v2

from configs.config_models import ImageNetTrainConfig, TrainConfig
from models import ModelImplem


class BasicClassification(L.LightningModule):
    """Basic Multiclass Classification framework\n
    We assume labels of shape (C)
    """

    def __init__(self, config: TrainConfig):
        super().__init__()
        self.config = config
        self.softmax = nn.Softmax(dim=1)
        top_k = min(5, config.num_classes)
        self.train_acc = Accuracy(task="multiclass", num_classes=config.num_classes)
        self.val_acc = Accuracy(task="multiclass", num_classes=config.num_classes)
        self.test_acc = Accuracy(task="multiclass", num_classes=config.num_classes)
        self.train_top5 = Accuracy(
            task="multiclass", num_classes=config.num_classes, top_k=top_k
        )
        self.val_top5 = Accuracy(
            task="multiclass", num_classes=config.num_classes, top_k=top_k
        )
        self.test_top5 = Accuracy(
            task="multiclass", num_classes=config.num_classes, top_k=top_k
        )
        self.preprocessing = None
        self.train_loss_fn = (
            nn.BCEWithLogitsLoss()
            if config.use_bce
            else nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
        )
        self.eval_loss_fn = nn.CrossEntropyLoss()

        batch_transforms = []
        if isinstance(config, ImageNetTrainConfig) and config.mixup_alpha > 0:
            batch_transforms.append(
                v2.MixUp(alpha=config.mixup_alpha, num_classes=config.num_classes)
            )
        if isinstance(config, ImageNetTrainConfig) and config.cutmix_alpha > 0:
            batch_transforms.append(
                v2.CutMix(alpha=config.cutmix_alpha, num_classes=config.num_classes)
            )
        self.mixup_cutmix = (
            v2.RandomChoice(batch_transforms) if batch_transforms else None
        )

    def select_model(
        self, model: ModelImplem, preprocessing: Optional[Callable] = None
    ):
        self.model = model
        self.model.train(True)
        self.preprocessing = preprocessing

    def forward(self, x):
        x = self.preprocessing(x) if self.preprocessing else x
        return self.model(x)

    def training_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            x = batch["x"]
            y = batch["y"]
        else:
            x, y = batch
        x = self.preprocessing(x) if self.preprocessing else x
        if self.mixup_cutmix is not None:
            x, y = self.mixup_cutmix(x, y)
        logits = self.model(x)
        hard_y = y.argmax(dim=1) if y.is_floating_point() else y
        if self.config.use_bce:
            target = (
                y.to(dtype=logits.dtype)
                if y.is_floating_point()
                else F.one_hot(y, num_classes=self.config.num_classes).to(
                    dtype=logits.dtype
                )
            )
            if self.config.label_smoothing > 0:
                target = (
                    target * (1.0 - self.config.label_smoothing)
                    + self.config.label_smoothing / self.config.num_classes
                )
        else:
            target = y
        loss = self.train_loss_fn(input=logits, target=target)
        preds = self.softmax(logits)
        self.train_acc.update(preds, hard_y)
        self.train_top5.update(preds, hard_y)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/top5", self.train_top5, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            x = batch["x"]
            y = batch["y"]
        else:
            x, y = batch
        x = self.preprocessing(x) if self.preprocessing else x
        logits = self.model(x)
        loss = self.eval_loss_fn(input=logits, target=y)
        preds = self.softmax(logits)
        self.test_acc.update(preds, y)
        self.test_top5.update(preds, y)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/top5", self.test_top5, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            x = batch["x"]
            y = batch["y"]
        else:
            x, y = batch
        x = self.preprocessing(x) if self.preprocessing else x
        logits = self.model(x)
        loss = self.eval_loss_fn(input=logits, target=y)
        preds = self.softmax(logits)
        self.val_acc.update(preds, y)
        self.val_top5.update(preds, y)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/top5", self.val_top5, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        start_lr = (
            self.config.base_lr * self.config.batch_size / self.config.base_batch_size
            if self.config.linear_scaling_lr
            else self.config.start_lr
        )
        if "lamb" in self.config.optimizer.lower():
            if self.config.batch_size < 2048:
                warnings.warn(
                    f"LAMB is designed for large-batch training (≥2048). "
                    f"Current batch_size={self.config.batch_size}.",
                    UserWarning,
                )

        optimizer = create_optimizer_v2(
            self.model,
            opt=self.config.optimizer,
            lr=start_lr,
            **self.config.optimizer_params,
        )
        warmup_epochs = min(int(self.config.epochs * 0.1), 5)
        main_epochs = max(self.config.epochs - warmup_epochs, 1)

        match self.config.lr_scheduler:
            case "cosine":
                params = {"T_max": main_epochs, **self.config.lr_scheduler_params}
                main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer=optimizer, **params
                )
            case "step":
                params = {
                    "step_size": max(main_epochs // 3, 1),
                    **self.config.lr_scheduler_params,
                }
                main_scheduler = optim.lr_scheduler.StepLR(
                    optimizer=optimizer, **params
                )
            case "plateau":
                main_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer=optimizer, **self.config.lr_scheduler_params
                )

        if warmup_epochs > 0 and self.config.lr_scheduler != "plateau":
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer=optimizer,
                start_factor=1 / warmup_epochs,
                total_iters=warmup_epochs,
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer=optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = main_scheduler

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
            },
        }
