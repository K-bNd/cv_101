from typing import Callable, Literal, Optional

import lightning as L
import torch
from timm.optim import create_optimizer_v2
from torch import nn, optim
from torchmetrics import Accuracy
from torchmetrics.classification import MulticlassJaccardIndex

from configs.config_models import BiSeNetV2TrainConfig, TrainConfig
from models import ModelImplem


class BasicSegmentation(L.LightningModule):
    """Basic Semantic Segmentation framework\n
    Expected shapes:
        labels: (N, H, W)
        preds: (N, C, H, W) with raw class logits
    with:
        N: batch_size
        C: number of classes
        H: height
        W: width
    """

    def __init__(
        self,
        config: TrainConfig,
        input_format: Literal["one-hot", "index"] = "index",
    ):
        super().__init__()
        self.postprocessing = None
        self.config = config
        self.train_iou = MulticlassJaccardIndex(
            num_classes=config.num_classes, ignore_index=config.ignore_index
        )
        self.val_iou = MulticlassJaccardIndex(
            num_classes=config.num_classes, ignore_index=config.ignore_index
        )
        self.test_iou = MulticlassJaccardIndex(
            num_classes=config.num_classes, ignore_index=config.ignore_index
        )
        self.train_acc = Accuracy(
            task="multiclass",
            num_classes=config.num_classes,
            ignore_index=config.ignore_index,
        )
        self.val_acc = Accuracy(
            task="multiclass",
            num_classes=config.num_classes,
            ignore_index=config.ignore_index,
        )
        self.test_acc = Accuracy(
            task="multiclass",
            num_classes=config.num_classes,
            ignore_index=config.ignore_index,
        )
        # 255 is for ambiguous labels in VOC
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=config.ignore_index)

    def select_model(
        self, model: ModelImplem, postprocessing: Optional[Callable] = None
    ):
        self.model = model
        self.postprocessing = postprocessing

    def forward(self, x, inference=True):
        logits = self.model(x, inference)
        preds = self.postprocessing(logits) if self.postprocessing else logits
        return preds

    def training_step(self, batch, batch_idx):
        x, y = batch
        preds = self(x, inference=False)
        loss = self.loss_fn(preds, y)
        pred_labels = torch.argmax(preds, dim=1)
        self.train_acc.update(pred_labels, y)
        self.train_iou.update(pred_labels, y)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/iou", self.train_iou, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        preds = self(x, inference=True)
        loss = self.loss_fn(preds, y)
        pred_labels = torch.argmax(preds, dim=1)
        self.test_acc.update(pred_labels, y)
        self.test_iou.update(pred_labels, y)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/iou", self.test_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        preds = self(x, inference=True)
        loss = self.loss_fn(preds, y)
        pred_labels = torch.argmax(preds, dim=1)
        self.val_acc.update(pred_labels, y)
        self.val_iou.update(pred_labels, y)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def predict_step(self, batch):
        return self(batch)

    def configure_optimizers(self):
        start_lr = (
            self.config.base_lr * self.config.batch_size / self.config.base_batch_size
            if self.config.linear_scaling_lr
            else self.config.start_lr
        )
        optimizer = create_optimizer_v2(
            self.model,
            opt=self.config.optimizer,
            lr=start_lr,
            **self.config.optimizer_params,
        )
        match self.config.lr_scheduler:
            case "plateau":
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer=optimizer, **self.config.lr_scheduler_params
                )
            case "cosine":
                params = {"T_max": self.config.epochs, **self.config.lr_scheduler_params}
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, **params
                )
            case "step":
                params = {
                    "step_size": max(self.config.epochs // 3, 1),
                    **self.config.lr_scheduler_params,
                }
                scheduler = optim.lr_scheduler.StepLR(
                    optimizer, **params
                )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",
            },
        }


class BiSeNetV2Segmentation(BasicSegmentation):
    def __init__(
        self,
        config: BiSeNetV2TrainConfig,
        input_format: Literal["one-hot", "index"] = "index",
    ):
        super(BiSeNetV2Segmentation, self).__init__(config, input_format)
        self.config = config

    def forward(self, x, inference=True):
        logits, seg_heads = self.model(x, inference)
        preds = self.postprocessing(logits) if self.postprocessing else logits
        return preds, seg_heads

    def training_step(self, batch, batch_idx):
        x, y = batch
        preds, seg_heads = self(x, inference=False)
        loss = self.loss_fn(preds, y)
        aux_loss = 0.0
        for seg_head in seg_heads:
            seg_head_preds = (
                self.postprocessing(seg_head) if self.postprocessing else seg_head
            )
            aux_loss += self.loss_fn(seg_head_preds, y)
        loss += self.config.seg_heads_loss_weight * aux_loss
        pred_labels = torch.argmax(preds, dim=1)
        self.train_acc.update(pred_labels, y)
        self.train_iou.update(pred_labels, y)
        self.log("train/loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/acc", self.train_acc, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/iou", self.train_iou, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        x, y = batch
        preds, _ = self(x, inference=True)
        loss = self.loss_fn(preds, y)
        pred_labels = torch.argmax(preds, dim=1)
        self.test_acc.update(pred_labels, y)
        self.test_iou.update(pred_labels, y)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/acc", self.test_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/iou", self.test_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        preds, _ = self(x, inference=True)
        loss = self.loss_fn(preds, y)
        pred_labels = torch.argmax(preds, dim=1)
        self.val_acc.update(pred_labels, y)
        self.val_iou.update(pred_labels, y)
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/acc", self.val_acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)
        return loss
