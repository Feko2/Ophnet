"""Training loop for OD/OC segmentation."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from ophnet.config import PROJECT_ROOT, get_device, load_config, resolve_path
from ophnet.datasets import DrishtiGSDataset, RefugeDataset, get_train_transforms, get_val_transforms
from ophnet.training.losses import DiceBCELoss, dice_coefficient
from ophnet.training.schedulers import build_scheduler
from ophnet.segmentation.unet import UNetSegmenter


class Trainer:
    def __init__(self, cfg: DictConfig | None = None) -> None:
        self.cfg = cfg or load_config()
        self.device = get_device(self.cfg)
        train_cfg = self.cfg.training
        seg_cfg = self.cfg.segmentation
        prep = self.cfg.preprocessing

        self.segmenter = UNetSegmenter(
            encoder=str(seg_cfg.encoder),
            encoder_weights=str(seg_cfg.encoder_weights) if seg_cfg.encoder_weights else None,
            classes=int(seg_cfg.classes),
            device=self.device,
            image_size=int(prep.image_size),
        )
        self.model = self.segmenter.model
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(train_cfg.learning_rate),
            weight_decay=float(train_cfg.weight_decay),
        )
        self.criterion = DiceBCELoss(
            dice_weight=float(train_cfg.dice_weight),
            bce_weight=float(train_cfg.bce_weight),
        )
        self.epochs = int(train_cfg.epochs)
        self.scheduler = build_scheduler(self.optimizer, self.epochs)
        self.ckpt_dir = resolve_path(self.cfg, "paths.checkpoints_dir")
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def build_loaders(self) -> tuple[DataLoader, DataLoader | None]:
        prep = self.cfg.preprocessing
        refuge_root = resolve_path(self.cfg, "paths.refuge_dir")
        drishti_root = resolve_path(self.cfg, "paths.drishti_dir")

        train_ds = RefugeDataset(
            refuge_root,
            split="train",
            transform=get_train_transforms(int(prep.image_size)),
        )
        val_ds = RefugeDataset(
            refuge_root,
            split="validation",
            transform=get_val_transforms(int(prep.image_size)),
        )

        if len(val_ds) == 0:
            val_ds = DrishtiGSDataset(
                drishti_root,
                split="val",
                transform=get_val_transforms(int(prep.image_size)),
            )

        train_cfg = self.cfg.training
        train_loader = DataLoader(
            train_ds,
            batch_size=int(train_cfg.batch_size),
            shuffle=True,
            num_workers=int(train_cfg.num_workers),
            pin_memory=self.device == "cuda",
        )
        val_loader = None
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=int(train_cfg.batch_size),
                shuffle=False,
                num_workers=int(train_cfg.num_workers),
            )
        return train_loader, val_loader

    def train(self) -> Path:
        train_loader, val_loader = self.build_loaders()
        if len(train_loader.dataset) == 0:
            raise RuntimeError(
                "No training samples found. Place REFUGE under data/external/refuge/"
            )

        best_dice = 0.0
        ckpt_name = str(self.cfg.training.checkpoint_name)

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{self.epochs}"):
                images = batch["image"].to(self.device)
                masks = batch["mask"].to(self.device)
                self.optimizer.zero_grad()
                logits = self.model(images)
                loss = self.criterion(logits, masks)
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            self.scheduler.step()
            avg_loss = train_loss / max(1, len(train_loader))

            val_dice = 0.0
            if val_loader:
                val_dice = self._validate(val_loader)

            print(f"Epoch {epoch}: loss={avg_loss:.4f} val_dice={val_dice:.4f}")

            if val_dice >= best_dice or val_loader is None:
                if val_loader is None or val_dice >= best_dice:
                    best_dice = max(best_dice, val_dice)
                    self._save_checkpoint(ckpt_name, epoch, best_dice)

        return self.ckpt_dir / ckpt_name

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> float:
        self.model.eval()
        total_dice = 0.0
        n = 0
        for batch in val_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)
            logits = self.model(images)
            total_dice += dice_coefficient(logits, masks).item()
            n += 1
        self.model.train()
        return total_dice / max(1, n)

    def _save_checkpoint(self, name: str, epoch: int, dice: float) -> None:
        path = self.ckpt_dir / name
        torch.save(
            {
                "epoch": epoch,
                "val_dice": dice,
                "model_state_dict": self.model.state_dict(),
                "config": OmegaConf.to_container(self.cfg, resolve=True),
            },
            path,
        )
        print(f"Saved checkpoint: {path}")
