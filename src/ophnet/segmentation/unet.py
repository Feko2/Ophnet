"""U-Net segmenter with pretrained encoder (segmentation-models-pytorch)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ophnet.datasets.base import MaskLabels
from ophnet.segmentation.base import BaseSegmenter, SegmentationResult
from ophnet.segmentation.postprocess import postprocess_masks


class UNetSegmenter(BaseSegmenter):
    def __init__(
        self,
        encoder: str = "resnet34",
        encoder_weights: str | None = "imagenet",
        in_channels: int = 3,
        classes: int = 3,
        device: str = "cpu",
        image_size: int = 512,
    ) -> None:
        import segmentation_models_pytorch as smp

        self.device = device
        self.image_size = image_size
        self.classes = classes
        self.model = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
        self.model.to(device)
        self.model.eval()

    def load_weights(self, checkpoint_path: str) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            return
        state = torch.load(path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            self.model.load_state_dict(state["model_state_dict"])
        else:
            self.model.load_state_dict(state)

    @torch.no_grad()
    def predict(self, image_rgb: np.ndarray) -> SegmentationResult:
        tensor = self.preprocess_tensor(image_rgb, self.image_size)
        tensor = tensor.unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()
        label_map = probs.argmax(axis=0).astype(np.int64)

        disc_mask, cup_mask, label_map = postprocess_masks(label_map, probs)
        seg_conf = float(np.mean([probs[1].max(), probs[2].max()]))

        return SegmentationResult(
            label_map=label_map,
            disc_mask=disc_mask,
            cup_mask=cup_mask,
            logits=probs,
            confidence=seg_conf,
        )

    def forward_train(self, batch: torch.Tensor) -> torch.Tensor:
        return self.model(batch)
