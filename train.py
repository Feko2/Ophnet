#!/usr/bin/env python3
"""Train OD/OC segmentation model."""

from __future__ import annotations

import typer

from ophnet.config import load_config
from ophnet.training.trainer import Trainer

app = typer.Typer(help="OphNet training CLI")


@app.command()
def train(
    config: str = "config/default.yaml",
) -> None:
    """Train U-Net on REFUGE (validate on REFUGE val or Drishti-GS)."""
    cfg = load_config(config)
    trainer = Trainer(cfg)
    ckpt = trainer.train()
    typer.echo(f"Training complete. Checkpoint: {ckpt}")


if __name__ == "__main__":
    app()
