#!/usr/bin/env python3
"""OphNet CLI entry point."""

from __future__ import annotations

from pathlib import Path

import typer

from ophnet.config import load_config
from ophnet.pipeline.inference import OphNetPipeline

app = typer.Typer(help="OphNet fundus analysis pipeline")


@app.command("infer")
def infer(
    image: Path = typer.Argument(..., help="Path to fundus image"),
    output: Path = typer.Option("results", "--output", "-o", help="Output directory"),
    config: str = typer.Option("config/default.yaml", "--config", "-c"),
) -> None:
    """Run full pipeline on a single image."""
    cfg = load_config(config)
    pipeline = OphNetPipeline(cfg)
    result = pipeline.run(image, output_dir=output)
    r = result.report
    typer.echo(f"Image: {r.image_id}")
    typer.echo(f"Laterality: {r.laterality}")
    typer.echo(f"CDR vertical: {r.cdr_vertical}")
    typer.echo(f"CDR horizontal: {r.cdr_horizontal}")
    typer.echo(f"Confidence: {r.confidence_score:.2f}")
    typer.echo(f"Quality: {r.quality_flag}")
    if r.warnings:
        typer.echo("Warnings: " + "; ".join(r.warnings))


if __name__ == "__main__":
    app()
