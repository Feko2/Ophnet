# OphNet v2

Modular AI pipeline for glaucoma-oriented fundus image analysis. Detects the optic nerve head, segments optic disc and cup, calculates cup-to-disc metrics, validates anatomical consistency, and produces confidence-aware reports with visual overlays.

**Not a medical diagnosis system** — screening support and research tooling only.

## Features

- ONH detection and laterality estimation
- OD/OC segmentation (U-Net + pretrained encoder, swappable interface)
- Geometric CDR (vertical / horizontal) and containment metrics
- Rule-based confidence scoring and quality flags
- Structured JSON reports and overlay images
- Unified loaders for REFUGE, Drishti-GS, and G1020
- Training and inference CLIs
- Streamlit demo UI

## Setup

```bash
cd Ophnet
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Datasets

Place public datasets under `data/external/`:

| Dataset | Path | Notes |
|---------|------|-------|
| REFUGE | `data/external/refuge/` | Primary training — see layout below |
| Drishti-GS | `data/external/drishti_gs/` | External validation |
| G1020 | `data/external/g1020/` | Benchmark / labels |

### REFUGE layout

```
data/external/refuge/
  Training400/
    Glaucoma/   # or Normal/
    Non-Glaucoma/
  Validation400/
  Test400/
  REFUGE-Train400-GT/
    Disc_Cup_Masks/
  REFUGE-Validation400-GT/
  REFUGE-Test400-GT/
```

### Drishti-GS layout

```
data/external/drishti_gs/
  images/
  mask/
    disc/
    cup/
```

### G1020 layout

```
data/external/g1020/
  images/
  masks/
    disc/
    cup/
  labels.csv   # optional: image_id, glaucoma, cdr_vertical
```

Demo images: `data/demo/*.jpg|png`

## Usage

### Train

```bash
python train.py --config config/default.yaml
```

### Inference (CLI)

```bash
python main.py infer path/to/fundus.jpg --output results/
```

### Streamlit demo

```bash
streamlit run src/app/streamlit_app.py
```

## Project structure

```
src/ophnet/     # Core library
src/app/        # Streamlit UI
config/         # YAML configuration
tests/          # pytest suite
notebooks/      # Exploration and training notebooks
```

## Branching

- `main` — stable releases
- `feature/*` — development branches per module

## License

Research / portfolio use. Ensure compliance with dataset licenses (REFUGE challenge terms, etc.).
