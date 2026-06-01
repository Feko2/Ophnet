"""Streamlit demo for OphNet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# Ensure src on path when run via streamlit
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from ophnet.config import load_config
from ophnet.pipeline.inference import OphNetPipeline

st.set_page_config(page_title="OphNet v2", page_icon="👁", layout="wide")

st.title("OphNet v2")
st.caption(
    "Glaucoma-oriented fundus analysis — screening support only, not a diagnosis."
)

@st.cache_resource
def load_pipeline():
    return OphNetPipeline(load_config(ROOT / "config" / "default.yaml"))


uploaded = st.file_uploader("Upload fundus image", type=["jpg", "jpeg", "png", "bmp"])

if uploaded is not None:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=Path(uploaded.name).suffix, delete=False) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)

    if st.button("Analyze", type="primary"):
        with st.spinner("Running pipeline..."):
            try:
                pipeline = load_pipeline()
                result = pipeline.run(tmp_path)
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Overlay")
                    st.image(result.overlay_rgb, use_container_width=True)
                with col2:
                    st.subheader("Report")
                    st.json(json.loads(json.dumps(result.report.to_dict(), default=str)))
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                st.info(
                    "If no checkpoint exists, train first with `python train.py` "
                    "or place weights in checkpoints/od_oc_unet_best.pt"
                )

st.sidebar.markdown("### Setup")
st.sidebar.markdown(
    """
1. Install: `pip install -r requirements.txt && pip install -e .`
2. Add REFUGE to `data/external/refuge/`
3. Train: `python train.py`
4. Run: `streamlit run src/app/streamlit_app.py`
"""
)
