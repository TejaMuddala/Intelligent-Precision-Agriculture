"""Field inspection dashboard. Start with: streamlit run app.py"""
from pathlib import Path
import json
import io
import tempfile
import numpy as np
from PIL import Image
import streamlit as st
from agri.pipeline import Predictor, overlay, summarize, report_html, PALETTE
from agri.labels import NAMES

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Field Inspection Lab", page_icon="🌱", layout="wide")
st.markdown("""<style>
.block-container{max-width:1250px;padding-top:2rem}
[data-testid="stMetric"]{border:1px solid #b6cbbd;border-radius:12px;padding:14px;background:rgba(56,130,83,.06)}
</style>""",unsafe_allow_html=True)
st.title("🌱 Field Inspection Lab")
st.caption("Precision agriculture · Multi-class crop and weed segmentation")
with st.sidebar:
    st.header("Inspection settings")
    model_path = st.text_input("Model directory", str(ROOT/"models"/"demo"))
    refiner_path = st.text_input("Optional refiner file", "")
    threshold = st.slider("Pixel confidence threshold", 0.0, 1.0, .65, .05)
    st.caption("Alerts appear when at least 5% of pixels fall below the threshold.")
    st.caption("The included model uses synthetic images for demonstration. Train on field data before relying on predictions.")

@st.cache_resource
def load_model(path, refiner, stamp):
    return Predictor(path,refiner or None)

try:
    stamp = (Path(model_path)/"model.json").stat().st_mtime_ns
    predictor = load_model(model_path,refiner_path,stamp)
except Exception as exc:
    st.error(f"Cannot load model: {exc}")
    st.stop()

image_tab, video_tab, about_tab = st.tabs(["Image inspection","Video inspection","Model & classes"])
with image_tab:
    upload = st.file_uploader("Upload a field image", type=["jpg","jpeg","png","tif","tiff"])
    samples = sorted((ROOT/"assets").glob("*.png"))
    selected = st.selectbox("Or choose a synthetic sample", samples, format_func=lambda p:p.name) if samples else None
    if upload or selected:
        try:
            im = Image.open(upload if upload else selected).convert("RGB")
            name = upload.name if upload else selected.name
            with st.spinner("Segmenting image…"):
                small,p = predictor.predict(np.asarray(im))
                result = summarize(p,threshold)
                marked = overlay(small,p,threshold)
            a,b = st.columns(2)
            a.image(small, caption="Input", use_container_width=True)
            b.image(marked, caption="Confident plant predictions", use_container_width=True)
            a,b,c = st.columns(3)
            a.metric("Weed coverage",f"{result['weed_coverage_pct']:.2f}%")
            b.metric("Crop coverage",f"{result['crop_coverage_pct']:.2f}%")
            c.metric("Low-confidence pixels",f"{result['low_confidence_pct']:.2f}%")
            if result["low_confidence_pct"] >= 5:
                st.warning("Review recommended. A substantial area has low confidence.")
            else:
                st.info("Confidence alert threshold not reached. Field verification is still recommended.")
            st.subheader("Predicted class coverage")
            if result["classes"]:
                st.dataframe(result["classes"],use_container_width=True,hide_index=True)
            else:
                st.write("No plant classes predicted.")
            with st.expander("Uncertainty map"):
                st.image((255*(1-p.max(2))).astype(np.uint8), caption="Brighter pixels have lower maximum confidence.")
            a,b = st.columns(2)
            a.download_button("Download JSON",json.dumps(result,indent=2), "inspection.json","application/json")
            b.download_button("Download field report",report_html(result,name),"inspection.html","text/html")
            mask_file = io.BytesIO()
            Image.fromarray(p.argmax(2).astype(np.uint8)).save(mask_file,format="PNG")
            st.download_button("Download class ID mask",mask_file.getvalue(),"class_ids.png","image/png")
        except Exception as exc:
            st.error(f"Image inspection failed: {exc}")

with video_tab:
    video = st.file_uploader("Upload a field video",type=["mp4","avi","mov"],key="video")
    stride = st.number_input("Process every Nth frame",min_value=1,max_value=60,value=5)
    if video and st.button("Run video inspection"):
        try:
            from agri.video import inspect_video
            with tempfile.TemporaryDirectory() as td:
                src = Path(td)/("input"+Path(video.name).suffix.lower())
                src.write_bytes(video.getvalue())
                dst = Path(td)/"inspection.mp4"
                with st.spinner("Processing video…"):
                    result = inspect_video(predictor,src,dst,threshold,int(stride))
                st.metric("Mean frame weed coverage",f"{result['mean_frame_weed_coverage_pct']:.2f}%")
                st.video(dst.read_bytes())
                st.download_button("Download annotated video",dst.read_bytes(),"inspection.mp4","video/mp4")
                st.download_button("Download frame reports",json.dumps(result,indent=2),"video-report.json","application/json")
        except Exception as exc:
            st.error(f"Video inspection failed: {exc}")

with about_tab:
    st.write(f"Backend: {predictor.kind}")
    st.write("Fine24 groups plus soil. Some groups combine related species.")
    for i,n in enumerate(NAMES[1:],1):
        color = "#{:02x}{:02x}{:02x}".format(*PALETTE[i])
        st.markdown(f'<span style="color:{color}">■</span> {n}',unsafe_allow_html=True)
    st.caption("Coverage is the share of image pixels assigned to a class. Confidence scores are uncalibrated estimates.")

