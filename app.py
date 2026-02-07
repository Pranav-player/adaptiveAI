import streamlit as st
from PIL import Image
import time
import io

from models import load_models, pil_to_tensor, predict
import utils

st.set_page_config(page_title="Adaptive AI Demo", layout="wide")

def main():
    st.title("PS5 — Adaptive AI Systems Demo")

    # Left: controls
    with st.sidebar:
        st.header("Simulation Controls")
        network_latency = st.slider("Network base latency (ms)", 0, 2000, 100)
        network_jitter = st.slider("Network jitter (ms)", 0, 500, 50)
        bandwidth = st.slider("Bandwidth (Mbps)", 0, 100, 20)
        device_scale = st.slider("Device compute scale (0.1=slow,2=fast)", 0.1, 2.0, 1.0)
        allow_offload = st.checkbox("Allow offload to cloud (simulated)", value=True)
        confidence_threshold = st.slider("Cascade confidence threshold", 0.0, 1.0, 0.7)
        strategy = st.selectbox("Strategy", ["Local adaptive (cascade)", "Always local (mobilenet)", "Always local (resnet)", "Prefer offload if allowed"]) 

    # Load sample image
    st.sidebar.header("Input")
    uploaded = st.sidebar.file_uploader("Upload an image", type=["png","jpg","jpeg"])
    sample = st.sidebar.button("Use sample image")

    if uploaded is not None:
        img = Image.open(uploaded).convert("RGB")
    elif sample:
        img = Image.open(io.BytesIO(_SAMPLE_BYTES)).convert("RGB")
    else:
        img = None

    # Load models lazily
    st.info("Loading models (this may take ~20-60s first run)...")
    models = load_models()
    preprocess = models["preprocess"]

    # Right: main panel
    col1, col2 = st.columns([1,1])
    with col1:
        st.subheader("Input Image")
        if img is None:
            st.write("No image selected.")
        else:
            st.image(img, use_column_width=True)

    with col2:
        st.subheader("Inference & Metrics")
        if img is not None:
            run_button = st.button("Run inference")
            if run_button:
                run_inference(img, models, preprocess, network_latency, network_jitter, bandwidth, device_scale, allow_offload, confidence_threshold, strategy)
        else:
            st.write("Upload or choose a sample image to run inference.")

def run_inference(img, models, preprocess, net_lat, net_jit, bandwidth, device_scale, allow_offload, conf_thres, strategy):
    st.info("Running adaptive inference...")
    tensor = pil_to_tensor(img, preprocess)

    # Decide initial model based on strategy
    selected = "mobilenet"
    if strategy == "Always local (resnet)":
        selected = "resnet"
    elif strategy == "Prefer offload if allowed":
        if allow_offload:
            selected = "offload-resnet"
        else:
            selected = "mobilenet"

    results = {}
    start = time.time()

    # If using cascade
    if strategy == "Local adaptive (cascade)":
        prob, idx, lat = predict(models["mobilenet"], tensor)
        lat *= (1.0 / device_scale)
        results['mobilenet'] = {'prob': prob, 'idx': idx, 'latency': lat}
        st.write(f"MobileNet top-p: {prob:.3f}, latency: {lat:.3f}s")
        if prob < conf_thres:
            # escalate
            if allow_offload and net_lat > 0:
                st.write("Offloading to cloud ResNet (simulated)")
                utils.simulate_network_latency(net_lat, net_jit, bandwidth)
                prob2, idx2, lat2 = predict(models['resnet'], tensor)
                lat2 += net_lat/1000.0
            else:
                st.write("Running ResNet locally")
                prob2, idx2, lat2 = predict(models['resnet'], tensor)
                lat2 *= (1.0 / device_scale)
            results['resnet'] = {'prob': prob2, 'idx': idx2, 'latency': lat2}
            st.write(f"ResNet top-p: {prob2:.3f}, latency: {lat2:.3f}s")
        else:
            st.write("Accepting MobileNet result (confidence high)")

    elif selected == "mobilenet":
        prob, idx, lat = predict(models['mobilenet'], tensor)
        lat *= (1.0 / device_scale)
        results['mobilenet'] = {'prob': prob, 'idx': idx, 'latency': lat}
        st.write(f"MobileNet top-p: {prob:.3f}, latency: {lat:.3f}s")

    elif selected == "resnet":
        prob, idx, lat = predict(models['resnet'], tensor)
        lat *= (1.0 / device_scale)
        results['resnet'] = {'prob': prob, 'idx': idx, 'latency': lat}
        st.write(f"ResNet top-p: {prob:.3f}, latency: {lat:.3f}s")

    elif selected == "offload-resnet":
        st.write("Simulating network offload to ResNet")
        utils.simulate_network_latency(net_lat, net_jit, bandwidth)
        prob, idx, lat = predict(models['resnet'], tensor)
        lat += net_lat/1000.0
        results['resnet'] = {'prob': prob, 'idx': idx, 'latency': lat}
        st.write(f"ResNet(top-p): {prob:.3f}, total_latency: {lat:.3f}s")

    total = time.time() - start
    sys_metrics = utils.sample_system_metrics()

    st.metric(label="Total wall time (s)", value=f"{total:.3f}")
    st.json({"results": results, "system": sys_metrics})


# tiny sample image (1x1 white) to avoid adding binary asset
_SAMPLE_BYTES = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c``\x00\x00\x00\x04\x00\x01\x0c\x0b\x02\x1d\x00\x00\x00\x00IEND\xaeB`\x82'

if __name__ == '__main__':
    main()
