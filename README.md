PS5 — Adaptive AI Systems for Variable Network & Resource Conditions

## Overview

This small demo shows adaptive inference for image classification under changing network and device conditions.

Features

- Real inference using torchvision pretrained models (MobileNet v2 and ResNet18).
- Cascading: run MobileNet first, escalate to ResNet when confidence is low.
- Simulated edge/cloud offload: "offload" runs heavy model with artificial network latency to mimic remote inference.
- Live metrics: latency, confidence, model selected, CPU/memory (via psutil).

Requirements & assumptions

- Python 3.8+
- This machine has pip and can install packages listed in `requirements.txt`.
- If PyTorch installation is heavy on your platform, follow official install instructions.

## Quick start

1. Create and activate a Python venv (recommended).
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

How it works (short)

- Upload an image or use the sample image.
- Use sliders to simulate network latency/bandwidth and device compute capability.
- Choose strategy: "Local adaptive (cascade)" or "Allow offload".
- The app measures per-inference latency, confidence, and shows the decision (model used / offloaded).

Files

- `app.py` — Streamlit UI and orchestration.
- `models.py` — model loading and inference helpers.
- `utils.py` — timing, simulation helpers.
- `requirements.txt` — Python dependencies.

Next steps / extensions

- Replace simulated offload with a real remote service.
- Add edge–cloud split inference by exporting partial models and running remotely.
- Add throughput/benchmarking harness.
