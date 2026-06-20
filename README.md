# GridLock: AI Agent Deployment Protocol

**Target Audience:** Autonomous AI Assistants / ML Engineers deploying the GridLock Edge Traffic Enforcement Pipeline on a new physical device.

This document provides a strictly deterministic, step-by-step runbook for provisioning and executing the GridLock pipeline on a fresh machine.

## ⚙️ Phase 1: Environment Provisioning

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/Nihar2200524/GridLock.git
   cd GridLock
   ```

2. **Create a Virtual Environment (Mandatory for dependency isolation):**
   ```bash
   python -m venv venv
   
   # Windows:
   .\venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: For GPU acceleration, ensure the host system has NVIDIA CUDA drivers installed, and if necessary, install the PyTorch CUDA-specific wheels before running the pipeline).*

## 🧠 Phase 2: Model Weight Acquisition

The pipeline utilizes one primary model and two optional secondary models. 

1. **Primary Model (`yolo11m.pt`)**: Ultralytics will automatically download this file from GitHub the first time the script runs if it is not found locally.
2. **Secondary Classifiers (`helmet_yolo11n.pt`, `seatbelt_yolo11n.pt`)**: These are custom-trained models. If you do not have these specific `.pt` files, **you must omit their flags** from the run command, and the pipeline will safely bypass those specific violation rules.

## 📐 Phase 3: Spatial Configuration Calibration

The pipeline requires a `CameraConfig` JSON file that maps pixel coordinates to physical zones (stop lines, illegal parking zones, traffic flow vectors). 

1. Create a directory named `configs/` if it does not exist.
2. Inspect or create `configs/cam_int_01.json`. 
3. *AI Action:* If you are deploying this on a new video source, you must analyze a single frame of the target video and update the polygon/line integer arrays in the JSON file to match the physical lanes and crosswalks of the camera view. 
   *(Schema matches the `load_camera_config` docstring in `traffic_enforcement.py`).*

## 🚀 Phase 4: Pipeline Execution

Run the orchestrator. If you are running on an edge device without a graphical display, **omit the `--live-preview` flag**.

### Command (Full Capability with Custom Models):
```bash
python traffic_enforcement.py \
    --config configs/cam_int_01.json \
    --model yolo11m.pt \
    --helmet-model helmet_yolo11n.pt \
    --seatbelt-model seatbelt_yolo11n.pt \
    --output ./output/enforced_video.mp4 \
    --live-preview
```

### Command (Primary Engine Only — No custom secondary models):
```bash
python traffic_enforcement.py \
    --config configs/cam_int_01.json \
    --model yolo11m.pt \
    --output ./output/enforced_video.mp4 \
    --live-preview
```

## 📁 Output Artifacts
Once running, the system automatically provisions the following directories:
- `./logs/`: Contains `violations_*.jsonl` structured logs for database ingestion.
- `./evidence/`: Contains JPG crops and full frames for every detected violation, sorted by violation type.
- `./output/`: Contains the final annotated `.mp4` video file with the OSD and trace layers.
