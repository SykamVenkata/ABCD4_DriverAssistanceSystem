# ABCD4: A Better Cybershielded Driver Drowsiness and Deviation Detection

**Real-time driver monitoring for smart(less) and autonomous vehicles.** ABCD4 watches the driver's face and the car's steering at the same time, raises an alert when it sees drowsiness, yawning or lane deviation, and stores every captured frame encrypted with AES-256 and verified with SHA-256 in MongoDB Atlas.

> M.S. thesis in Computer Science, Texas A&M University-Kingsville, December 2024.
> Advisor: Dr. Ayush Goyal (committee chair), with Dr. Mais Nijim and Dr. David Hicks.

![Python](https://img.shields.io/badge/Python-3.8-3776AB) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111) ![DeepFace](https://img.shields.io/badge/DeepFace-emotion-555) ![MediaPipe](https://img.shields.io/badge/MediaPipe-face%20mesh-0F9D58) ![CARLA](https://img.shields.io/badge/CARLA-0.9.15-333) ![MongoDB Atlas](https://img.shields.io/badge/MongoDB-Atlas-47A248) ![AES-256](https://img.shields.io/badge/AES--256-encrypted-orange)

## Results

YOLOv8 trained for 100 epochs (batch 16, 640×640, SGD lr 0.01, momentum 0.9) on an NVIDIA RTX 4070 Laptop GPU, about 5 hours, classes `drowsiness`, `alert`, `yawning`.

| Metric | Value |
|---|---|
| Accuracy | **95.3%** |
| Precision | 95.2% |
| Recall | 95.4% |
| F1 score | 95.3% |
| mAP50 | **97.9%** |
| mAP50-95 | 86.6% |

| Class | Precision | Recall | mAP50 |
|---|---|---|---|
| Drowsiness | 94.8% | 94.3% | 97.1% |
| Alert | 94.9% | 97.1% | 98.6% |
| Yawning | 96.3% | 97.0% | 98.1% |

![Performance metrics](docs/performance_metrics.png)

Compared with published approaches (Haar cascade 89 to 92.75%, multimodal deep learning 90.5%, YOLOv5 94%), ABCD4 reached 95.3% while also covering emotion and steering angle on low-cost hardware (a dash camera and a steering angle sensor).

Per-epoch training metrics are in [`results/results.csv`](results/results.csv).

## How it works

```mermaid
flowchart LR
    CAM[Dash camera] --> FD[Face detection<br/>YOLOv8]
    FD --> LM[Landmarks<br/>MediaPipe / dlib]
    LM --> M[EAR · MAR · blink rate<br/>PERCLOS · head tilt]
    FD --> EM[Emotion<br/>DeepFace]
    STEER[Steering angle<br/>CARLA simulator] --> DEV[Deviation check]
    M --> AL{Alert?}
    EM --> AL
    DEV --> AL
    AL -->|yes| OUT[Visual + voice alert<br/>Stay Alert!]
    FD --> ENC[AES-256 encrypt<br/>SHA-256 hash]
    ENC --> DB[(MongoDB Atlas)]
    DB --> DEC[Retrieve · decrypt<br/>verify integrity]
```

1. **Real-time monitoring.** OpenCV reads the camera; the CARLA simulator supplies the steering angle.
2. **Drowsiness signals.**
   * Eye Aspect Ratio below 0.25 means the eyes are closed.
   * Mouth Aspect Ratio above 0.5 means a yawn.
   * Blink rate below 15 a minute and yawning frequency (for example 3 yawns in 2 minutes) mean fatigue.
   * DeepFace flags emotions linked to fatigue.
3. **Lane deviation.** Sudden jerks, over-corrections or drift away from centre trigger a lane deviation alert.
4. **Alerts.** A red on-screen banner plus a spoken and audible warning.
5. **Security.** Frames are encrypted with AES-256 (CBC, random IV) and hashed with SHA-256 before they go to MongoDB Atlas. On retrieval the hash is recomputed, so any tampering is detected.

The full workflow is in [`docs/workflow_flowchart.png`](docs/workflow_flowchart.png).

## Repository layout

| Path | What it does |
|---|---|
| `src/main_gui.py` | Tkinter dashboard: start and stop each module, live metrics (EAR, blink rate, PERCLOS, head tilt, emotion), camera view with landmarks |
| `src/yolo_DDD.py` | YOLOv8 drowsiness, alert and yawning detection on each frame, plus encrypted frame storage |
| `src/drowsiness_monitoring.py` | MediaPipe face mesh metrics and DeepFace emotion |
| `src/lane_deviation_detection.py` | Steering angle monitoring from CARLA and deviation alerts |
| `src/carla_lane_detection_integration.py`, `src/model.py` | UNet lane detection running against the CARLA camera |
| `src/security_utils.py` | AES-256 encrypt and decrypt, SHA-256 integrity hash |
| `src/retrieve_and_display_frames.py` | Pulls encrypted frames from MongoDB Atlas, verifies and decrypts them |
| `src/model_evaluation.py`, `src/evaluate_performance_metrics.py`, `src/metrics_barchart.py` | Evaluation and the metrics chart |
| `configs/` | YOLOv8 dataset and training settings |
| `results/` | Training and evaluation metrics |

## Run it

```bash
python -m venv venv && venv\Scripts\activate      # Python 3.8
pip install -r requirements.txt
copy .env.example .env                            # then fill in your own values
python src/main_gui.py
```

* **Large files are not in this repo.** Model weights and the dlib landmark file have to be downloaded or trained first; see [`docs/MODELS.md`](docs/MODELS.md).
* **Lane deviation needs CARLA.** Install CARLA 0.9.15 and set `CARLA_ROOT` in `.env`.

## Datasets

Not included; each has its own license. Download them from their sources:

* [Drowsiness detection for YOLOv8 (Kaggle)](https://www.kaggle.com/datasets/cubeai/drowsiness-detection-for-yolov8): 12,513 train, 1,191 validation and 593 test images.
* [NTHU driver drowsiness (Kaggle)](https://www.kaggle.com/datasets/banudeep/nthuddd2)
* [YawDD yawning detection (IEEE DataPort)](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset)
* [MRL Eye dataset](http://mrl.cs.vsb.cz/eyedataset)

## Related publication

V. N. K. Sykam, A. Goyal, M. Nijim, A. Mishra and D. Hicks, "AVTAR Cyber Shield: A Comprehensive Framework for Machine Learning-Enhanced Cybersecurity in Cyber-Physical Environment," *2024 International Conference on Circuit, Systems and Communication (ICCSC)*, Fes, Morocco, 2024. [doi:10.1109/ICCSC62074.2024.10616984](https://ieeexplore.ieee.org/document/10616984/)

## Citation

```bibtex
@mastersthesis{sykam2024abcd4,
  author = {Sykam, Venkata Narendra Kumar},
  title  = {A Better Cybershielded Driver Drowsiness and Deviation Detection (ABCD4) for Smart(less)/Autonomous Vehicles},
  school = {Texas A\&M University-Kingsville},
  year   = {2024},
  month  = {December}
}
```

## Author

**Narendra Sykam**, Senior Azure Data Engineer · [Portfolio](https://sykamsolutions.com/portfolio/) · [LinkedIn](https://www.linkedin.com/in/vnarendrasykam/) · [GitHub](https://github.com/SykamVenkata)
