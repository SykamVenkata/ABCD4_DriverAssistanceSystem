# Model weights and large assets (not in Git)

These files are too large for GitHub and are created or downloaded locally:

| File | Size | How to get it |
|---|---|---|
| `weights/best.pt` | ~11 to 22 MB | Train with `yolo detect train data=configs/dataset.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16` |
| `best_unet_lane_detection.pth` | ~373 MB | Train the UNet in `src/model.py` on a lane dataset (TuSimple or CULane), then place it in the repo root |
| `shape_predictor_68_face_landmarks.dat` | ~100 MB | Download from the dlib model repository, unzip it and place it in the repo root (the folder you run `python src/main_gui.py` from) |
