# yolo_DDD.py

import torch
from ultralytics import YOLO
import cv2
import time
import mediapipe as mp
import pymongo
import pymongo
from security_utils import encrypt_frame, decrypt_frame, generate_frame_hash
import datetime

import os
import pymongo
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# MongoDB credentials
MONGO_USER = os.getenv("MONGO_USER")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD")
MONGO_CLUSTER = os.getenv("MONGO_CLUSTER")

# MongoDB connection setup
connection_string = f"mongodb+srv://{MONGO_USER}:{MONGO_PASSWORD}@{MONGO_CLUSTER}/?retryWrites=true&w=majority&ssl=true"
client = pymongo.MongoClient(connection_string)
db = client['ABCD4']
collection = db['Frames']

import datetime
import cv2
import numpy as np

def store_recent_frames(frame):
    """
    Encrypts and stores the recent 10 frames in MongoDB.
    """
    # Encode frame as JPG to get consistent byte data
    _, frame_encoded = cv2.imencode('.jpg', frame)
    frame_bytes = frame_encoded.tobytes()

    # Encrypt and hash the frame
    encrypted_frame = encrypt_frame(frame_bytes)
    frame_hash = generate_frame_hash(frame_bytes)

    # Count frames in the collection
    frame_count = collection.count_documents({})

    # If 10 frames are already stored, delete the oldest one
    if frame_count >= 10:
        oldest_frame = collection.find_one(sort=[("timestamp", 1)])
        if oldest_frame:
            collection.delete_one({"_id": oldest_frame["_id"]})

    # Insert the new frame
    document = {
        'frame_data': encrypted_frame,
        'frame_hash': frame_hash,
        'timestamp': datetime.datetime.utcnow()
    }
    result = collection.insert_one(document)
    
    # Check if the insertion was successful
    if result.acknowledged:
        print(f"Frame stored successfully with ID: {result.inserted_id}")
    else:
        print("Failed to store the frame.")


# Load the YOLOv8 model
model_path = os.getenv('YOLO_WEIGHTS', os.path.join('weights', 'best.pt'))
model = YOLO(model_path)

# Check if CUDA (GPU) is available and set device accordingly
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
model.to(device)

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Thresholds and timing settings
high_drowsiness_threshold = 0.60
yawning_threshold = 0.30
high_drowsiness_duration = 1  # seconds for high drowsiness
yawning_duration = 3  # seconds for yawning

# Initialize timers
drowsiness_start_time = None
yawning_start_time = None

def run_drowsiness_detection_on_frame(frame, alert_callback):
    global device, drowsiness_start_time, yawning_start_time
    drowsiness_score = 0.0
    yawning_score = 0.0
    drowsiness_detected = False
    yawning_detected = False

    # Resize the frame for YOLO model input
    resized_frame = cv2.resize(frame, (640, 640))
    frame_rgb = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
    frame_tensor = frame_tensor.unsqueeze(0).to(device)

    try:
        results = model(frame_tensor)
    except RuntimeError as e:
        print(f"CUDA error encountered: {e}")
        print("Switching to CPU execution...")
        device = 'cpu'
        model.to(device)
        frame_tensor = frame_tensor.to(device)
        results = model(frame_tensor)

    annotated_frame = resized_frame.copy()

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        confidence = box.conf[0].item()
        class_id = int(box.cls[0].item())
        class_name = model.names[class_id]

        if class_name.lower() == "drowsiness":
            drowsiness_score = confidence
            drowsiness_detected = True
        elif class_name.lower() == "yawning":
            yawning_score = confidence
            yawning_detected = True

        color = (0, 255, 0) if class_name.lower() in ["drowsiness", "yawning"] else (255, 0, 0)
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_frame, f'{class_name} {confidence:.2f}', (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    current_time = time.time()
    
    
    # Check for high drowsiness condition
    if drowsiness_detected and drowsiness_score >= high_drowsiness_threshold:
        if drowsiness_start_time is None:
            drowsiness_start_time = current_time
        elif current_time - drowsiness_start_time >= high_drowsiness_duration:
            print(f"Drowsiness detected with score: {drowsiness_score} for {high_drowsiness_duration} seconds")
            alert_callback("drowsiness")
            drowsiness_start_time = None  # Reset drowsiness timer for continuous detection
            yawning_start_time = None  # Reset yawning timer as we prioritize drowsiness alert
            return annotated_frame
    else:
        drowsiness_start_time = None  # Reset drowsiness timer if the threshold isn't continuously met

    # Check for yawning condition
    if yawning_detected and yawning_score >= yawning_threshold:
        if yawning_start_time is None:
            yawning_start_time = current_time
        elif current_time - yawning_start_time >= yawning_duration:
            print(f"Yawning detected with score: {yawning_score} for {yawning_duration} seconds")
            alert_callback("yawning")
            yawning_start_time = None  # Reset yawning timer for continuous detection
            return annotated_frame
    else:
        yawning_start_time = None  # Reset yawning timer if the threshold isn't continuously met
    

    
    # Apply MediaPipe Face Mesh
    results_face_mesh = face_mesh.process(frame_rgb)
    if results_face_mesh.multi_face_landmarks:
        #store_recent_frames(frame)
        for face_landmarks in results_face_mesh.multi_face_landmarks:
            store_recent_frames(frame)
            
            mp_drawing.draw_landmarks(
                image=annotated_frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            mp_drawing.draw_landmarks(
                image=annotated_frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())
            mp_drawing.draw_landmarks(
                image=annotated_frame,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())

    #store_recent_frames(frame)
    
    # If no alert conditions are met, set default alert message
    alert_callback(None)

    return annotated_frame

