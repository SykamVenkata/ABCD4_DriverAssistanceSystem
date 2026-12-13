# drowsiness_monitoring.py

import cv2 
import mediapipe as mp
import math
from PIL import Image, ImageTk
import numpy as np
from deepface import DeepFace
import time
import socket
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



# Initialize mediapipe for face and landmark detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Eye Aspect Ratio (EAR) threshold to detect if the eyes are closed
EAR_THRESHOLD = 0.25

# Time window for blink rate and PERCLOS calculation
BLINK_RATE_TIMEFRAME = 10  # 60 seconds

# Sleepy emotion detection threshold (time in seconds)
SLEEPY_THRESHOLD = 2  # Emotion must be sleepy for 3 continuous seconds


# Function to detect mouth open based on lip landmarks
def detect_mouth_open(landmarks, threshold=0.02):
    lip_bottom = landmarks[14]  # Lower lip point
    lip_top = landmarks[13]  # Upper lip point

    # Calculate the distance between the upper and lower lip
    mouth_open = (lip_bottom.y - lip_top.y) > threshold
    return mouth_open

# Global variables to track frame counts and time
frame_counter = 0
blink_counter = 0
total_eye_closed_frames = 0
total_frames = 0
start_time = time.time()

def calculate_blink_rate_and_perclos(left_eye_open, right_eye_open):
    global blink_counter, frame_counter, total_eye_closed_frames, total_frames, start_time, blink_rate

    current_time = time.time()
    frame_counter += 1

    # Detect blink when both eyes are closed
    if not left_eye_open and not right_eye_open:
        blink_counter += 1
        total_eye_closed_frames += 1

    total_frames += 1

    # Calculate PERCLOS (percentage of time eyes are closed in the time window)
    perclos = (total_eye_closed_frames / total_frames) * 100 if total_frames > 0 else 0

    # Define a smaller timeframe (e.g., 10 seconds) for blink rate calculation
    BLINK_RATE_TIMEFRAME = 10  # Adjust this as desired for more frequent updates

    # Calculate blink rate more frequently
    if (current_time - start_time) >= BLINK_RATE_TIMEFRAME:
        blink_rate = blink_counter / (current_time - start_time)
        print(f"Blink Rate: {blink_rate}")  # Debugging line

        # Reset counters
        start_time = current_time
        blink_counter = 0
        total_eye_closed_frames = 0
        total_frames = 0
    else:
        # Show the last calculated blink rate until the next calculation
        blink_rate = blink_rate

    return blink_rate, perclos


# Function to detect the head tilt based on facial landmarks
def detect_head_tilt(landmarks):
    face_3d_model = np.array([
        (0.0, 0.0, 0.0),  # Nose tip
        (0.0, -330.0, -65.0),  # Chin
        (-225.0, 170.0, -135.0),  # Left eye corner
        (225.0, 170.0, -135.0),  # Right eye corner
        (-150.0, -150.0, -125.0),  # Left mouth corner
        (150.0, -150.0, -125.0)  # Right mouth corner
    ], dtype=np.float32)

    face_2d_model = np.array([(landmarks[i].x, landmarks[i].y) for i in [1, 152, 263, 33, 61, 291]], dtype=np.float32)

    focal_length = 1.0  # You may need to adjust this
    cam_matrix = np.array([[focal_length, 0, 0.5], [0, focal_length, 0.5], [0, 0, 1]])

    dist_coeffs = np.zeros((4, 1))  # Assuming no lens distortion

    success, rotation_vector, translation_vector = cv2.solvePnP(face_3d_model, face_2d_model, cam_matrix, dist_coeffs)

    roll = np.degrees(rotation_vector[2])
    if roll > 30:
        return "Tilting Right"
    elif roll < -30:
        return "Tilting Left"
    else:
        return "Centered"

def send_alert_to_carla(status):
    # Create a socket to communicate with the CARLA client
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    client_socket.connect(('localhost', 9999))
    
    # Send the drowsiness status (e.g., "sleepy")
    client_socket.send(status.encode())
    client_socket.close()

# Function to detect emotion and determine if the driver is "sleepy"
def detect_emotion(image_rgb, face_landmarks):
    try:
        # Resize the face image to the required 224x224 for emotion detection
        resized_face = cv2.resize(image_rgb, (224, 224))
        
        # Detect emotion using DeepFace
        emotion_result = DeepFace.analyze(resized_face, actions=['emotion'], enforce_detection=False)
        
        # Extract the dominant emotion
        emotion = emotion_result[0]['dominant_emotion']
        
        # If eyes are closed and the detected emotion is "neutral" or "sad", classify as "sleepy"
        if emotion in ['neutral', 'sad']:
            left_eye_open, right_eye_open = detect_eyes_open_or_closed(face_landmarks)
            if not left_eye_open and not right_eye_open:
                emotion = "sleepy"
                
    except Exception as e:
        print(f"Error in emotion detection: {e}")
        emotion = "Unknown"

    return emotion


# Function to calculate Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye_landmarks):
    vertical_1 = math.dist([eye_landmarks[1].x, eye_landmarks[1].y], [eye_landmarks[5].x, eye_landmarks[5].y])
    vertical_2 = math.dist([eye_landmarks[2].x, eye_landmarks[2].y], [eye_landmarks[4].x, eye_landmarks[4].y])
    horizontal = math.dist([eye_landmarks[0].x, eye_landmarks[0].y], [eye_landmarks[3].x, eye_landmarks[3].y])
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

# Function to detect whether eyes are open or closed based on landmarks
def detect_eyes_open_or_closed(landmarks):
    left_eye_open = True
    right_eye_open = True

    left_eye_indices = [362, 385, 387, 263, 373, 380]
    right_eye_indices = [33, 160, 158, 133, 153, 144]

    left_eye_landmarks = [landmarks[i] for i in left_eye_indices]
    right_eye_landmarks = [landmarks[i] for i in right_eye_indices]

    left_ear = eye_aspect_ratio(left_eye_landmarks)
    right_ear = eye_aspect_ratio(right_eye_landmarks)

    if left_ear < EAR_THRESHOLD:
        left_eye_open = False
    if right_ear < EAR_THRESHOLD:
        right_eye_open = False

    return left_eye_open, right_eye_open

# Function to start the drowsiness monitoring process
def start_drowsiness_monitoring(update_drowsiness_status, camera_label):
    cap = cv2.VideoCapture(0)
    print("Starting drowsiness detection...")  # Debugging line
    sleepy_start_time = None  # Track when "sleepy" emotion starts

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Failed to capture frame from the camera.")  # Debugging line
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(image_rgb)

            if results.multi_face_landmarks:
                print("Face detected.")  # Debugging line
                for face_landmarks in results.multi_face_landmarks:
                    # Draw face landmarks on the image for visual debugging
                    mp_drawing.draw_landmarks(
                        image=image,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

                    
                    # Detect eyes open/closed
                    left_eye_open, right_eye_open = detect_eyes_open_or_closed(face_landmarks.landmark)

                    print(f"Left Eye: {'Open' if left_eye_open else 'Closed'}, Right Eye: {'Open' if right_eye_open else 'Closed'}")  # Debugging line

                    # Update metrics in GUI (optional if required)
                    update_drowsiness_status({
                        "Left Eye": "Open" if left_eye_open else "Closed",
                        "Right Eye": "Open" if right_eye_open else "Closed",
                    })
                    
       
            else:
                print("No face detected.")  # Debugging line

            # Update the camera feed on GUI
            frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            camera_label.imgtk = imgtk
            camera_label.config(image=imgtk)
            
            # Store the frame in MongoDB with recent 100-frame limit
            store_recent_frames(frame)

            if cv2.waitKey(5) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()

