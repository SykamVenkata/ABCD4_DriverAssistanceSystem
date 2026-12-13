# main_gui.py

import tkinter as tk
from datetime import datetime
import time
import subprocess
import os

# Path to your CARLA 0.9.15 install (folder that contains CarlaUE4.exe)
CARLA_ROOT = os.getenv("CARLA_ROOT", r"C:\CARLA_0.9.15\WindowsNoEditor")
import psutil  # To manage and terminate processes
import cv2
import dlib
import numpy as np
from PIL import Image, ImageTk
from imutils import face_utils
import threading
import random
from playsound import playsound
import winsound  # For alert sounds
from yolo_DDD import run_drowsiness_detection_on_frame  # Import the detection function from yolo_DDD.py
import mediapipe as mp
from playsound import playsound
import pyttsx3
from lane_deviation_detection import get_vehicle_steering_angle

# Function to play alert sound using system's voice
def play_alert_sound():
    engine = pyttsx3.init()
    engine.say("Stay Alert!")
    engine.runAndWait()

def update_alert_status(message):
    alert_status_label.config(text=message)
    play_alert_sound()


from drowsiness_monitoring import (
    eye_aspect_ratio,
    detect_eyes_open_or_closed,
    detect_mouth_open,
    detect_head_tilt,
    calculate_blink_rate_and_perclos,
    detect_emotion
)

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Flag to control camera feed
camera_active = False

def start_drowsiness_detection(start_button, stop_button):
    global drowsiness_monitoring_thread, cap, camera_active
    print("Starting Drowsiness Detection...")

    # Attempt to start the camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera.")
        update_camera_status(False)
        return
    else:
        update_camera_status(True)  # Update status to "Connected" when camera starts
        camera_active = True
        update_metrics()  # Start updating metrics in real time

    # Start the drowsiness monitoring thread
    drowsiness_monitoring_thread = threading.Thread(target=monitor_drowsiness_with_gui_feed)
    drowsiness_monitoring_thread.daemon = True
    drowsiness_monitoring_thread.start()
    update_status_label("DrowsyDetection", "Running")
    start_button.config(state=tk.DISABLED)  # Disable the start button after starting
    stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting

def stop_drowsiness_detection(start_button, stop_button):
    global cap, camera_active
    if cap and cap.isOpened():
        cap.release()  # Release the camera
        print("Drowsiness Detection Stopped")
        
    # Set camera_active to False to stop the update loop
    camera_active = False
    
    # Update the camera status to indicate it's disconnected
    update_camera_status(False)
    update_status_label("DrowsyDetection", "Stopped")
    
    # Clear the camera feed frame in the GUI by setting it to a blank color or empty image
    camera_label.config(image='', bg="gray")  # Set to an empty image with a gray background
    camera_label.image = None  # Remove any residual image from camera_label
    
    # Re-enable the START button and disable the STOP button
    start_button.config(state=tk.NORMAL)
    stop_button.config(state=tk.DISABLED)

# Function to continuously capture frames from the GUI camera feed and run the drowsiness detection
def monitor_drowsiness_with_gui_feed():
    global cap
    while cap.isOpened():
        ret, frame = cap.read()
        if ret:
            # Run the drowsiness detection on the current frame with alert callback
            annotated_frame = run_drowsiness_detection_on_frame(frame, trigger_alert_in_gui)

            # Convert the annotated frame to a format suitable for the GUI display
            frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)
            camera_label.imgtk = imgtk
            camera_label.config(image=imgtk)

        # Wait for a short interval to avoid high CPU usage
        time.sleep(0.001)



frame_counter = 0  # Global variable to count frames

def update_frame_with_detection():
    ret, frame = cap.read()
    if ret:
        # Run the detection on the captured frame
        annotated_frame = run_drowsiness_detection_on_frame(frame)

        # Update the GUI display with the annotated frame, preserving the original colors
        frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        camera_label.imgtk = imgtk
        camera_label.config(image=imgtk)

    camera_label.after(10, update_frame_with_detection)  # Continuously update the frame with no delay



# Global variable to store the CARLA and manual control processes
carla_process = None
manual_control_process = None
auto_pilot_process = None
lane_detection_process = None
drowsiness_monitoring_thread = None

# Function to start the CARLA server
def start_carla_server(start_button, stop_button):
    global carla_process
    carla_executable_path = os.path.join(CARLA_ROOT, "CarlaUE4.exe")

    if os.path.exists(carla_executable_path):
        try:
            carla_process = subprocess.Popen(carla_executable_path, shell=True)
            print("CARLA Server Started")
            update_status_label("CarlaServer", "Running")  # Update status to Running
            start_button.config(state=tk.DISABLED)  # Disable the start button after starting
            stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting
        except Exception as e:
            print(f"Failed to start CARLA Server: {e}")
    else:
        print("CARLA executable not found at the specified path.")

# Function to stop the CARLA server
def stop_carla_server(start_button, stop_button):
    global carla_process
    if carla_process:
        try:
            # Use psutil to find and terminate all instances of the CARLA server
            for proc in psutil.process_iter(['pid', 'name']):
                if proc.info['name'] and 'CarlaUE4' in proc.info['name']:
                    proc.terminate()  # Attempt to terminate the process gracefully
                    proc.wait(timeout=5)  # Wait for up to 5 seconds for the process to terminate
                    print("CARLA Server Stopped")
                    carla_process = None
                    update_status_label("CarlaServer", "Stopped")  # Update status to Stopped
                    start_button.config(state=tk.NORMAL)  # Re-enable the start button after stopping
                    stop_button.config(state=tk.DISABLED)  # Disable the stop button after stopping
                    break
        except psutil.NoSuchProcess:
            print("CARLA Server process not found or already closed.")
        except psutil.TimeoutExpired:
            print("Process did not terminate in time, killing the process now.")
            proc.kill()  # Forcefully kill the process if it doesn't terminate gracefully
        except Exception as e:
            print(f"Failed to stop CARLA Server: {e}")
    else:
        print("CARLA Server is not running.")

# Function to start the CARLA manual control script
def start_manual_control(start_button, stop_button):
    global manual_control_process
    manual_control_script_path = os.path.join(CARLA_ROOT, "PythonAPI", "examples", "manual_control.py")

    if os.path.exists(manual_control_script_path):
        try:
            manual_control_process = subprocess.Popen(['python', manual_control_script_path], shell=True)
            print("Manual Control Started")
            update_status_label("ManualControl", "Running")
            start_button.config(state=tk.DISABLED)  # Disable the start button after starting
            stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting
            threading.Thread(target=monitor_manual_steering_with_gui_alert).start()
        except Exception as e:
            print(f"Failed to start Manual Control: {e}")
    else:
        print("Manual control script not found at the specified path.")

# Function to stop the CARLA manual control script
def stop_manual_control(start_button, stop_button):
    global manual_control_process
    if manual_control_process:
        try:
            # Use psutil to find and terminate the manual control process
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if proc.info['cmdline'] and 'manual_control.py' in ' '.join(proc.info['cmdline']):
                    proc.terminate()  # Attempt to terminate the process gracefully
                    proc.wait(timeout=5)  # Wait for up to 5 seconds for the process to terminate
                    print("Manual Control Stopped")
                    manual_control_process = None
                    update_status_label("ManualControl", "Stopped")
                    start_button.config(state=tk.NORMAL)  # Re-enable the start button after stopping
                    stop_button.config(state=tk.DISABLED)  # Disable the stop button after stopping
                    break
        except psutil.NoSuchProcess:
            print("Manual Control process not found or already closed.")
        except psutil.TimeoutExpired:
            print("Process did not terminate in time, killing the process now.")
            proc.kill()  # Forcefully kill the process if it doesn't terminate gracefully
        except Exception as e:
            print(f"Failed to stop Manual Control: {e}")
    else:
        print("Manual Control is not running.")

# Functions for other control tasks with enabling and disabling button logic
def start_task(start_button, stop_button, task_name):
    print(f"{task_name} Started")
    start_button.config(state=tk.DISABLED)  # Disable the start button after starting
    stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting

def stop_task(start_button, stop_button, task_name):
    print(f"{task_name} Stopped")
    start_button.config(state=tk.NORMAL)  # Re-enable the start button after stopping
    stop_button.config(state=tk.DISABLED)  # Disable the stop button after stopping

# Function to start the AutoPilot script
def start_auto_pilot(start_button, stop_button):
    global auto_pilot_process
    auto_pilot_script_path = os.path.join(CARLA_ROOT, "PythonAPI", "examples", "automatic_control.py")

    if os.path.exists(auto_pilot_script_path):
        try:
            auto_pilot_process = subprocess.Popen(['python', auto_pilot_script_path], shell=True)
            print("AutoPilot Started")
            update_status_label("AutoPilot", "Running")
            start_button.config(state=tk.DISABLED)  # Disable the start button after starting
            stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting
        except Exception as e:
            print(f"Failed to start AutoPilot: {e}")
    else:
        print("AutoPilot script not found at the specified path.")

# Function to stop the AutoPilot script
def stop_auto_pilot(start_button, stop_button):
    global auto_pilot_process
    if auto_pilot_process:
        try:
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if proc.info['cmdline'] and 'automatic_control.py' in ' '.join(proc.info['cmdline']):
                    proc.terminate()  # Attempt to terminate the process gracefully
                    proc.wait(timeout=5)  # Wait for up to 5 seconds for the process to terminate
                    print("AutoPilot Stopped")
                    auto_pilot_process = None
                    update_status_label("AutoPilot", "Stopped")
                    start_button.config(state=tk.NORMAL)  # Re-enable the start button after stopping
                    stop_button.config(state=tk.DISABLED)  # Disable the stop button after stopping
                    break
        except psutil.NoSuchProcess:
            print("AutoPilot process not found or already closed.")
            stop_button.config(state=tk.DISABLED)  # Ensure the stop button is disabled
        except psutil.TimeoutExpired:
            print("Process did not terminate in time, killing the process now.")
            proc.kill()  # Forcefully kill the process if it doesn't terminate gracefully
            stop_button.config(state=tk.DISABLED)  # Ensure the stop button is disabled
        except Exception as e:
            print(f"Failed to stop AutoPilot: {e}")
            stop_button.config(state=tk.DISABLED)  # Ensure the stop button is disabled
    else:
        print("AutoPilot is not running.")
        stop_button.config(state=tk.DISABLED)  # Ensure the stop button is disabled


# Function to start the Lane Detection script
def start_lane_detection(start_button, stop_button):
    global lane_detection_process
    lane_detection_script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "carla_lane_detection_integration.py")

    if os.path.exists(lane_detection_script_path):
        try:
            lane_detection_process = subprocess.Popen(['python', lane_detection_script_path], shell=True)
            print("Lane Detection Started")
            update_status_label("LaneDetection", "Running")
            start_button.config(state=tk.DISABLED)  # Disable the start button after starting
            stop_button.config(state=tk.NORMAL)  # Enable the stop button after starting
        except Exception as e:
            print(f"Failed to start Lane Detection: {e}")
    else:
        print("Lane Detection script not found at the specified path.")

# Function to stop the Lane Detection script
def stop_lane_detection(start_button, stop_button):
    global lane_detection_process
    if lane_detection_process:
        try:
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                if proc.info['cmdline'] and 'carla_lane_detection_integration.py' in ' '.join(proc.info['cmdline']):
                    proc.terminate()  # Attempt to terminate the process gracefully
                    proc.wait(timeout=5)  # Wait for up to 5 seconds for the process to terminate
                    print("Lane Detection Stopped")
                    lane_detection_process = None
                    update_status_label("LaneDetection", "Stopped")
                    start_button.config(state=tk.NORMAL)  # Re-enable the start button after stopping
                    stop_button.config(state=tk.DISABLED)  # Disable the stop button after stopping
                    break
        except psutil.NoSuchProcess:
            print("Lane Detection process not found or already closed.")
        except psutil.TimeoutExpired:
            print("Process did not terminate in time, killing the process now.")
            proc.kill()  # Forcefully kill the process if it doesn't terminate gracefully
        except Exception as e:
            print(f"Failed to stop Lane Detection: {e}")
    else:
        print("Lane Detection is not running.")


# Function to continuously update the camera feed in the GUI
# Store the after ID for the update_frame loop


def update_frame():
    global cap, camera_active
    if not camera_active:
        # If the camera is not active, stop updating and exit
        return

    ret, frame = cap.read()
    if ret:
        frame = cv2.resize(frame, (640, 640))  # Resize frame for display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        camera_label.imgtk = imgtk
        camera_label.config(image=imgtk)

    # Schedule the next update only if camera is active
    if camera_active:
        camera_label.after(10, update_frame)  # Update the camera frame every 10 ms



# Function to blink the alert bar
def alert_blinking(bar, text, delay=500):
    def blink():
        current_color = bar.cget("background")
        bar.configure(background="red" if current_color == "SystemButtonFace" else "SystemButtonFace")
        bar.configure(text=text)  # Update text for alert bar
        bar.after(delay, blink)
    blink()


# Function to reset the alert label text to "Monitoring Attention"
def reset_alert_text():
    alert_label.configure(text="Monitoring Attention", bg="red", fg="black")
    alert_label.update_idletasks()

# Function to trigger alert in GUI based on detection type
def trigger_alert_in_gui(alert_type):
    if alert_type in ["drowsiness", "yawning"]:
        alert_label.configure(text="Stay Alert!", bg="white")
        play_alert_sound()
        # alert_blinking(alert_label, "Stay Alert!")
        
        # Schedule reset to default text "Monitoring Attention" after 2 seconds
        alert_label.after(1000, reset_alert_text)
    else:
        # Show default text if no alert condition is met
        reset_alert_text()

    # Force immediate update of the GUI element to reflect changes
    alert_label.update_idletasks()

# Load the facial landmark predictor
predictor_path = "shape_predictor_68_face_landmarks.dat"
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(predictor_path)

# Initialize the main window
root = tk.Tk()
root.title("ABCD4 Driver Monitoring System")
root.geometry("950x750")
root.configure(bg="lightgray")
root.resizable(False, False)

# Dictionary to store status labels
status_labels = {}

# Function to update status label
def update_status_label(task_name, status):
    if status == "Running":
        status_labels[task_name].config(text="Running", bg="green", fg="white")
    elif status == "Stopped":
        status_labels[task_name].config(text="Stopped", bg="lightcoral", fg="black")
    status_labels[task_name].update_idletasks()


# Top Frames for Title, Status, and Alert bars
title_frame = tk.Frame(root, bg="blue")
title_frame.pack(fill=tk.X)

status_frame = tk.Frame(root, bg="yellow")
status_frame.pack(fill=tk.X)

alert_frame = tk.Frame(root, bg="red")
alert_frame.pack(fill=tk.X)

# Title, Status, and Alert Labels
title_label = tk.Label(title_frame, text="ABCD4 Driver Monitoring System", font=("Helvetica", 16, "bold"), bg="blue", fg="white")
title_label.pack(padx=3, pady=3)

status_label = tk.Label(status_frame, text="Steering Behaviour Status", font=("Helvetica", 10), bg="yellow", fg="black")
status_label.pack(padx=1, pady=1)

alert_label = tk.Label(alert_frame, text="Driver Attention Status", font=("Helvetica", 12), bg="red", fg="black")
alert_label.pack(padx=1, pady=1)

# Main Frame for layout
main_frame = tk.Frame(root, bg="lightgray")
main_frame.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

# Left Frame for Controls and Metrics
controls_metrics_frame = tk.Frame(main_frame, bg="lightgray")
controls_metrics_frame.grid(row=0, column=0, sticky="n")

# Right Frame for Camera
camera_frame = tk.Frame(main_frame, bg="gray", width=640, height=640)
camera_frame.grid(row=0, column=1, padx=1, pady=1)

# Define the camera label inside the camera_frame to display the camera feed
camera_label = tk.Label(camera_frame, bg="gray", width=640, height=640)
camera_label.pack(padx=5, pady=5)

def monitor_manual_steering_with_gui_alert():
    # Monitor the steering angle and update the existing alert_label if a deviation is detected.
    global lane_detection_active
    lane_detection_active = True  # Activate lane deviation detection

    while lane_detection_active:
        steering_angle = get_vehicle_steering_angle()  # Fetch current steering angle
        if abs(steering_angle) > 0.2:  # Deviation threshold example
            status_label.config(text="Lane Deviation Alert! Steering angle: {:.2f}".format(steering_angle), fg="red")
            # Optionally, add a beep sound or audio alert here
            winsound.Beep(1000, 500)  # Frequency and duration of the beep
        else:
            status_label.config(text="Steering Status: Normal", fg="green")
        
        time.sleep(0.1)  # Check every 100 ms

# Function to create each control section with labels, start/stop buttons, and status indicators in a single row
def create_control_section(parent, label_text, start_command, stop_command):
    section_frame = tk.Frame(parent, bg="lightgray")
    section_frame.pack(pady=4, anchor="w")

    # Create Label, Start Button, Stop Button, and Status Box in a single row
    label = tk.Label(section_frame, text=label_text, font=("Helvetica", 10, "bold"), bg="lightgray", width=13, anchor="w")
    label.grid(row=0, column=0, padx=1)

    start_button = tk.Button(section_frame, text="START", width=5, bg="lightgreen")
    stop_button = tk.Button(section_frame, text="STOP", width=4, bg="lightcoral", state=tk.DISABLED)

    # Assign the commands with buttons passed to the functions
    start_button.config(command=lambda: start_command(start_button, stop_button))
    stop_button.config(command=lambda: stop_command(start_button, stop_button))

    start_button.grid(row=0, column=1, padx=3)
    stop_button.grid(row=0, column=2, padx=3)

    # Create a Status Label and add it to the status_labels dictionary
    status_label = tk.Label(section_frame, text="Status", font=("Helvetica", 10), bg="white", width=15, relief="sunken")
    status_label.grid(row=0, column=3, padx=3)
    status_labels[label_text] = status_label  # Store the label for later updates

# Creating control sections for each feature with actual functions
create_control_section(controls_metrics_frame, "DrowsyDetection", start_drowsiness_detection, stop_drowsiness_detection)
create_control_section(controls_metrics_frame, "CarlaServer", start_carla_server, stop_carla_server)
create_control_section(controls_metrics_frame, "ManualControl", start_manual_control, stop_manual_control)
#create_control_section(controls_metrics_frame, "AutoPilot",  start_auto_pilot, stop_auto_pilot)
create_control_section(controls_metrics_frame, "LaneDetection", start_lane_detection, stop_lane_detection)

# Metrics Section for displaying real-time metrics
metrics_frame = tk.Frame(controls_metrics_frame, bg="lightgray", relief="solid", bd=2)
metrics_frame.pack(fill="both", pady=30, padx=10)

# Title for the Metrics Box
metrics_title = tk.Label(metrics_frame, text="Real-time Metrics", font=("Helvetica", 12, "bold"), bg="lightgray", fg="black")
metrics_title.pack(anchor="n", pady=(5, 10))  # Add some padding for spacing


# Metrics Labels
metrics = {
    "Camera Status": "Disconnected",  # Initial status for the camera
    "Eye Aspect Ratio (EAR)": "--",
    "Left Eye Status": "--",
    "Right Eye Status": "--",
    "Mouth Status": "--",
    "Head Tilt Angle": "--",
    "Blink Rate": "--",
    "PERCLOS": "--",
    "Facial Emotion": "--"
}

metrics_labels = {}
for metric, initial_value in metrics.items():
    # Create a row frame for each metric
    row_frame = tk.Frame(metrics_frame, bg="lightgray")
    row_frame.pack(fill="x", anchor="w", pady=2)

    # Label for the metric name (left column)
    label = tk.Label(row_frame, text=metric, font=("Helvetica", 10, "bold"), bg="lightgray", anchor="w", width=20)
    label.pack(side="left")

    # Label for the metric value (right column)
    value_label = tk.Label(row_frame, text=initial_value, font=("Helvetica", 10), bg="lightgray", anchor="w", width=10)
    value_label.pack(side="left")
    
    # Store the value label in the dictionary to update it later
    metrics_labels[metric] = value_label

# Function to update camera status dynamically
def update_camera_status(is_connected):
    status_text = "Connected" if is_connected else "Disconnected"
    metrics_labels["Camera Status"].config(text=status_text)
    metrics_labels["Camera Status"].config(fg="green" if is_connected else "red")


# Function to update metrics in real time
def update_metrics():
    global cap, camera_active
    if not camera_active or cap is None or not cap.isOpened():
        # Set metrics to "Not Capturing" if the camera is unavailable
        metrics_labels["Eye Aspect Ratio (EAR)"].config(text="Not Capturing")
        metrics_labels["Left Eye Status"].config(text="Not Capturing")
        metrics_labels["Right Eye Status"].config(text="Not Capturing")
        metrics_labels["Mouth Status"].config(text="Not Capturing")
        metrics_labels["Head Tilt Angle"].config(text="Not Capturing")
        metrics_labels["Blink Rate"].config(text="Not Capturing")
        metrics_labels["PERCLOS"].config(text="Not Capturing")
        metrics_labels["Facial Emotion"].config(text="Not Capturing")
        return  # Exit if the camera is not active or available

    try:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from camera.")
            return
        

        # Convert the frame to RGB for processing
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face_mesh.process(image_rgb)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # Calculate and update EAR and eye status
            left_eye_open, right_eye_open = detect_eyes_open_or_closed(face_landmarks)
            ear = eye_aspect_ratio(face_landmarks)
            metrics_labels["Eye Aspect Ratio (EAR)"].config(text=f": {ear:.2f}")
            metrics_labels["Left Eye Status"].config(text=f": {'Open' if left_eye_open else 'Closed'}")
            metrics_labels["Right Eye Status"].config(text=f": {'Open' if right_eye_open else 'Closed'}")

            # Calculate and update mouth status
            mouth_open = detect_mouth_open(face_landmarks)
            metrics_labels["Mouth Status"].config(text=f": {'Open' if mouth_open else 'Closed'}")

            # Calculate and update head tilt
            head_tilt = detect_head_tilt(face_landmarks)
            metrics_labels["Head Tilt Angle"].config(text=f": {head_tilt}")

            # Calculate and update blink rate and PERCLOS
            blink_rate, perclos = calculate_blink_rate_and_perclos(left_eye_open, right_eye_open)
            metrics_labels["Blink Rate"].config(text=f": {blink_rate:.2f}")
            metrics_labels["PERCLOS"].config(text=f": {perclos:.2f}%")

            # Detect emotion
            emotion = detect_emotion(image_rgb, face_landmarks)
            metrics_labels["Facial Emotion"].config(text=f": {emotion}")

        else:
            print("No face detected.")
            # Set metrics to "Not Capturing" if no face is detected (optional)

    except Exception as e:
        print(f"Error in update_metrics: {e}")

    # Schedule the next update in 200 ms
    root.after(200, update_metrics)




# Start updating the metrics
update_metrics()


# Exit Button at the bottom of the metrics panel
exit_button = tk.Button(controls_metrics_frame, text="EXIT", width=20, bg="red", fg="white", font=("Helvetica", 12, "bold"), command=root.quit)
exit_button.pack(pady=20, side="bottom")

# Time Label positioned at the bottom of the Camera Frame
time_label = tk.Label(camera_frame, font=("Helvetica", 10), bg="gray", fg="white")
time_label.place(relx=0.5, rely=0.95, anchor="center")

def update_time():
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")
    time_label.config(text=current_time)
    time_label.after(1000, update_time)

update_time()
update_frame()

# Start the Tkinter main loop
root.mainloop()
cap.release()
cv2.destroyAllWindows()
