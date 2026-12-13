# lane_deviation_detection.py

import carla
import time
import cv2
from playsound import playsound
import threading
import random

# Function to detect lanes using the pre-trained model
def detect_lanes_with_model(frame):
    # Preprocess the frame for lane model input (resize, normalize, etc.)
    processed_frame = cv2.resize(frame, (160, 80))  # Example size for the model
    processed_frame = processed_frame / 255.0  # Normalize to [0, 1]
    processed_frame = np.expand_dims(processed_frame, axis=0)  # Add batch dimension

    # Predict lane positions using the lane detection model
    lane_prediction = lane_model.predict(processed_frame)[0]

    # Process the model output to get lane lines (or any other visual cue you want)
    # Example: Overlay lane predictions as lines or dots on the frame
    lane_lines = lane_prediction.reshape((80, 160))  # Reshape to the original image size
    lane_lines = (lane_lines > 0.5).astype(np.uint8)  # Thresholding to get binary lane lines

    # Resize to match the original frame size
    lane_lines = cv2.resize(lane_lines, (frame.shape[1], frame.shape[0]))

    # Convert to 3-channel image to overlay on original frame
    lane_lines_colored = cv2.cvtColor(lane_lines * 255, cv2.COLOR_GRAY2BGR)

    # Overlay the lane lines on the original frame
    combined_frame = cv2.addWeighted(frame, 0.8, lane_lines_colored, 0.2, 0)
    
    return combined_frame

# Function to start object detection, lane deviation, and display results on GUI
def process_frame():
    while True:
        # Capture frame from CARLA (update with actual frame capture logic)
        frame = get_frame_from_carla()  # Ensure this function retrieves the correct frame

        # Perform lane detection using the pre-trained model
        frame = detect_lanes_with_model(frame)

        # Check lane deviation (assuming logic remains the same)
        vehicle_position = get_vehicle_position()  # Placeholder for actual position data
        lane_center_position = get_lane_center_position()  # Placeholder for lane data
        lane_status, deviation_distance = detect_lane_deviation(vehicle_position, lane_center_position)

        # Check and trigger alerts if needed
        frame = check_for_alerts(lane_status, frame)

        # Display frame in camera feed (Tkinter window)
        img = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        camera_frame.config(image=img)
        camera_frame.image = img

        # Call this function repeatedly
        camera_frame.after(10, process_frame)

# Function to detect lane deviation based on the vehicle's position and lane center
def detect_lane_deviation(vehicle_position, lane_center_position):
    # Calculate the distance between the vehicle's position and the lane center
    deviation_distance = abs(vehicle_position - lane_center_position)
    lane_status = "Within Lane" if deviation_distance < 0.5 else "Lane Deviation Detected"
    return lane_status, deviation_distance

# Function to play an audio alert when lane deviation is detected
def play_audio_alert():
    playsound("alert_tone.mp3")

# Trigger the audio alert using a separate thread to avoid blocking the main process
def trigger_audio_alert():
    threading.Thread(target=play_audio_alert).start()

# Function to display visual alerts on the frame and trigger audio alerts if lane deviation is detected
def check_for_alerts(lane_status, frame):
    if lane_status == "Lane Deviation Detected":
        # Display the lane deviation alert text on the frame
        cv2.putText(frame, "Lane Deviation Detected!", (200, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        # Trigger the audio alert
        trigger_audio_alert()
    return frame

# Function to connect to the CARLA server and retrieve the vehicle's steering angle
def get_vehicle_steering_angle():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)

    # Connect to the world in CARLA and get the vehicle actor
    world = client.get_world()
    vehicle = world.get_actors().filter('vehicle.*')[0]  # Assuming the first vehicle is the one being controlled

    # Get the vehicle's current control (steering, throttle, brake, etc.)
    control = vehicle.get_control()
    steering_angle = control.steer  # Steer value between -1.0 and 1.0

    return steering_angle

# Function to monitor lane deviation with a zig-zag, erratic steering pattern
def monitor_manual_steering():
    global lane_detection_active
    lane_detection_active = True  # Ensure lane detection is active
    frame_number = 0  # Variable to track frames

    # Define zig-zag steering pattern (alternating sharp left and right turns)
    steering_pattern = [0.3, -0.3, 0.25, -0.25, 0.35, -0.35]  # Example pattern for erratic behavior
    pattern_index = 0

    while lane_detection_active:
        # Oscillate steering angle to create zig-zag pattern
        steering_angle = steering_pattern[pattern_index]
        pattern_index = (pattern_index + 1) % len(steering_pattern)

        # Simulate random erratic behavior by varying the angle slightly
        steering_angle += random.uniform(-0.05, 0.05)  # Add small random variation

        # Simulate lane detection and check for lane deviation
        if abs(steering_angle) > 0.2:  # Threshold for lane deviation
            print("Lane Deviation Alert! Steering angle:", steering_angle)
            # Integrate this with GUI or other alert mechanisms if needed

        # Delay to simulate real-time behavior
        time.sleep(0.1)  # Adjust delay to control the frequency of zig-zag movements

    print("Lane Deviation Monitoring Stopped.")

