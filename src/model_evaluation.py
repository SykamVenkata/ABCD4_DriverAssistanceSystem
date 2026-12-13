import os
import torch
from ultralytics import YOLO
import torchvision

# Set device to CPU if CUDA is not working
device = 'cpu'  # Force CPU usage, change this to 'cuda' if you want to use GPU

# Ensure that the model path and data path are correct
model_path = os.getenv("YOLO_WEIGHTS", "weights/best.pt")
data_path = 'dataset.yaml'  # Make sure this path is correct

# Load the model
model = YOLO(model_path).to(device)

# If you're using AMP (Automatic Mixed Precision) and it's causing issues, disable it:
# model = model.float()  # Disable AMP (use full precision) if necessary

# Ensure the model is in evaluation mode
model.eval()

# Check the PyTorch and torchvision versions (ensure they are compatible)
print("PyTorch Version:", torch.__version__)
print("Torchvision Version:", torchvision.__version__)

# Load a batch of images for evaluation
# Replace this with actual loading code for your image dataset
# For example:
# image = load_image_function(image_path)  # Your image loading code

# Here we'll assume `image` is loaded and preprocessed correctly
# Perform inference on the image
with torch.no_grad():
    predictions = model(image)

# Post-processing and NMS: If you face issues with CUDA NMS, you can manually ensure the fallback to CPU
# You can also disable NMS if you want to debug further
try:
    results = predictions[0].boxes.data  # Get boxes after NMS
except Exception as e:
    print(f"Error with NMS: {str(e)}")
    # Handle NMS error here: fallback to CPU or debug further
    
# Calculate performance metrics (if any)
# This can include calculations like accuracy, precision, recall, etc.
# Update based on your specific task
total = len(predictions)
correct = 0

for pred, label in zip(predictions, labels):  # Assuming 'labels' is a list of ground truth values
    predicted_class = torch.argmax(pred)  # Get predicted class from the model output
    if predicted_class == label:
        correct += 1

accuracy = (correct / total) * 100
print(f"Accuracy: {accuracy:.2f}%")

# If you want to visualize or save the predictions, you can use the following code
# This requires OpenCV or similar library for image handling
# Save or visualize results here if needed, for example:
# cv2.imwrite("output_image.jpg", output_image)
