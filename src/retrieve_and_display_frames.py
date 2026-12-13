# retrieve_and_display_frames.py

import os
import pymongo
import cv2
import numpy as np
from security_utils import decrypt_frame, generate_frame_hash
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# MongoDB credentials and connection
MONGO_USER = os.getenv("MONGO_USER")
MONGO_PASSWORD = os.getenv("MONGO_PASSWORD")
MONGO_CLUSTER = os.getenv("MONGO_CLUSTER")

connection_string = f"mongodb+srv://{MONGO_USER}:{MONGO_PASSWORD}@{MONGO_CLUSTER}/?retryWrites=true&w=majority&ssl=true"
client = pymongo.MongoClient(connection_string)
db = client['ABCD4']
collection = db['Frames']

# Create the folder for saving decrypted frames
output_folder = "decrypted_frames"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

def retrieve_and_display_frames():
    """
    Retrieve frames from MongoDB, decrypt them, display, and save each decrypted frame as an image.
    """
    # Retrieve all documents, ordered by timestamp (oldest first)
    frames = collection.find({}, {"frame_data": 1, "frame_hash": 1, "timestamp": 1}).sort("timestamp", pymongo.ASCENDING).limit(10)


    for i, frame_doc in enumerate(frames, start=1):
        # Extract encrypted frame data and stored hash
        encrypted_data = frame_doc['frame_data']
        stored_hash = frame_doc['frame_hash']

        # Decrypt the frame
        try:
            decrypted_frame_bytes = decrypt_frame(encrypted_data)
            print(f"Decryption successful. Decrypted data length: {len(decrypted_frame_bytes)} for frame {i}")

            # Verify data integrity using the hash
            if generate_frame_hash(decrypted_frame_bytes) != stored_hash:
                print("Data integrity verification failed for frame at timestamp:", frame_doc['timestamp'])
                continue

            # Decode the byte data back into an image
            frame_np_array = np.frombuffer(decrypted_frame_bytes, dtype=np.uint8)
            frame = cv2.imdecode(frame_np_array, cv2.IMREAD_COLOR)

            # Check if decoding was successful
            if frame is not None:
                # Save the frame to the output folder
                frame_filename = os.path.join(output_folder, f"decrypted_frame_{i}.jpg")
                cv2.imwrite(frame_filename, frame)
                print(f"Decrypted image saved as '{frame_filename}'")

                # Display the frame
                cv2.imshow("Decrypted Frame", frame)
                if cv2.waitKey(100) & 0xFF == ord('q'):  # Press 'q' to exit
                    break
            else:
                print(f"Failed to decode frame {i}.")
        except Exception as e:
            print("Error decrypting frame:", e)

    cv2.destroyAllWindows()

# Run the retrieval and display function
retrieve_and_display_frames()
