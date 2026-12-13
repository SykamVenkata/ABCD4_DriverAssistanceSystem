# carla_lane_detection_integration.py

import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from model import UNet  # Assuming the UNet class is in a file named model.py
import carla  # Import CARLA library

def process_frame(frame, model, transform):
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    input_tensor = transform(pil_image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
    
    mask = output.squeeze().cpu().numpy()
    mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    inverted_mask = 1 - mask
    green_overlay = np.zeros_like(frame)
    green_overlay[:, :, 1] = 255  # Green channel
    
    mask_3d = np.stack([inverted_mask, inverted_mask, inverted_mask], axis=2)
    green_mask = (mask_3d * green_overlay).astype(np.uint8)
    alpha = 0.9
    result = cv2.addWeighted(frame, 1, green_mask, alpha, 0)
    
    return result

def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(30.0)
    world = client.get_world()

    blueprint_library = world.get_blueprint_library()
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', '1280')  # Match resolution to manual_control.py
    camera_bp.set_attribute('image_size_y', '720')
    camera_bp.set_attribute('fov', '110')  # Match field of view

    vehicles = world.get_actors().filter('vehicle.*')
    if len(vehicles) == 0:
        vehicle_bp = blueprint_library.filter('vehicle.*')[0]
        spawn_point = world.get_map().get_spawn_points()[0]
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        print("Vehicle spawned successfully.")
    else:
        vehicle = vehicles[0]
        print("Using existing vehicle in the CARLA world.")

    # Use the same camera transform and attachment as manual_control.py for driving view
    camera_transform = carla.Transform(carla.Location(x=-2.0, y=0.0, z=2.0), carla.Rotation(pitch=8.0))
    camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle, attachment_type=carla.AttachmentType.SpringArm)

    model = UNet(in_channels=3, out_channels=1)
    model.load_state_dict(torch.load('best_unet_lane_detection.pth', map_location=torch.device('cpu'))['model_state_dict'])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])

    def process_image(image):
        frame = np.array(image.raw_data).reshape((image.height, image.width, 4))[:, :, :3]
        result_frame = process_frame(frame, model, transform)
        cv2.imshow('Lane Detection', result_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return

    camera.listen(lambda image: process_image(image))

    try:
        while True:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

