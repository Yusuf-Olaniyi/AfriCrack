import os
import numpy as np
from PIL import Image
from roboflow import Roboflow
import cv2
from torch.utils.data import Dataset

def download_and_convert_dataset(api_key, workspace, project_name, version_num=1):
    """
    Downloads a Roboflow dataset and converts YOLOv8 polygon labels
    into segmentation masks.
    """
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    version = project.version(version_num)
    dataset_path = version.download("yolov8").location


    image_dir = os.path.join(dataset_path, "train", "images")
    label_dir = os.path.join(dataset_path, "train", "labels")
    mask_dir = os.path.join(dataset_path, "train", "masks")
    os.makedirs(mask_dir, exist_ok=True)

    train_dir = os.path.join(dataset_path, "train") # Corrected variable name
    img_dir = os.path.join(train_dir, "images") # Corrected variable name
    lbl_dir = os.path.join(train_dir, "labels") # Corrected variable name
    # return img_dir, lbl_dir # Removed incorrect return statement

    print("Creating segmentation masks from YOLOv8 labels...")
    for img_file in os.listdir(image_dir):
        if img_file.endswith(('.jpg', '.jpeg', '.png')):
            image_path = os.path.join(image_dir, img_file)
            # Use os.path.splitext for robust filename splitting and access the filename part
            base_filename, _ = os.path.splitext(img_file)
            label_path = os.path.join(label_dir, base_filename + ".txt")

            if os.path.exists(label_path):
                with Image.open(image_path) as img:
                    w, h = img.size

                mask = np.zeros((h, w), dtype=np.uint8)

                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 7:
                            continue

                        coords = np.array([float(x) for x in parts[1:]]).reshape(-1, 2)
                        coords[:, 0] *= w
                        coords[:, 1] *= h
                        polygon = coords.astype(np.int32)
                        cv2.fillPoly(mask, [polygon], 1)

                # Construct the output mask filename correctly
                out_name = base_filename + ".png"
                cv2.imwrite(os.path.join(mask_dir, out_name), mask)

    print(f"Masks created successfully and saved to {mask_dir}")

    return dataset_path