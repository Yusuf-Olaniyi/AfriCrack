# mala/datasets/dataset.py
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

class AfriCrackDataset(Dataset):
    """
    A custom dataset class for loading crack images and segmentation masks
    and applying synchronized transformations with an image processor.
    """
    def __init__(self, root_dir, image_processor, file_list, transform=None):
        self.root_dir = root_dir
        self.image_processor = image_processor
        self.transform = transform
        self.images = file_list
        self.img_dir = os.path.join(self.root_dir, "images")
        self.mask_dir = os.path.join(self.root_dir, "masks")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        image_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name.replace(".jpg", ".png"))

        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        encoded_inputs = self.image_processor(image, mask, return_tensors="pt")

        for k, v in encoded_inputs.items():
            encoded_inputs[k].squeeze_()
