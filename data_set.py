import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class ImageDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.images = []
        for f in os.listdir(image_dir):
            base_name = os.path.splitext(f)[0]

            # Try to find a mask with any valid extension
            for ext in [".png", ".jpg", ".jpeg"]:
                mask_path = os.path.join(mask_dir, base_name + ext)
                if os.path.exists(mask_path):
                    self.images.append((f, base_name + ext))
                    break

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name, mask_name = self.images[idx]
        image_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = np.array(Image.open(image_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        mask[mask == 255.0] = 1.0

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask