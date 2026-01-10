import os
from torch.utils.data import Dataset
from PIL import Image


class ImageDataset(Dataset):
    """Dataset that loads images from a directory organized by class folders."""
    def __init__(self, root, transform=None):
        self.samples = []
        self.transform = transform
        
        # Get all class folders and sort them numerically
        class_folders = []
        for item in os.listdir(root):
            class_path = os.path.join(root, item)
            if os.path.isdir(class_path):
                try:
                    label = int(item)
                    class_folders.append((label, class_path))
                except ValueError:
                    continue
        
        # Sort by label to ensure consistent ordering
        class_folders.sort(key=lambda x: x[0])
        
        # Collect all image paths with their labels
        for label, class_path in class_folders:
            # Get all image files in this class folder
            for filename in sorted(os.listdir(class_path)):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.JPEG', '.JPG', '.PNG')):
                    img_path = os.path.join(class_path, filename)
                    self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label
