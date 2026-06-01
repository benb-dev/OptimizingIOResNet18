import os
from torch.utils.data import Dataset
from PIL import Image


class XBDFastDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        """
        Args:
            root_dir: Path to the folder containing class_0, class_1, class_2, class_3 subfolders.
            transform: Optional torchvision transforms to apply to each image.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        for label in range(4):
            class_dir = os.path.join(root_dir, f"class_{label}")
            if not os.path.exists(class_dir):
                print(f"Warning: {class_dir} not found.")
                continue

            files = [f for f in os.listdir(class_dir) if f.endswith(".png")]
            for fname in files:
                self.samples.append((os.path.join(class_dir, fname), label))

        print(f"Dataset initialized with {len(self.samples)} patches.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        return img, label
