"""Subprocess test runner that stubs torchvision.datasets.CIFAR10 with synthetic data."""
import os
import runpy
import sys
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.datasets


class SyntheticCIFAR10(Dataset):
    """Deterministic in-memory CIFAR-10-shaped dataset (no network download)."""

    def __init__(self, root, train=True, transform=None, target_transform=None, download=False):
        self.transform = transform
        self.target_transform = target_transform
        n = 1024 if train else 256
        rng = np.random.RandomState(1234 if train else 5678)
        self.data = rng.randint(0, 256, size=(n, 32, 32, 3), dtype=np.uint8)
        self.targets = [int(i % 10) for i in range(n)]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        img = Image.fromarray(self.data[idx])
        target = self.targets[idx]
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    torchvision.datasets.CIFAR10 = SyntheticCIFAR10
    script_path = os.path.abspath(sys.argv[1])
    sys.argv = [script_path] + sys.argv[2:]
    runpy.run_path(script_path, run_name="__main__")


if __name__ == "__main__":
    main()
