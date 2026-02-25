import os
import cv2
import torch
from torch.utils.data import Dataset


class Pix2PixDataset(Dataset):
    def __init__(self, root, size=256):
        self.files = sorted(os.listdir(root))
        self.root = root
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = os.path.join(self.root, self.files[idx])
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        h, w, _ = img.shape
        w2 = w // 2

        A = img[:, :w2]
        B = img[:, w2:]

        A = cv2.resize(A, (self.size, self.size))
        B = cv2.resize(B, (self.size, self.size))

        A = torch.from_numpy(A).permute(2, 0, 1).float() / 127.5 - 1
        B = torch.from_numpy(B).permute(2, 0, 1).float() / 127.5 - 1

        return A, B