import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.prepare_data import read_image


class CropDataset(Dataset):
    """Leaf crops made by prepare_data.py, sorted by object id."""

    def __init__(self, crops_dir, split, transform):
        self.crops_dir = Path(crops_dir)
        with open(self.crops_dir / f"{split}.csv", newline="") as f:
            self.rows = sorted(csv.DictReader(f), key=lambda r: r["object_id"])
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(self.crops_dir / row["crop_path"])
        return {
            "image": self.transform(image),
            "target": int(row["target_index"]),
            "index": index,
            "origin": row["origin"],
            "source_id": row["source_id"],
            "object_id": row["object_id"],
        }


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
