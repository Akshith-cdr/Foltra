import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_classes(path):
    with open(path) as f:
        return json.load(f)["shared_classes"]


def load_label_mapping(path):
    with open(path) as f:
        data = json.load(f)
    classes = data["shared_classes"]
    return {
        row["original_label"]: (row["mapped_label"], row["status"], classes.index(row["mapped_label"]))
        for row in data["plantdoc_mappings"]
    }


def set_seed(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def get_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(value, f, indent=2)
