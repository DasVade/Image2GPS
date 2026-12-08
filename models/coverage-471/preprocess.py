"""Course CSV contract: one RGB input per row in the original order."""
import csv
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torchvision import transforms

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def prepare_data(csv_path):
    path = Path(csv_path)
    inputs, targets = [], []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        def column(names):
            return next(name for name in names if name in reader.fieldnames)
        image_col = column(("file_name", "image_path", "filepath", "image", "path"))
        lat = column(("Latitude", "latitude", "lat"))
        lon = column(("Longitude", "longitude", "lon"))
        for row in reader:
            with Image.open(path.parent / row[image_col]) as image:
                inputs.append(TRANSFORM(ImageOps.exif_transpose(image).convert("RGB")))
            targets.append([float(row[lat]), float(row[lon])])
    return inputs, torch.tensor(targets, dtype=torch.float64).reshape(-1, 2)
