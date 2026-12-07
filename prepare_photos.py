"""Build a metadata-free image cache from the supplied labels and photo archives."""
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps
import pillow_heif

CACHE = Path("experiment")
PHOTOS = CACHE / "photos"

def coordinate(gps, key, directions):
    ref = gps.get(key)
    if isinstance(ref, bytes):
        ref = ref.decode().rstrip("\0")
    if ref not in directions:
        raise ValueError("unknown hemisphere")
    d, m, s = map(float, gps[key + 1])
    if not (0 <= m < 60 and 0 <= s < 60 and 0 <= d + m / 60 + s / 3600 <= (90 if key == 1 else 180)):
        raise ValueError("invalid DMS")
    return (d + m / 60 + s / 3600) * (1 if ref == directions[0] else -1)

def build():
    pillow_heif.register_heif_opener()
    PHOTOS.mkdir(parents=True, exist_ok=True)
    rows, seen, counts = [], set(), Counter()

    def add(data, source, name, label=None):
        with Image.open(data) as image:
            exif = image.getexif()
            gps = exif.get_ifd(34853) if 34853 in exif else {}
            if label is None:
                if not all(k in gps for k in (1, 2, 3, 4)):
                    counts[(source, "missing_gps")] += 1
                    return
                label = coordinate(gps, 1, "NS"), coordinate(gps, 3, "EW")
            rgb = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            pixels = np.asarray(rgb)
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            if digest in seen:
                counts[(source, "duplicate_pixels")] += 1
                return
            seen.add(digest)
            path = PHOTOS / (digest[:20] + ".png")
            Image.fromarray(pixels).save(path, compress_level=1)
            bearing = gps.get(17)
            rows.append(dict(file_name=str(path), Latitude=label[0], Longitude=label[1], source=source,
                             original=name, brightness=round(float(np.asarray(rgb.convert("L")).mean()), 2),
                             bearing=float(bearing) if bearing is not None else "", bearing_ref=gps.get(16,""),
                             taken=str(exif.get_ifd(34665).get(36867,"")) if 34665 in exif else ""))
            counts[(source, "usable")] += 1

    course = next(Path(".").glob("train-*/train/metadata.csv"))
    with course.open() as f:
        for row in csv.DictReader(f):
            add(course.parent / row["file_name"], "course", row["file_name"], (float(row["Latitude"]),float(row["Longitude"])))
    archives = [p for p in sorted(Path("图片").glob("*.zip"))
                if p.name.startswith("iCloud") or "060352Z" in p.name or "061214Z" in p.name]
    for archive in archives:
        with ZipFile(archive) as z:
            for entry in sorted(z.namelist()):
                if Path(entry).suffix.lower() in (".jpg",".jpeg",".heic") and "__MACOSX" not in entry:
                    add(io.BytesIO(z.read(entry)), archive.stem, entry)
        print(archive.name, {k[1]:v for k,v in counts.items() if k[0] == archive.stem}, flush=True)
    with (CACHE / "inventory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (CACHE / "counts.json").write_text(json.dumps([dict(source=s,status=k,count=n) for (s,k),n in counts.items()],indent=2,ensure_ascii=False))

if __name__ == "__main__":
    build()
