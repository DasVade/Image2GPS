"""Rebuild the image-only training inputs from the team's published ZIP splits."""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image, ImageOps


def read_csv(handle):
    return list(csv.DictReader(handle))


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def prepare(archives, course_csv, output):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    seen = set()
    splits = {"train": "train.zip", "val": "validation.zip", "test": "test.zip"}
    with TemporaryDirectory(dir=output, prefix=".import-") as temp:
        stage = Path(temp)
        (stage / "photos").mkdir()

        def add(image, row, split, source):
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            if rgb.size != (224, 224):
                rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
            name = hashlib.sha256(rgb.tobytes()).hexdigest()[:20] + ".png"
            if name in seen:
                raise ValueError(f"Duplicate image across input records: {name}")
            seen.add(name)
            lat, lon = float(row["Latitude"]), float(row["Longitude"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError(f"Invalid latitude/longitude for {name}")
            Image.frombytes("RGB", rgb.size, rgb.tobytes()).save(stage / "photos" / name, compress_level=1)
            records.append(dict(file_name=str(output / "photos" / name), Latitude=lat, Longitude=lon,
                                split=split, source=source, region="east" if lon >= -75.1912 else "west"))

        with course_csv.open(encoding="utf-8-sig", newline="") as handle:
            for row in read_csv(handle):
                with Image.open(course_csv.parent / row["file_name"]) as image:
                    add(image, row, "train", "course")
        for split, archive in splits.items():
            with ZipFile(archives / archive) as zipped:
                with zipped.open("metadata.csv") as raw:
                    rows = read_csv(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
                for row in rows:
                    with zipped.open(row["file_name"]) as raw, Image.open(raw) as image:
                        add(image, row, split, "team")

        fields = ["file_name", "Latitude", "Longitude"]
        for split in splits:
            rows = [dict(row, file_name=str(Path(row["file_name"]).relative_to(output))) for row in records if row["split"] == split]
            write_csv(stage / f"{split}.csv", rows, fields)
        write_csv(stage / "manifest.csv", records, fields + ["split", "source", "region"])
        (output / "photos").mkdir(exist_ok=True)
        for path in (stage / "photos").iterdir():
            os.replace(path, output / "photos" / path.name)
        for name in ["train.csv", "val.csv", "test.csv", "manifest.csv"]:
            os.replace(stage / name, output / name)
    print(", ".join(f"{s}: {sum(row['split'] == s for row in records)} photos" for s in splits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Folder with the three ZIPs from final_model_data")
    parser.add_argument("--course-csv", type=Path, required=True, help="Course starter train/metadata.csv")
    parser.add_argument("--output", type=Path, default=Path("experiment"))
    args = parser.parse_args()
    prepare(args.archives, args.course_csv, args.output)
