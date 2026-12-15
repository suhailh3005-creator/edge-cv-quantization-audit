"""Download Imagenette-160 and derive its ImageNet output-index mapping."""

import argparse
import csv
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from torchvision.models import ResNet18_Weights

from benchmark import build_aligned_samples


IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
IMAGENETTE_CLASSES = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}


def normalize(text):
    return " ".join(text.casefold().replace("_", " ").split())


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract(archive, destination):
    root = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Archive member escapes destination: {member.name}")
        tar.extractall(root, filter="data")


def generate_class_index(val_dir, output_path):
    weights = ResNet18_Weights.DEFAULT
    categories = weights.meta["categories"]
    category_aliases = {}
    for index, category in enumerate(categories):
        for alias in category.split(","):
            category_aliases.setdefault(normalize(alias), []).append(index)

    folders = {path.name for path in val_dir.iterdir() if path.is_dir()}
    if folders != set(IMAGENETTE_CLASSES):
        raise ValueError(
            f"Expected Imagenette validation synsets {sorted(IMAGENETTE_CLASSES)}, "
            f"found {sorted(folders)}"
        )

    class_index = {}
    for synset, imagenette_label in IMAGENETTE_CLASSES.items():
        matches = category_aliases.get(normalize(imagenette_label), [])
        if len(matches) != 1:
            raise ValueError(f"Could not uniquely match Imagenette label {imagenette_label!r} to weights")
        index = matches[0]
        class_index[str(index)] = {"synset": synset, "label": categories[index]}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(class_index, indent=2) + "\n", encoding="utf-8")
    return class_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, default=Path("data/imagenette2-160.tgz"))
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--class-index-json", type=Path,
                        default=Path("data/imagenette_class_index.json"))
    parser.add_argument("--verify-samples", type=int, default=20)
    parser.add_argument("--alignment-report", type=Path,
                        default=Path("results/imagenette_alignment_check.csv"))
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {IMAGENETTE_URL} to {args.archive}")
        urllib.request.urlretrieve(IMAGENETTE_URL, args.archive)
    print(f"Archive SHA-256: {sha256_file(args.archive)}")

    extracted_root = args.root / "imagenette2-160"
    val_dir = extracted_root / "val"
    if not val_dir.is_dir():
        safe_extract(args.archive, args.root)
    split_dir = extracted_root / args.split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Expected split directory {split_dir}")
    class_index = generate_class_index(val_dir, args.class_index_json)
    aligned, description = build_aligned_samples(
        split_dir, ResNet18_Weights.DEFAULT.meta["categories"], args.class_index_json,
        args.verify_samples, seed=42
    )
    args.alignment_report.parent.mkdir(parents=True, exist_ok=True)
    with args.alignment_report.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("image", "synset", "class_index", "category"))
        writer.writeheader()
        for path, index in aligned:
            synset = path.parent.name
            writer.writerow({"image": str(path), "synset": synset, "class_index": index,
                             "category": ResNet18_Weights.DEFAULT.meta["categories"][index]})
    image_count = sum(1 for folder in split_dir.iterdir() if folder.is_dir()
                      for path in folder.rglob("*") if path.is_file())
    print(f"Wrote {len(class_index)} validated ImageNet class mappings to {args.class_index_json}")
    print(f"Verified {len(aligned)} sample labels: {description}; report: {args.alignment_report}")
    print(f"{args.split} images: {image_count}; data directory: {split_dir}")


if __name__ == "__main__":
    main()
