"""Create reproducible train/validation manifests for the D-Fire YOLO dataset."""
from pathlib import Path
from random import Random


# Use the ASCII junction created by Codex so Ultralytics handles manifests
# consistently even though the original data directory contains Chinese text.
ROOT = Path(r"G:\dfire")
IMAGE_DIR = ROOT / "train" / "images"
SPLIT_DIR = ROOT / "splits"
VALIDATION_FRACTION = 0.10
SEED = 42


def write_manifest(path: Path, images: list[Path]) -> None:
    path.write_text("\n".join(image.as_posix() for image in images) + "\n", encoding="utf-8")


def main() -> None:
    images = sorted(IMAGE_DIR.glob("*.jpg"))
    if not images:
        raise FileNotFoundError(f"No JPG files found in {IMAGE_DIR}")

    def label_group(image: Path) -> str:
        label = ROOT / "train" / "labels" / f"{image.stem}.txt"
        if not label.exists() or label.stat().st_size == 0:
            return "background"
        classes = {line.split()[0] for line in label.read_text(encoding="utf-8").splitlines() if line.strip()}
        # D-Fire uses class 0 = fire and class 1 = smoke. Images containing a
        # flame remain in the fire group even if they also contain smoke.
        return "fire" if "0" in classes else "smoke_only"

    fire = [image for image in images if label_group(image) == "fire"]
    smoke_only = [image for image in images if label_group(image) == "smoke_only"]
    background = [image for image in images if label_group(image) == "background"]
    rng = Random(SEED)
    for group in (fire, smoke_only, background):
        rng.shuffle(group)

    fire_val_count = round(len(fire) * VALIDATION_FRACTION)
    smoke_val_count = round(len(smoke_only) * VALIDATION_FRACTION)
    background_val_count = round(len(background) * VALIDATION_FRACTION)
    validation_images = fire[:fire_val_count] + smoke_only[:smoke_val_count] + background[:background_val_count]
    train_images = fire[fire_val_count:] + smoke_only[smoke_val_count:] + background[background_val_count:]
    rng.shuffle(validation_images)
    rng.shuffle(train_images)

    SPLIT_DIR.mkdir(exist_ok=True)
    write_manifest(SPLIT_DIR / "train.txt", train_images)
    write_manifest(SPLIT_DIR / "val.txt", validation_images)
    # Fire-focused smoke test: 50% flame, 25% smoke-only, 25% background.
    quick_train = fire[fire_val_count:fire_val_count + 160] + smoke_only[smoke_val_count:smoke_val_count + 80] + background[background_val_count:background_val_count + 80]
    quick_val = fire[:50] + smoke_only[:25] + background[:25]
    rng.shuffle(quick_train)
    rng.shuffle(quick_val)
    write_manifest(SPLIT_DIR / "train_quick.txt", quick_train)
    write_manifest(SPLIT_DIR / "val_quick.txt", quick_val)

    print(f"Full training set: {len(train_images)} images")
    print(f"Full validation set: {len(validation_images)} images")
    print(f"Fire images: {len(fire)}; smoke-only images: {len(smoke_only)}; background images: {len(background)}")
    print("Quick smoke-test set: 320 training images and 100 validation images, focused on fire samples")


if __name__ == "__main__":
    main()
