from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image

from classifier import PokemonClassifier


def normalize_name(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "-")
        .replace("'", "")
        .replace(".", "")
        .replace("♀", "-f")
        .replace("♂", "-m")
    )


def iter_images(root: Path):
    for class_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        expected = normalize_name(class_dir.name)
        for image_path in sorted(class_dir.glob("*")):
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                yield expected, class_dir.name, image_path


def evaluate(args) -> None:
    root = Path(args.images)
    clf = PokemonClassifier(args.weights, args.classes, device=args.device)

    started = time.time()
    total = 0
    correct = 0
    top5_correct = 0
    missing_classes: set[tuple[str, str]] = set()
    mistakes = []

    for expected, original_name, image_path in iter_images(root):
        if expected not in clf.classes:
            missing_classes.add((original_name, expected))
            continue

        try:
            preds = clf.predict(Image.open(image_path), top_k=5)
        except Exception as exc:
            print(f"Skipping unreadable image {image_path}: {exc}")
            continue

        pred_names = [name for name, _ in preds]
        total += 1

        if pred_names[0] == expected:
            correct += 1
        elif len(mistakes) < args.show_mistakes:
            mistakes.append((image_path, expected, preds))

        if expected in pred_names:
            top5_correct += 1

        if total % args.progress_every == 0:
            elapsed = time.time() - started
            print(
                f"Processed {total} images | "
                f"top-1 {correct / total:.3f} | "
                f"top-5 {top5_correct / total:.3f} | "
                f"{elapsed:.0f}s",
                flush=True,
            )

    print(f"Images evaluated: {total}")
    if total:
        print(f"Top-1 accuracy: {correct / total:.3f} ({correct}/{total})")
        print(f"Top-5 accuracy: {top5_correct / total:.3f} ({top5_correct}/{total})")
    print(f"Skipped classes not in model: {len(missing_classes)}")

    if missing_classes:
        print("\nFirst skipped classes:")
        for original, normalized in sorted(missing_classes)[:20]:
            print(f"  {original} -> {normalized}")

    if mistakes:
        print("\nFirst mistakes:")
        for image_path, expected, preds in mistakes:
            pred_str = ", ".join(f"{name}:{prob:.2f}" for name, prob in preds)
            print(f"  {image_path} expected={expected} preds=[{pred_str}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the trained Pokemon classifier on an external image folder."
    )
    parser.add_argument(
        "--images",
        default="../external_test/images",
        help="Folder containing one subfolder per Pokemon class.",
    )
    parser.add_argument("--weights", default="models/best.pth")
    parser.add_argument("--classes", default="models/class_names.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--show_mistakes", type=int, default=20)
    parser.add_argument("--progress_every", type=int, default=100)
    evaluate(parser.parse_args())
