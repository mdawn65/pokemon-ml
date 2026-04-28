"""
Organizes raw sprites into train/val folder-per-class structure.

Usage:
    python data_prep.py --sprites ../sprites/sprites/pokemon --out data --val_split 0.15

Output layout:
    data/
      train/bulbasaur/root__1.png
      val/bulbasaur/versions__generation-i__red-blue__1.png
      ...
    class_names.json  (ordered list used by the classifier)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import requests


POKEMON_ID_RE = re.compile(r"^(\d+)(?:\D.*)?$")
IMAGE_EXTENSIONS = {".png"}


def fetch_name(dex_id: int, retries: int = 3) -> str | None:
    url = f"https://pokeapi.co/api/v2/pokemon/{dex_id}"
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                return r.json()["name"]
            if r.status_code == 404:
                return None
        except requests.RequestException:
            if attempt < retries - 1:
                time.sleep(1)
    return None


def build_name_map(sprites_dir: Path, cache_path: Path) -> dict[int, str]:
    """Returns {dex_id: name} for all standard-form sprites that exist."""
    if cache_path.exists():
        with open(cache_path) as f:
            raw = json.load(f)
        print(f"Loaded name map from cache ({len(raw)} entries)")
        return {int(k): v for k, v in raw.items()}

    # Only process standard Pokédex IDs. Sprite filenames may include forms
    # such as "649-chill.png"; those still map to the base species ID.
    ids = sorted(collect_sprite_variants(sprites_dir))
    print(f"Fetching names for {len(ids)} sprites from PokeAPI …")
    name_map: dict[int, str] = {}
    for i, dex_id in enumerate(ids, 1):
        name = fetch_name(dex_id)
        if name:
            name_map[dex_id] = name
        if i % 50 == 0:
            print(f"  {i}/{len(ids)}")
        time.sleep(0.05)  # be polite to the API

    with open(cache_path, "w") as f:
        json.dump(name_map, f, indent=2)
    print(f"Saved name map to {cache_path}")
    return name_map


def dex_id_from_path(path: Path) -> int | None:
    match = POKEMON_ID_RE.match(path.stem)
    if not match:
        return None

    dex_id = int(match.group(1))
    if dex_id <= 0 or dex_id >= 10000:
        return None
    return dex_id


def collect_sprite_variants(sprites_dir: Path) -> dict[int, list[Path]]:
    """Groups all PNG sprite variants by standard Pokédex ID."""
    variants: dict[int, list[Path]] = {}
    for path in sorted(sprites_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        dex_id = dex_id_from_path(path)
        if dex_id is None:
            continue

        variants.setdefault(dex_id, []).append(path)

    return variants


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError):
        return False
    return True


def split_variants(paths: list[Path], val_split: float) -> tuple[list[Path], list[Path]]:
    """Splits variants within one class while keeping at least one train image."""
    if len(paths) < 2 or val_split <= 0:
        return paths, []

    val_count = max(1, round(len(paths) * val_split))
    val_count = min(val_count, len(paths) - 1)
    step = max(1, len(paths) // val_count)
    val_indexes = set(range(0, len(paths), step))

    while len(val_indexes) > val_count:
        val_indexes.remove(max(val_indexes))
    next_index = 0
    while len(val_indexes) < val_count:
        val_indexes.add(next_index)
        next_index += 1

    train_paths = [path for i, path in enumerate(paths) if i not in val_indexes]
    val_paths = [path for i, path in enumerate(paths) if i in val_indexes]
    return train_paths, val_paths


def output_name(path: Path, sprites_dir: Path) -> str:
    rel = path.relative_to(sprites_dir)
    if len(rel.parts) == 1:
        return f"root__{path.name}"
    return "__".join(rel.parts)


def copy_variants(
    paths: list[Path],
    sprites_dir: Path,
    dest_dir: Path,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src in paths:
        shutil.copy2(src, dest_dir / output_name(src, sprites_dir))


def prepare(sprites_dir: Path, out_dir: Path, val_split: float) -> None:
    cache_path = out_dir.parent / "name_map_cache.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    name_map = build_name_map(sprites_dir, cache_path)
    variants = collect_sprite_variants(sprites_dir)

    class_names: list[str] = []
    skipped: list[str] = []
    shutil.rmtree(out_dir / "train", ignore_errors=True)
    shutil.rmtree(out_dir / "val", ignore_errors=True)

    for dex_id, name in sorted(name_map.items()):
        paths = [path for path in variants.get(dex_id, []) if is_valid_image(path)]
        if len(paths) < 2:
            skipped.append(name)
            continue

        train_paths, val_paths = split_variants(paths, val_split)
        copy_variants(train_paths, sprites_dir, out_dir / "train" / name)
        copy_variants(val_paths, sprites_dir, out_dir / "val" / name)

        if name not in class_names:
            class_names.append(name)

    class_names.sort()
    names_path = out_dir.parent / "class_names.json"
    with open(names_path, "w") as f:
        json.dump(class_names, f, indent=2)

    train_count = sum(1 for _ in (out_dir / "train").rglob("*.png"))
    val_count = sum(1 for _ in (out_dir / "val").rglob("*.png"))
    print(f"\nDone: {len(class_names)} classes | {train_count} train | {val_count} val")
    if skipped:
        print(f"Skipped {len(skipped)} classes with fewer than 2 sprite variants")
    print(f"class_names.json written to {names_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sprites", default="../sprites/sprites/pokemon",
                        help="Path to the sprites/pokemon directory")
    parser.add_argument("--out", default="data",
                        help="Output root (will contain train/ and val/)")
    parser.add_argument("--val_split", type=float, default=0.15)
    args = parser.parse_args()

    prepare(Path(args.sprites), Path(args.out), args.val_split)
