"""Download pinned open data and models, and build one frame index for every image.

Sources (all public, no account needed):
- pyronear/wildfires2025 (Hugging Face, Apache-2.0): smoke plumes from tower cameras in
  the USA (HPWREN FIgLib, ALERTWildfire), France, Spain and Chile, YOLO labels.
- pyronear/pyro-sdis v2 (Hugging Face, Apache-2.0): validation split, plus from the train
  split every Chilean frame and a sample of frames that fooled an earlier Pyronear
  system (hard negatives).
- pyronear/yolo11s_rapid-raccoon_v8.1.0 (AGPL-3.0): smoke detector, ONNX export.
- pyronear/skyseg v1.0.0 (MIT): sky segmentation, ncnn fp16.

Model weights and images are downloaded at run time and never committed to this repo.
"""

from __future__ import annotations

import io
import re
import tarfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

# Pinned revisions so every number in the README can be reproduced.
WILDFIRES2025 = ("pyronear/wildfires2025", "1fd61ae6bc4ea48038946ef1d4e9e7ef0387fb79")
PYRO_SDIS = ("pyronear/pyro-sdis", "ebfc02d0cba7f7dfe0623d13bcf0f0aa8a38e3ee")  # v2.0 data, later card edits
YOLO = ("pyronear/yolo11s_rapid-raccoon_v8.1.0", "ca8bc8e730387e131f8ff246f4ed2985831f4ce5")
SKYSEG = ("pyronear/skyseg", "v1.0.0")

SDIS_SHARDS = [
    "val-00000-of-00001.parquet",
    "train-00000-of-00003.parquet",
    "train-00001-of-00003.parquet",
    "train-00002-of-00003.parquet",
]
# Chilean partners in Pyro-SDIS, closest public scenes to Andean ridges
SOUTH_AMERICAN_PARTNERS = {"biobio", "ohiggins", "maule"}

_TS = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})[Tt_](\d{2})[-_](\d{2})[-_](\d{2})")


@dataclass
class Paths:
    root: Path = Path(".")
    data: Path = field(init=False)
    models: Path = field(init=False)

    def __post_init__(self) -> None:
        self.data = self.root / "data" / "raw"
        self.models = self.root / "models"

    @property
    def yolo_onnx(self) -> Path:
        return self.models / "yolo" / "best.onnx"

    @property
    def sky_param(self) -> Path:
        return self.models / "skyseg" / "skysegsmall_sim-opt-fp16.param"

    @property
    def sky_bin(self) -> Path:
        return self.models / "skyseg" / "skysegsmall_sim-opt-fp16.bin"


def fetch(paths: Paths) -> None:
    """Download everything the pipeline needs (about 1.7 GB, mostly Pyro-SDIS parquet)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, rev = WILDFIRES2025
    snapshot_download(
        repo,
        repo_type="dataset",
        revision=rev,
        local_dir=paths.data / "wildfires2025",
        allow_patterns=["Pyro25/*/test/*", "Pyro25/*/val/*", "samples-chile/*", "README.md"],
        max_workers=8,
    )
    repo, rev = PYRO_SDIS
    for shard in SDIS_SHARDS:
        hf_hub_download(repo, f"data/{shard}", repo_type="dataset", revision=rev, local_dir=paths.data / "pyro-sdis")
    repo, rev = YOLO
    tgz = hf_hub_download(repo, "onnx_cpu.tar.gz", revision=rev, local_dir=paths.models / "yolo")
    hf_hub_download(repo, "manifest.yaml", revision=rev, local_dir=paths.models / "yolo")
    with tarfile.open(tgz) as tf:
        member = next(m for m in tf.getmembers() if m.name.endswith(".onnx"))
        member.name = "best.onnx"
        tf.extract(member, paths.models / "yolo", filter="data")
    repo, rev = SKYSEG
    for ext in ("param", "bin"):
        hf_hub_download(repo, f"skysegsmall_sim-opt-fp16.{ext}", revision=rev, local_dir=paths.models / "skyseg")


def parse_name(name: str) -> tuple[str, str, datetime | None]:
    """Return (source, camera, timestamp) from a wildfires2025 file name."""
    stem = Path(name).stem
    source = stem.split("_")[0].lower()
    m = _TS.search(stem)
    if not m:
        return source, stem, None
    ts = datetime(*map(int, m.groups()))
    camera = stem[: m.start()].rstrip("_-").lower()
    camera = re.sub(r"_fp$", "", camera)
    return source, camera, ts


def parse_yolo(text: str) -> list[tuple[float, float, float, float]]:
    boxes = []
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append(tuple(float(v) for v in parts[1:5]))
    return boxes


def build_index(paths: Paths) -> pd.DataFrame:
    """One row per real image: where it is, which camera, when, and its smoke boxes."""
    rows = []
    seen: set[str] = set()
    base = paths.data / "wildfires2025"
    for img in sorted(base.glob("*/images/*/*.jpg")):
        if img.name in seen:
            continue
        seen.add(img.name)
        subset, split = img.parts[-4], img.parts[-2]
        source, camera, ts = parse_name(img.name)
        if source in {"synthetic", "random"}:
            continue  # rendered or unknown origin: not real camera frames
        label = img.parent.parent.parent / "labels" / split / (img.stem + ".txt")
        boxes = parse_yolo(label.read_text()) if label.exists() else []
        rows.append(
            dict(
                frame_id=img.stem,
                path=str(img),
                dataset=f"wildfires2025/{subset}",
                split=split,
                source=source,
                camera=camera,
                ts=ts,
                boxes=boxes,
            )
        )

    import pyarrow.parquet as pq

    out_dir = paths.data / "pyro-sdis" / "images"
    for shard in SDIS_SHARDS:
        f = paths.data / "pyro-sdis" / "data" / shard
        if not f.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = pq.read_table(f, columns=["annotations", "partner"]).to_pandas()
        empty = meta["annotations"].fillna("").str.strip() == ""
        wanted = empty | meta["partner"].isin(SOUTH_AMERICAN_PARTNERS)
        keep = meta.index if shard.startswith("val") else meta.index[wanted]
        if len(keep) == 0:
            continue
        table = pq.read_table(f).take(keep.to_numpy()).to_pandas()
        for rec in table.itertuples():
            target = out_dir / rec.image_name
            if not target.exists():
                target.write_bytes(rec.image["bytes"])
            m = _TS.search(rec.date)
            rows.append(
                dict(
                    frame_id=Path(rec.image_name).stem,
                    path=str(target),
                    dataset="pyro-sdis/v2",
                    split=shard.split("-")[0],
                    source=f"sdis:{rec.partner}",
                    camera=f"{rec.partner}_{rec.camera}".lower(),
                    ts=datetime(*map(int, m.groups())) if m else None,
                    boxes=parse_yolo(rec.annotations or ""),
                )
            )
    df = pd.DataFrame(rows)
    df["has_smoke"] = df["boxes"].map(len) > 0
    df["region"] = df["source"].map(region_of)
    return df


def select_frames(index: pd.DataFrame, extra_negatives: int = 700, seed: int = 7) -> pd.DataFrame:
    """Frames used in the evaluation.

    Everything from wildfires2025 and the Pyro-SDIS validation split, plus from the
    Pyro-SDIS train split every Chilean frame and a random sample of frames without
    smoke (hard negatives). The sample keeps extraction under about 80 minutes on a laptop.
    """
    extra = index[(index["dataset"] == "pyro-sdis/v2") & (index["split"] == "train")]
    base = index.drop(extra.index)
    extra = extra.sample(frac=1, random_state=seed)
    chile = extra[extra["region"] == "south-america"]
    rest = extra.drop(chile.index)
    negatives = rest.sample(min(extra_negatives, len(rest)), random_state=seed)
    return pd.concat([base, chile, negatives], ignore_index=True)


def region_of(source: str) -> str:
    if source == "chile" or source.removeprefix("sdis:") in SOUTH_AMERICAN_PARTNERS:
        return "south-america"
    if source in {"hpwren", "awf"}:
        return "north-america"
    return "europe"


def image_bytes_ok(path: str) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def load_image(path: str):
    from PIL import Image

    with open(path, "rb") as fh:
        return Image.open(io.BytesIO(fh.read())).convert("RGB")
