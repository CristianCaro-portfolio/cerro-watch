"""Command line entry point.

cerro-watch fetch      download pinned data and models (about 1.7 GB)
cerro-watch extract    run detector and sky model over every frame (the slow step)
cerro-watch evaluate   region held out evaluation, results.json and figures
cerro-watch demo       evaluation on the derived candidate table, no downloads
cerro-watch watch      score a folder of frames from one camera and print alerts
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import typer

from .data import Paths, build_index, fetch, select_frames
from .evaluate import evaluate, save_full_model, write_results

app = typer.Typer(add_completion=False, help="Ridge camera smoke alerts with a skyline prior and an alarm budget.")
DERIVED = Path(__file__).resolve().parent.parent / "data" / "derived"


def _log() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@app.command("fetch")
def fetch_cmd(root: Path = Path(".")) -> None:
    """Download data and models from Hugging Face at pinned revisions."""
    _log()
    fetch(Paths(root))


@app.command("extract")
def extract_cmd(root: Path = Path("."), out: Path = Path("output")) -> None:
    """Build the frame index and extract candidates with features."""
    _log()
    from .extract import run_extract

    paths = Paths(root)
    index = select_frames(build_index(paths)).sample(frac=1, random_state=7).reset_index(drop=True)
    out.mkdir(parents=True, exist_ok=True)
    index.to_parquet(out / "index.parquet", index=False)
    run_extract(index, paths, out / "candidates")


@app.command("evaluate")
def evaluate_cmd(out: Path = Path("output"), figures: Path = Path("docs")) -> None:
    """Evaluate on the extracted candidates and write results.json plus figures."""
    _log()
    from .extract import load_candidates
    from .plots import results_figure

    index = pd.read_parquet(out / "index.parquet")
    cands = load_candidates(out / "candidates")
    res = evaluate(cands, index)
    write_results(res, out)
    results_figure(res, figures / "results.png")
    save_full_model(cands, index, out / "rescorer.txt")
    export_derived(cands, index, DERIVED)
    typer.echo(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=2, default=str))


def export_derived(cands: pd.DataFrame, index: pd.DataFrame, target: Path) -> None:
    """Small tables (no pixels) that let anyone reproduce every number without the models."""
    target.mkdir(parents=True, exist_ok=True)
    keep = index[index["frame_id"].isin(cands["frame_id"])].sort_values("frame_id")
    keep.to_parquet(target / "index.parquet", index=False)
    cands.sort_values(["frame_id", "det"]).to_parquet(target / "candidates.parquet", index=False)


@app.command("figures")
def figures_cmd(out: Path = Path("output"), figures: Path = Path("docs"), threshold: float = 0.25) -> None:
    """Architecture diagram and one Chilean frame where a real plume sits above the skyline."""
    _log()
    from .data import load_image
    from .evaluate import attach_frames
    from .extract import load_candidates
    from .plots import architecture_figure, example_figure

    architecture_figure(figures / "architecture.png")
    index = pd.read_parquet(out / "index.parquet")
    cands = attach_frames(load_candidates(out / "candidates"), index)
    det = cands[(cands["det"] >= 0) & (cands["region"] == "south-america")]
    above = det[(det["is_smoke"] == True) & (det["bottom_vs_skyline"] < -0.02) & (det["conf"] >= 0.5)]  # noqa: E712
    frame_id = sorted(above["frame_id"])[0]
    rows = det[(det["frame_id"] == frame_id) & (det["conf"] >= threshold)]
    skyline = cands[(cands["frame_id"] == frame_id) & cands["skyline"].notna()]["skyline"].iloc[0]
    dets = [
        dict(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1, conf=r.conf, label="real plume" if r.is_smoke else "false")
        for r in rows.itertuples()
    ]
    path = index.set_index("frame_id").loc[frame_id, "path"]
    title = "Chilean ridge camera: the plume rises from behind the ridge, fully above the skyline"
    example_figure(load_image(path), skyline, dets, figures / "example_frame.png", title)
    typer.echo(f"example frame: {frame_id}")


@app.command("demo")
def demo_cmd(out: Path = Path("output/demo")) -> None:
    """Re-run the evaluation from the derived candidate table in data/derived (no downloads)."""
    _log()
    index = pd.read_parquet(DERIVED / "index.parquet")
    cands = pd.read_parquet(DERIVED / "candidates.parquet")
    res = evaluate(cands, index)
    write_results(res, out)
    pooled = res["pooled"]
    typer.echo(f"frames={res['counts']['frames']} candidates={res['counts']['candidates']}")
    for k, v in pooled.items():
        typer.echo(f"{k}: {v}")


@app.command("calibrate")
def calibrate_cmd(out: Path = Path("output"), budget: float = 0.10, camera_prefix: str = "") -> None:
    """Alarm threshold for a false alarm budget, from frames of your own cameras.

    Run `extract` on a few weeks of labeled frames from your cameras first. The threshold
    keeps a 90 percent upper bound of the per frame false alarm rate under the budget.
    """
    from .budget import frame_table, operating_point, threshold_for_budget
    from .evaluate import attach_frames
    from .extract import load_candidates

    index = pd.read_parquet(out / "index.parquet")
    cands = attach_frames(load_candidates(out / "candidates"), index)
    cands = cands[cands["camera"].str.startswith(camera_prefix)]
    cands["is_smoke"] = cands["is_smoke"].fillna(False).astype(bool)
    ft = frame_table(cands, "conf")
    t = threshold_for_budget(ft, budget)
    op = operating_point(ft, index.set_index("frame_id")["has_smoke"], t)
    typer.echo(json.dumps(op.__dict__, indent=2))


@app.command("watch")
def watch_cmd(
    frames_dir: Path,
    camera_id: str,
    cameras: Path = Path("configs/cameras.example.yaml"),
    rescorer: Path | None = typer.Option(None, help="experimental re-scorer model; default uses the detector score"),
    threshold: float = typer.Option(0.25, help="set it with `cerro-watch calibrate` on your own cameras"),
    min_hits: int = 2,
    root: Path = Path("."),
) -> None:
    """Score time ordered frames from one camera and print Spanish alerts."""
    _log()
    from .watch import watch_folder

    for msg in watch_folder(frames_dir, camera_id, cameras, rescorer, threshold, min_hits, Paths(root)):
        typer.echo(msg)


if __name__ == "__main__":
    app()
