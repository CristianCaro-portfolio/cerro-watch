# Derived tables

Produced by `cerro-watch evaluate` from the raw data. No pixels, no model weights.

- `index.parquet`: one row per frame used in the evaluation (frame id, source dataset,
  split, camera, timestamp, labeled smoke boxes, region). The `path` column points to the
  local raw file after `cerro-watch fetch`.
- `candidates.parquet`: one row per detector candidate (box, detector confidence, skyline
  and appearance features, whether it matches a labeled plume). Frames with no candidate
  have one row with `det = -1`.

Source data: pyronear/wildfires2025 and pyronear/pyro-sdis on Hugging Face (Apache-2.0).
