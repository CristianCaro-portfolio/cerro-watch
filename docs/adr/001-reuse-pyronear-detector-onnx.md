# ADR 001: Reuse the Pyronear smoke detector through ONNX instead of training one

Status: accepted, December 2026

## Context

Colombia has no public, labeled set of wildfire camera frames. Training a smoke
detector from scratch on a laptop CPU would take days and would still be trained on
foreign cameras. Pyronear, a volunteer organization that runs smoke cameras with fire
services in France, Spain and Chile, publishes its detector (YOLO11s, release
"rapid raccoon" v8.1.0, October 2026) with an ONNX export.

## Decision

Use the Pyronear detector as a candidate generator, run with onnxruntime on CPU, with
a low confidence floor (0.05) so weak candidates reach the next stage. Do not import
Ultralytics. The weights are downloaded at run time from Hugging Face and never
committed here.

## Consequences

- No AGPL code is vendored in this MIT repo. The weights keep their AGPL-3.0 license and
  anyone deploying them must follow it. Pyronear says it is moving to RF-DETR (Apache-2.0);
  swapping the detector only touches `cerro_watch/detector.py`.
- We cannot fully rule out that some evaluation frames were in the detector's training
  data. That is why the comparison is always detector alone versus detector plus
  re-scorer on the same frames, and the re-scorer is trained on other regions only.
- onnxruntime instead of PyTorch keeps the install small and matches what runs on a
  Raspberry Pi class device next to a camera.
