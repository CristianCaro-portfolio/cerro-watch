# ADR 002: A skyline prior from a sky segmentation model running in ncnn

Status: tested, kept as an experiment and off by default, December 2026

## Context

The main reason smoke camera networks lose trust is false alarms: low clouds, fog
banks, haze, glare. In the Andes, with clouds sitting on the ridges for most of the
day, this is worse than in the places these models were trained. A detector looks
at a box; it does not know where the ground is.

A wildfire plume starts on the ground. Most of the things that fool a detector float
in the sky. On 15 December 2026 Pyronear mirrored a small U2-Netp sky segmentation
model (MIT) on Hugging Face, packaged for ncnn.

## Decision

Run the sky model on every frame with ncnn (fp16, 384x384, about 0.5 s on two CPU
cores), turn the mask into a per column skyline, and give the re-scorer where each
box sits against it: fraction of the box that is sky, offset of the box bottom and top
from the skyline. ncnn was picked over converting the model to ONNX because the
published files are ncnn and converting would add an untested step.

## Consequences

- A new dependency (ncnn) that is light and has wheels for Linux, macOS and Windows.
- In production the skyline of a fixed camera barely changes, so it can be computed
  once per hour per camera instead of per frame. Here it runs per frame to keep the
  evaluation honest when clouds cover the ridge.
- The model is weak at night and in fog (Pyronear reports a skyline placed too low on
  about 9 percent of pose images). The re-scorer only sees it as one feature among
  several, so a bad skyline lowers its weight instead of breaking the alert.

## Outcome

Measured on 3,310 candidates: 13.8 percent of real plume boxes sit fully above the
skyline (fires behind a ridge) against 17.6 percent of false candidates. The cue is weak,
and a hard veto would drop one in seven real plumes. As a soft feature in the re-scorer
(ADR 003) it did not improve region held out results, so the default pipeline does not
run the sky model. It stays in the repo because the negative result is useful and the
skyline is still needed later for camera pose and tilt checks.
