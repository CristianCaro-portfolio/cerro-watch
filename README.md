# cerro-watch

Smoke alerts from ridge cameras for fire services and municipalities that are about to
watch their hills with cameras, starting with the dry season in Colombia. It measures
what an open wildfire smoke detector really does on cameras it has never seen, sets the
alarm threshold from the number of false alarms an operator can afford, confirms a plume
over two frames and sends an alert in Spanish with the compass bearing from the camera.

Everything runs on a laptop CPU with public data and open models. The code is open and
free to use under the MIT license.

![Architecture](docs/architecture.png)

## Why this exists

- On 16 December 2026 IDEAM had 220 Colombian municipalities and districts in red alert
  for vegetation fires, Bogota among them, and 658 with some level of warning
  (IDEAM daily technical report, as reported by Publimetro on 17 Dec 2026:
  https://www.publimetro.co/noticias/2026/12/17/riesgo-de-incendios-forestales-en-colombia-bogota-y-otros-219-municipios-estan-en-alerta-roja/).
- The last strong dry season shows the cost. By 26 January 2024 UNGRD counted more than
  17,192 hectares burned and more than 319 fires
  (https://cambiocolombia.com/pais/articulo/2024/1/incendios-en-el-pais-han-afectado-mas-de-17192-hectareas-ungrd).
  Bogota alone had 136 fires that January and more than 60 hectares burned, much of it on
  the Cerros Orientales, a forest reserve that the whole city can see
  (https://www.elespectador.com/bogota/incendios-estan-liquidados-pero-se-llevaron-mas-de-60-hectareas-galan-noticias-de-bogota/).
- Early detection is what keeps a fire small, and a camera on a ridge sees smoke long
  before a satellite pass or a phone call. The hard part is trust: low clouds, fog and
  haze on Andean ridges create false alarms, and an operator who gets too many stops
  looking.

Who this is for:

- Bogota's fire department (UAECOB), IDIGER, the CAR corporations and municipal risk
  offices (CMGRD) evaluating or running smoke cameras on hills near cities.
- Anyone in Latin America who wants to know, before buying cameras, how many plumes an
  open detector catches for a given number of false alarms per day.

It is not an official alert system and no camera from this project is installed in
Colombia. The Bogota camera positions in `configs/cameras.example.yaml` are illustrative.

## What was released recently, and what this project adds

- **Wildfires 2025 smoke dataset on Hugging Face** (Pyronear, mirrored on 14 Dec 2026,
  Apache-2.0, https://huggingface.co/datasets/pyronear/wildfires2025): tower camera frames
  from the USA, France, Spain and Chile with labeled plumes.
- **Sky segmentation model for smoke cameras** (Pyronear `skyseg` v1.0.0, published
  15 Dec 2026, MIT, https://huggingface.co/pyronear/skyseg), packaged for ncnn.
- **Pyronear detector "rapid raccoon" v8.1.0** (YOLO11s with ONNX export, Oct 2026,
  https://huggingface.co/pyronear/yolo11s_rapid-raccoon_v8.1.0) and the **Pyro-SDIS v2**
  dataset with frames that fooled an earlier system (https://huggingface.co/datasets/pyronear/pyro-sdis).
- Context from research: a frame-wise transformer for obscured flame detection from smoke
  patterns (Meleti, Razi, Afghah, arXiv 2611.14074, 11 Nov 2026) reports 98 percent clip
  accuracy, but on one drone dataset, with no test on new sites.

What cerro-watch adds on top:

1. **A region held out test.** The detector and every threshold are measured on a whole
   region at a time (North America, Europe, South America), because a Colombian network is
   also a new region. Chilean ridge cameras are the closest public scenes to the Andes.
2. **An alarm budget instead of a magic threshold.** The operator says how many frames
   may carry a false alarm (10 percent here). The threshold is chosen on a calibration half
   of the cameras so that a one sided 90 percent Clopper-Pearson upper bound stays under the
   budget, then checked on the other half.
3. **Two frame confirmation.** Candidates are linked across frames of the same camera and
   an alert fires only when a plume persists.
4. **Alerts people can act on.** A compass bearing from the camera (pinhole model), the
   crossing point of two bearings when two cameras see the same plume, and the message in
   Spanish with the contact to call.
5. **A tested idea that did not work, kept and documented.** A skyline prior from the new
   sky model plus color and texture features in a LightGBM re-scorer. It did not beat the
   detector out of region, and the data shows why (see results). It ships off by default.

## Results

All numbers come from `cerro-watch evaluate` in this repo, on 3,291 real frames (2,221 with
smoke) from 415 cameras: Pyro25 test and val and the Chilean samples from Wildfires 2025,
the Pyro-SDIS v2 validation split, every Chilean frame from the Pyro-SDIS train split and
700 hard negatives sampled from it. Detector: Pyronear YOLO11s v8.1.0, ONNX at 1024 px,
candidates kept from confidence 0.05. A false alarm frame is a frame with at least one
candidate that does not match a labeled plume.

![Results](docs/results.png)

**The same detector is weaker on South American cameras.** Smoke frames caught at a given
rate of frames with a false alarm:

| Region (held out) | Frames | Cameras | at 5% false alarms | at 10% | at 20% |
|---|---|---|---|---|---|
| Europe | 2,090 | 166 | 76.7% | 91.4% | 96.0% |
| North America | 587 | 78 | 78.7% | 90.3% | 92.8% |
| South America (Chile) | 614 | 171 | 65.6% | 80.0% | 89.4% |

**Calibrate on your own cameras.** For a 10 percent budget the right threshold moved from
0.19 to 0.28 between regions. Measured on the same test half of each region's cameras:

| Region | Threshold from own cameras: false alarms / caught | Threshold copied from the other regions: false alarms / caught |
|---|---|---|
| Europe | 9.9% / 89.8% | 11.7% / 92.1% (budget broken) |
| North America | 5.5% / 83.9% | 4.5% / 76.4% (plumes lost) |
| South America | 6.3% / 73.9% | 9.1% / 82.5% |

Local calibration kept the budget in all three regions. It is conservative on purpose:
with 100 to 400 calibration frames the statistical bound is wide.

**Two frame confirmation.** On 340 real smoke sequences (2,077 frames, at least 3 frames
each) at the threshold for a 10 percent frame false alarm rate:

| Rule | Smoke sequences caught | Sequences with a false alert | Median frames to alert |
|---|---|---|---|
| Alert on 1 frame | 97.6% | 14.7% | 0 |
| Alert after 2 frames | 95.3% | 5.9% | 1 |

False alerts drop by 60 percent for one extra frame of delay (30 to 60 seconds on a typical
smoke camera). The public sequences only contain fires, so this measures false alerts
inside fire sequences, not on quiet days.

**The skyline idea, tested.** The intuition was that plumes touch the ground and clouds
float in the sky. In the data, 13.8% of real plume boxes sit fully above the skyline
(a fire behind the ridge, see `docs/example_frame.png`) against 17.6% of false candidates.
A hard "must touch the ground" rule would throw away one in seven real plumes. As a soft
feature in a LightGBM re-scorer it also did not help out of region:

| Smoke frames caught at 5% / 10% false alarms | Detector alone | Detector + re-scorer |
|---|---|---|
| Europe | 76.7% / 91.4% | 61.2% / 90.1% |
| North America | 78.7% / 90.3% | 72.6% / 87.3% |
| South America | 65.6% / 80.0% | 66.0% / 75.2% |
| All regions | 69.5% / 87.5% | 60.1% / 82.2% |

The detector confidence carries 56 percent of the re-scorer's gain; the rest is spread over
box size and position features that do not seem to transfer between regions. So the default pipeline uses the detector score, and the
re-scorer stays as an experiment you can switch on with `--rescorer`.

![Example frame](docs/example_frame.png)

Example alert from `cerro-watch watch` on a real Chilean smoke sequence (frames named by
time), using the illustrative Monserrate camera for the bearing:

```
Posible humo visto desde Cerro de Monserrate (vista norte) a las 2025-01-30T23-38-19.
Direccion 37 grados (NE) desde la camara. Visto en 2 imagenes seguidas, puntaje 0.82.
Verificar en la imagen antes de despachar. Contacto: Bomberos Bogota, linea 123.
```

Speed on a two core laptop CPU: about 0.75 s per frame for the detector at 1024 px and
0.5 s for the sky model. One small computer can serve several cameras at one frame per
minute.

## How to run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[vision,dev]"

# reproduce every number above from the derived tables in data/derived (no downloads)
cerro-watch demo

# full run from raw data (about 1.7 GB download, about 80 minutes on a 2 core CPU)
cerro-watch fetch
cerro-watch extract
cerro-watch evaluate
cerro-watch figures

# your own cameras: threshold for a budget, then live alerts on a folder of frames
cerro-watch calibrate --budget 0.10
cerro-watch watch path/to/frames monserrate-n --threshold 0.28
```

Tests: `pytest -q` (unit tests for decoding, NMS, skyline, features, the budget bound,
tracking, bearings and an end to end check on the derived tables). CI runs ruff, the tests
and `cerro-watch demo` on every push.

## How to adapt it to another city or organization

1. Put your cameras in a YAML like `configs/cameras.example.yaml`: position, heading of the
   image center and horizontal field of view.
2. Collect a few weeks of frames from those cameras, label the plumes (YOLO text format)
   and keep the frames without smoke, especially cloudy and foggy days.
3. Run `extract` and `calibrate` on them with the false alarm budget your team can handle.
   Re-calibrate each season; the Andean dry season and the rainy season look different.
4. Run `watch` next to the cameras or in the control room and route the messages to the
   channel your brigade already uses.

## Repository layout

```
cerro_watch/
  data.py        pinned downloads and the frame index (sources, cameras, timestamps, labels)
  detector.py    ONNX smoke detector: letterbox, decode, NMS
  skyline.py     ncnn sky model and per column skyline
  features.py    skyline position, color and texture features per candidate
  extract.py     the slow stage, resumable parquet parts
  rescorer.py    experimental LightGBM re-scorer (monotone in detector confidence)
  budget.py      Clopper-Pearson alarm budget and operating points
  sequences.py   sequences per camera, two frame tracks
  evaluate.py    region held out evaluation
  alerts.py      bearings, two camera crossing, Spanish alert text
  watch.py       live mode on a folder of frames
  plots.py, cli.py
configs/         illustrative camera sites
data/derived/    candidate and frame tables (no pixels) behind every number
docs/            figures and three ADRs
tests/
```

## Limitations

- No Colombian smoke camera frames are public. Chile is a proxy for the Andes, not a
  substitute. The first step for a real deployment is collecting local frames.
- Some evaluation frames may have been in the detector's training data (Pyronear's
  pyro-dataset). Region gaps and the threshold transfer are still comparable because every
  setting runs on the same frames.
- False alarm rates are per frame on these datasets, which are rich in smoke and hard
  negatives. They are not false alarms per camera per day. A real budget needs a few weeks
  of normal footage from each camera.
- Frames in a camera sequence are correlated, so the Clopper-Pearson bound is optimistic
  for them.
- The bearing assumes a level, well registered camera. Pan tilt cameras need the pose of
  each frame.

## Data and licenses

- pyronear/wildfires2025 (Apache-2.0), revision 1fd61ae, downloaded 21 Dec 2026.
- pyronear/pyro-sdis v2 (Apache-2.0), revision ebfc02d, downloaded 21 Dec 2026.
- pyronear/yolo11s_rapid-raccoon_v8.1.0 (AGPL-3.0), downloaded at run time, not included.
- pyronear/skyseg v1.0.0 (MIT, by xiongzhu666, mirrored by Pyronear), downloaded at run time.
- `data/derived` holds only derived numbers (boxes, scores, features) from the Apache-2.0
  datasets. No images and no model weights are committed.

## License

MIT, Copyright (c) 2026 Cristian Caro. The code is open and free to use, change and share.
If you work in fire management or risk reduction and want to adapt it, open an issue.
