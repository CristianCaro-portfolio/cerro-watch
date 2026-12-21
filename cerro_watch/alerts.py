"""Alert messages for the people who act on them, in Spanish, with a compass bearing.

A ridge camera knows where it points. With the heading of the image center and the
horizontal field of view, the horizontal position of the plume gives a bearing from the
camera. Two cameras give two bearings and their crossing point is a first location.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import yaml

_DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSO", "SO", "OSO", "O", "ONO", "NO", "NNO"]


@dataclass(frozen=True)
class Camera:
    camera_id: str
    name: str
    lat: float
    lon: float
    heading_deg: float  # bearing of the image center, degrees from true north
    hfov_deg: float
    contact: str


def load_cameras(path: Path) -> dict[str, Camera]:
    raw = yaml.safe_load(Path(path).read_text())
    return {c["camera_id"]: Camera(**c) for c in raw["cameras"]}


def bearing(cam: Camera, cx: float) -> float:
    """Bearing in degrees for a normalized horizontal image position (0 left, 1 right).

    Uses a pinhole model, so positions near the image edges are not stretched linearly.
    """
    half = math.radians(cam.hfov_deg / 2)
    offset = math.degrees(math.atan((2 * cx - 1) * math.tan(half)))
    return (cam.heading_deg + offset) % 360


def compass(deg: float) -> str:
    return _DIRS[int((deg % 360) / 22.5 + 0.5) % 16]


def intersect(c1: Camera, b1: float, c2: Camera, b2: float) -> tuple[float, float] | None:
    """Crossing point of two bearings on a local flat earth approximation (fine under ~30 km)."""
    lat0 = math.radians((c1.lat + c2.lat) / 2)
    kx = 111_320 * math.cos(lat0)
    ky = 110_540
    p1 = ((c1.lon) * kx, c1.lat * ky)
    p2 = ((c2.lon) * kx, c2.lat * ky)
    d1 = (math.sin(math.radians(b1)), math.cos(math.radians(b1)))
    d2 = (math.sin(math.radians(b2)), math.cos(math.radians(b2)))
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    if t <= 0:
        return None
    x, y = p1[0] + t * d1[0], p1[1] + t * d1[1]
    s = (x - p2[0]) * d2[0] + (y - p2[1]) * d2[1]
    if s <= 0:
        return None
    return y / ky, x / kx


def alert_text(cam: Camera, cx: float, score: float, hits: int, when: str) -> str:
    b = bearing(cam, cx)
    return (
        f"Posible humo visto desde {cam.name} a las {when}. "
        f"Direccion {b:.0f} grados ({compass(b)}) desde la camara. "
        f"Visto en {hits} imagenes seguidas, puntaje {score:.2f}. "
        f"Verificar en la imagen antes de despachar. Contacto: {cam.contact}."
    )
