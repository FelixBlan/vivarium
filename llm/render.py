"""Rendu minimal (sans dépendance) d'une créature en planche d'images PNG.

Sert à montrer le mouvement à un modèle de vision : une rangée de vues de côté (X, Y) et une
rangée de vues de dessus (X, Z), caméra centrée sur la créature, à intervalles réguliers.
"""

from __future__ import annotations

import base64
import math
import struct
import zlib

BG = (246, 244, 238)
GROUND = (120, 110, 95)
GRID = (225, 221, 210)
TORSO = (196, 84, 56)
LIMB = (64, 112, 170)


def png_bytes(width: int, height: int, pixels: bytearray) -> bytes:
    raw = b"".join(b"\x00" + bytes(pixels[y * width * 3:(y + 1) * width * 3]) for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Canvas:
    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.px = bytearray(BG * (width * height))

    def set(self, x: int, y: int, color) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = 3 * (y * self.w + x)
            self.px[i:i + 3] = bytes(color)

    def rect(self, x0, y0, x1, y1, color) -> None:
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                self.set(x, y, color)

    def capsule(self, ax, ay, bx, by, r, color, shade=1.0) -> None:
        color = tuple(int(min(255, c * shade)) for c in color)
        x0, x1 = int(min(ax, bx) - r - 1), int(max(ax, bx) + r + 2)
        y0, y1 = int(min(ay, by) - r - 1), int(max(ay, by) + r + 2)
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy or 1e-9
        r2 = r * r
        for y in range(max(0, y0), min(self.h, y1)):
            for x in range(max(0, x0), min(self.w, x1)):
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
                ex, ey = x - (ax + t * dx), y - (ay + t * dy)
                if ex * ex + ey * ey <= r2:
                    self.set(x, y, color)

    def png(self) -> bytes:
        return png_bytes(self.w, self.h, self.px)


def filmstrip(frames: list[dict], agent: int = 0, cell: int = 150, scale: float = 70.0) -> bytes:
    """Rangée du haut : vue de côté ; rangée du bas : vue de dessus. `scale` en pixels par mètre."""
    n = len(frames)
    c = Canvas(cell * n, cell * 2)
    for i, f in enumerate(frames):
        a = f["agents"][agent]
        cx, cz = a["com"]["x"], a["com"]["z"]
        ox = i * cell
        # séparateurs et repères tous les 0.5 m, qui défilent avec la caméra : on voit l'avance
        for gx in range(-4, 5):
            wx = math.floor(cx * 2) / 2 + gx * 0.5
            px = int(ox + cell / 2 + (wx - cx) * scale)
            if ox <= px < ox + cell:
                c.rect(px, 0, px + 1, 2 * cell, GRID)
        ground = int(cell * 0.85)
        c.rect(ox, ground, ox + cell, ground + 2, GROUND)
        c.rect(ox, 0, ox + 1, 2 * cell, GROUND)
        c.rect(ox, cell, ox + cell, cell + 1, GROUND)
        # vue de côté (profondeur Z -> teinte), puis vue de dessus (hauteur Y -> teinte)
        parts = sorted(a["parts"], key=lambda p: -(p["a"][2] + p["b"][2]))
        for p in parts:
            col = TORSO if p["kind"] == "torso" else LIMB
            shade = 0.8 + 0.25 * math.tanh(-(p["a"][2] + p["b"][2] - 2 * cz))
            c.capsule(ox + cell / 2 + (p["a"][0] - cx) * scale, ground - p["a"][1] * scale,
                      ox + cell / 2 + (p["b"][0] - cx) * scale, ground - p["b"][1] * scale, p["r"] * scale, col, shade)
        for p in sorted(a["parts"], key=lambda p: p["a"][1] + p["b"][1]):
            col = TORSO if p["kind"] == "torso" else LIMB
            shade = 0.75 + 0.5 * min(1.0, (p["a"][1] + p["b"][1]) / 2)
            c.capsule(ox + cell / 2 + (p["a"][0] - cx) * scale, 1.5 * cell + (p["a"][2] - cz) * scale,
                      ox + cell / 2 + (p["b"][0] - cx) * scale, 1.5 * cell + (p["b"][2] - cz) * scale, p["r"] * scale, col, shade)
    return c.png()


def data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()
