"""Vanish effects.

Each effect takes the person mask when it starts and renders a frame for v in 0..1,
where 0 = fully visible and 1 = fully gone. Reappearing plays the same timeline backwards.
"""
import math
import shutil
import subprocess
import wave
from pathlib import Path

import cv2
import numpy as np

TELEPORT_SOUND = Path(__file__).with_name("teleport.wav")
CUSTOM_TELEPORT_SOUND = Path(__file__).with_name("teleport.mp3")  # drop your own clip here to replace the synth


def make_noise(h, w):
    """Blotchy 0..1 map: pixels with low values vanish first."""
    small = np.random.rand(max(h // 24, 2), max(w // 24, 2)).astype(np.float32)
    noise = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.normalize(noise, None, 0, 1, cv2.NORM_MINMAX)


def dissolve_alpha(noise, progress):
    """progress 0 = nothing dissolved, 1 = everything dissolved."""
    return np.clip((progress * 1.25 - noise) / 0.25, 0, 1)


def composite(live, background, alpha):
    """alpha 1 shows the background (or a BGR color) instead of the live frame."""
    if background.ndim == 1:
        background = np.full_like(live, background)
    alpha = alpha.astype(np.float32, copy=False)
    return cv2.blendLinear(live, background, 1 - alpha, alpha)  # ~10x faster than numpy here


def to_u8(img):
    return cv2.convertScaleAbs(img)  # rounds and saturates; values are never negative


class Dissolve:
    duration = 2.5

    def __init__(self, mask):
        self.noise = make_noise(*mask.shape)

    def render(self, live, background, mask, v):
        return to_u8(composite(live, background, dissolve_alpha(self.noise, v) * mask))


class Teleport:
    """Comic speed lines run over the body, it flickers out with a flash, the lines linger."""
    duration = 1.4
    color = np.array([255, 240, 215], np.float32)  # pale blue-white (BGR)

    def __init__(self, mask):
        self.region = mask.copy()
        h, w = mask.shape
        ys, xs = np.nonzero(mask > 0.5)
        x0, x1 = (xs.min(), xs.max()) if xs.size else (0, w - 1)
        self.y0, y1 = (ys.min(), ys.max()) if ys.size else (0, h - 1)
        self.span = max(y1 - self.y0, 1)
        rng = np.random.default_rng()
        n = 80
        self.lines = list(zip(rng.integers(x0, x1 + 1, n), rng.uniform(0, self.span, n),
                              rng.uniform(0.08, 0.3, n) * self.span,
                              rng.uniform(1.5, 3.5, n) * self.span, rng.integers(1, 4, n)))
        play_teleport_sound()

    def render(self, live, background, mask, v):
        gone = 1.0 if v > 0.62 else float(int(v * 20) % 2) if v > 0.45 else 0.0
        out = composite(live, background, mask * gone)
        layer = np.zeros(mask.shape, np.float32)
        for x, y, length, speed, thickness in self.lines:
            top = self.y0 + (y - speed * v) % (self.span + length) - length
            cv2.line(layer, (int(x), int(top)), (int(x), int(top + length)), 1.0, int(thickness))
        strength = min(v / 0.25, 1) * min((1 - v) / 0.25, 1)
        flash = max(0.0, 1 - abs(v - 0.55) / 0.1)
        return to_u8(composite(out, self.color, np.clip(layer * strength + flash * 0.8, 0, 1) * self.region))


class Crows:
    """The body breaks into crows that fly away over a blood-red tint; backwards they rebuild you."""
    duration = 3.5
    break_end = 0.6  # the body is fully gone at this point of the timeline
    tint = np.array([20, 10, 150], np.float32)

    def __init__(self, mask, count=70):
        h, w = mask.shape
        self.noise = make_noise(h, w)
        ys, xs = np.nonzero(mask > 0.5)
        rng = np.random.default_rng()
        cx = xs.mean() if xs.size else w / 2
        scale = w / 1280
        self.crows = []
        for i in rng.choice(xs.size, min(count, xs.size), replace=False) if xs.size else []:
            x, y = xs[i], ys[i]
            side = (1 if x >= cx else -1) * (-1 if rng.random() < 0.2 else 1)
            big = rng.random() < 0.15
            self.crows.append(dict(
                x=x, y=y,
                spawn=self.break_end * (self.noise[y, x] + 0.125) / 1.25,  # when its patch of body dissolves
                vx=side * rng.uniform(150, 450) * scale, vy=-rng.uniform(60, 260) * scale,
                wobble=rng.uniform(15, 50) * scale, freq=rng.uniform(2, 5),
                size=(rng.uniform(40, 70) if big else rng.uniform(10, 24)) * scale,
                flap=rng.uniform(9, 14), phase=rng.uniform(0, 2 * math.pi)))

    def render(self, live, background, mask, v):
        alpha = dissolve_alpha(self.noise, min(v / self.break_end, 1)) * mask
        strength = 0.45 * math.sin(math.pi * v)
        out = to_u8(composite(live, background, alpha) * (1 - strength) + self.tint * strength)
        for c in self.crows:
            if v <= c["spawn"]:
                continue
            age = (v - c["spawn"]) * self.duration
            wave_ = c["freq"] * age + c["phase"]
            x = c["x"] + c["vx"] * age + c["wobble"] * math.sin(wave_)
            y = c["y"] + c["vy"] * age * (1 + 0.5 * age)  # climbs faster over time
            dx = c["vx"] + c["wobble"] * c["freq"] * math.cos(wave_)
            draw_crow(out, x, y, c["size"] * (1 + 0.25 * age), c["flap"] * age + c["phase"], dx, c["vy"] * (1 + age))
        return out


# Crow shapes in body units, facing +x, y down.
BODY = np.array([[-0.55, 0], [0.35, -0.13], [0.75, -0.05], [0.95, 0.02], [0.7, 0.08], [0.35, 0.13]])
TAIL = np.array([[-0.45, 0], [-1.0, -0.15], [-0.95, 0.12]])


def draw_crow(img, x, y, size, flap, dx, dy):
    flip = -1 if dx < 0 else 1
    angle = math.atan2(dy, abs(dx))
    c, s = math.cos(angle), math.sin(angle)

    def place(pts):
        u, w = pts[:, 0], pts[:, 1]
        return np.stack([x + flip * (c * u - s * w) * size, y + (s * u + c * w) * size], 1).astype(np.int32)

    far_wing = np.array([[-0.15, 0], [0.3, 0], [-0.2, -1.1 * math.sin(flap + 0.5)]])
    near_wing = np.array([[-0.25, 0], [0.25, 0], [-0.35, -1.3 * math.sin(flap)]])
    cv2.fillPoly(img, [place(far_wing)], (55, 45, 45), cv2.LINE_AA)
    cv2.fillPoly(img, [place(TAIL), place(BODY)], (25, 20, 20), cv2.LINE_AA)
    cv2.fillPoly(img, [place(near_wing)], (35, 30, 30), cv2.LINE_AA)
    eye = place(np.array([[0.68, -0.03]]))[0]
    cv2.circle(img, (int(eye[0]), int(eye[1])), max(1, int(size * 0.05)), (0, 0, 230), -1, cv2.LINE_AA)


def play_teleport_sound():
    if not shutil.which("afplay"):  # macOS built-in player; elsewhere stay silent
        return
    if CUSTOM_TELEPORT_SOUND.exists():
        path = CUSTOM_TELEPORT_SOUND
    else:
        path = TELEPORT_SOUND
        if not path.exists():
            make_teleport_sound(path)
    subprocess.Popen(["afplay", str(path)])


def make_teleport_sound(path, rate=44100, seconds=0.35):
    """A rising 'fwip': a 200→2400 Hz sweep plus a burst of air."""
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    phase = 2 * np.pi * np.cumsum(200 * 12 ** (t / seconds)) / rate
    sound = np.sin(phase) * np.exp(-t * 6) + 0.3 * np.random.uniform(-1, 1, t.size) * np.exp(-t * 12)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((sound / np.abs(sound).max() * 0.6 * 32767).astype(np.int16).tobytes())
