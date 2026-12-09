from types import SimpleNamespace as P

import numpy as np

from effects import Crows, Dissolve, Teleport, composite, to_u8
from vanish import detect_gesture

# Hand pointing up, wrist at the bottom; x of each finger column.
COLUMNS = {"index": (5, 0.45), "middle": (9, 0.52), "ring": (13, 0.58), "pinky": (17, 0.63)}
W = H = 1000


def hand(extended, tip_x=None, shift=0.0):
    lm = [P(x=0.5 + shift, y=0.9)] + [P(x=0.4 + shift, y=0.8)] * 4 + [None] * 16
    for finger, (base, x) in COLUMNS.items():
        x += shift
        tx = (tip_x or {}).get(finger, x - shift) + shift
        lm[base] = P(x=x, y=0.7)
        lm[base + 1] = P(x=x, y=0.6)
        lm[base + 2] = P(x=x, y=0.5)
        lm[base + 3] = P(x=tx, y=0.45) if finger in extended else P(x=x, y=0.72)
    return lm


V = hand({"index", "middle"}, {"index": 0.38, "middle": 0.6})
TOGETHER = hand({"index", "middle"}, {"index": 0.47, "middle": 0.51})  # tips meet at (490, 450)
PALM_FINGERS = {"index", "middle", "ring", "pinky"}
PALM = hand(PALM_FINGERS)


def test_v_sign():
    assert detect_gesture([V], None, W, H) == "v"


def test_fist_and_open_palm_do_nothing():
    assert detect_gesture([hand(set())], None, W, H) is None
    assert detect_gesture([PALM], None, W, H) is None


def test_forehead_touch():
    on_forehead = (490, 450, 60)
    assert detect_gesture([TOGETHER], on_forehead, W, H) == "goku"
    assert detect_gesture([TOGETHER], (490, 100, 60), W, H) is None  # fingers far from the face
    assert detect_gesture([TOGETHER], None, W, H) is None  # no face seen yet
    assert detect_gesture([V], on_forehead, W, H) == "v"  # spread fingers are a V, not a teleport


def test_hands_together():
    assert detect_gesture([PALM, hand(PALM_FINGERS, shift=0.05)], None, W, H) == "itachi"
    assert detect_gesture([PALM, hand(PALM_FINGERS, shift=0.4)], None, W, H) is None  # hands apart
    assert detect_gesture([PALM, hand(PALM_FINGERS, shift=0.05)], (500, 650, 60), W, H) is None  # at face height


def frames():
    live = np.full((90, 160, 3), 200, np.float32)
    bg = np.zeros_like(live)
    mask = np.zeros((90, 160), np.float32)
    mask[20:80, 60:100] = 1
    return live, bg, mask


def test_effects_start_visible_and_end_hidden():
    live, bg, mask = frames()
    hidden = to_u8(composite(live, bg, mask))
    for effect in (Dissolve(mask), Teleport(mask)):
        assert (effect.render(live, bg, mask, 0) == live).all()
        assert (effect.render(live, bg, mask, 1) == hidden).all()
    crows = Crows(mask)
    assert (crows.render(live, bg, mask, 0) == live).all()
    middle = crows.render(live, bg, mask, 0.5)
    assert middle.shape == live.shape and (middle != live).any()
