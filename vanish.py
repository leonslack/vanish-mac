"""Vanish from your webcam with a gesture. Output goes to the OBS virtual camera.

Gestures (again to come back):
  V sign                         -> dissolve
  index + middle on the forehead -> teleport (hold 1 s)
  palms together at the chest    -> crows

Keys in the preview window: v / g / i = trigger by hand, b = recapture background, q = quit.
"""
import argparse
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from effects import Crows, Dissolve, Teleport, composite, to_u8

HERE = Path(__file__).parent
MODELS = "https://storage.googleapis.com/mediapipe-models/"
HAND_MODEL = ("hand_landmarker.task", MODELS + "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task")
FACE_MODEL = ("blaze_face_short_range.tflite",
              MODELS + "face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
SEGMENT_MODEL = ("selfie_segmenter.tflite",
                 MODELS + "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite")
EFFECTS = {"v": Dissolve, "goku": Teleport, "itachi": Crows}
HOLD_SECONDS = {"v": 0.4, "goku": 1.0, "itachi": 0.4}  # so a passing hand doesn't trigger
KEYS = {ord("v"): "v", ord("g"): "goku", ord("i"): "itachi"}
BACKGROUND_SECONDS = 4
WINDOW = "VanishCam"
DILATE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # ~12 px at full size


def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def _two_fingers(lm):
    """Index and middle extended, ring and pinky folded, in any hand orientation."""
    wrist = lm[0]
    extended = lambda tip, pip: _dist(wrist, lm[tip]) > _dist(wrist, lm[pip]) * 1.1
    folded = lambda tip, pip: _dist(wrist, lm[tip]) < _dist(wrist, lm[pip])
    return extended(8, 6) and extended(12, 10) and folded(16, 14) and folded(20, 18)


def _spread(lm):
    return _dist(lm[8], lm[12]) > _dist(lm[5], lm[9]) * 1.3


def is_v_sign(lm):
    return _two_fingers(lm) and _spread(lm)


def forehead(detection, w, h):
    """(x, y, eye_distance) in pixels, from the face detector's eye keypoints."""
    right, left = detection.keypoints[0], detection.keypoints[1]
    ex, ey = (right.x + left.x) / 2 * w, (right.y + left.y) / 2 * h
    d = math.hypot((right.x - left.x) * w, (right.y - left.y) * h)
    return ex, ey - 0.7 * d, d


def is_forehead_touch(lm, face, w, h):
    """Index and middle together, with their tips on the forehead."""
    if face is None or not _two_fingers(lm) or _spread(lm):
        return False
    tx, ty = (lm[8].x + lm[12].x) / 2 * w, (lm[8].y + lm[12].y) / 2 * h
    return math.hypot(tx - face[0], ty - face[1]) < face[2]


def is_hands_together(hands, face, w, h):
    """Both palms touching, below the face."""
    if len(hands) < 2:
        return False
    (ax, ay), (bx, by) = [(hand[9].x * w, hand[9].y * h) for hand in hands[:2]]
    size = sum(math.hypot((hand[9].x - hand[0].x) * w, (hand[9].y - hand[0].y) * h) for hand in hands[:2]) / 2
    below_face = face is None or min(ay, by) > face[1] + 2 * face[2]
    return below_face and math.hypot(ax - bx, ay - by) < size


def detect_gesture(hands, face, w, h):
    if is_hands_together(hands, face, w, h):
        return "itachi"
    if any(is_forehead_touch(hand, face, w, h) for hand in hands):
        return "goku"
    if any(is_v_sign(hand) for hand in hands):
        return "v"
    return None


def person_mask(confidence):
    """Soft 0..1 mask, grown a little so no edge of you stays visible while hidden."""
    h, w = confidence.shape[:2]
    small = cv2.resize(confidence, (w // 4, h // 4), interpolation=cv2.INTER_AREA)  # 4x less work
    m = np.clip((small - 0.3) / 0.4, 0, 1).astype(np.float32)
    m = cv2.GaussianBlur(cv2.dilate(m, DILATE), (9, 9), 0)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)


def model_path(model):
    name, url = model
    path = HERE / name
    if not path.exists():
        print(f"Downloading {name}...")
        urllib.request.urlretrieve(url, path)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 is your iPhone)")
    parser.add_argument("--no-virtual", action="store_true", help="preview window only")
    parser.add_argument("--live-room", action="store_true",
                        help="keep the room live while hidden (only works without a visible shadow)")
    args = parser.parse_args()

    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    video = vision.RunningMode.VIDEO
    hand_detector = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path(HAND_MODEL)), running_mode=video, num_hands=2))
    face_detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path(FACE_MODEL)), running_mode=video))
    segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=model_path(SEGMENT_MODEL)), running_mode=video,
        output_confidence_masks=True, output_category_mask=False))

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Cannot read the camera. Allow your terminal in "
                         "System Settings > Privacy & Security > Camera, or try --camera 1.")
    h, w = frame.shape[:2]

    cam = None
    if not args.no_virtual:
        import pyvirtualcam
        cam = pyvirtualcam.Camera(w, h, cap.get(cv2.CAP_PROP_FPS) or 30)
        print(f"Sending video to: {cam.device}")

    def show(out, preview=None):
        if cam:
            cam.send(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        cv2.imshow(WINDOW, out if preview is None else preview)
        return cv2.waitKey(1) & 0xFF

    def capture_background():
        """Count down while the user leaves the frame, then average a few frames."""
        end = time.monotonic() + BACKGROUND_SECONDS
        while (left := end - time.monotonic()) > 0:
            ok, frame = cap.read()
            preview = frame.copy()
            cv2.putText(preview, f"Leave the frame: {left:.0f}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            show(frame, preview)  # the meeting sees the plain video, never the text
        frames = [cap.read()[1].astype(np.float32) for _ in range(15)]
        return np.mean(frames, axis=0)

    background = capture_background()
    print(__doc__)
    state, effect, started = "visible", None, 0.0
    gesture_now, held_since, armed = None, 0.0, True
    face, manual = None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic()
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ts = int(now * 1000)
        hands = hand_detector.detect_for_video(image, ts).hand_landmarks
        faces = face_detector.detect_for_video(image, ts).detections
        if faces:
            face = forehead(faces[0], w, h)  # keep the last one: the hand may hide the face
        mask = person_mask(segmenter.segment_for_video(image, ts).confidence_masks[-1].numpy_view())

        gesture = detect_gesture(hands, face, w, h)
        if gesture != gesture_now:
            gesture_now, held_since = gesture, now
        if gesture is None:
            armed = True  # must drop the gesture before it can toggle again
        name = manual or (gesture if armed and gesture and now - held_since >= HOLD_SECONDS[gesture] else None)
        manual = None
        if name and state in ("visible", "hidden"):
            state = "vanishing" if state == "visible" else "appearing"
            effect, started, armed = EFFECTS[name](mask), now, False

        progress = min((now - started) / effect.duration, 1.0) if effect else 0.0
        if progress == 1.0 and state in ("vanishing", "appearing"):
            state = "hidden" if state == "vanishing" else "visible"

        if state == "visible":
            out = frame
        else:
            v = 1.0 if state == "hidden" else progress if state == "vanishing" else 1 - progress
            live = frame.astype(np.float32)
            if not args.live_room:
                # fade the whole room to the captured background, so your shadow goes with you
                live = cv2.addWeighted(live, 1 - v, background, v, 0)
            out = to_u8(composite(live, background, mask)) if state == "hidden" else effect.render(live, background, mask, v)

        key = show(out)
        if key in (ord("q"), 27):
            break
        manual = KEYS.get(key)
        if key == ord("b"):
            background = capture_background()

    cap.release()
    if cam:
        cam.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
