"""Per-frame semantic channels from MediaPipe: hands, head pose, face blendshapes.

Run with the lab venv (MediaPipe is not an engine dependency):

    /data/dh-engine-lab/action-lab/venv-eval/bin/python -m \
        engine.tests.action_lab.signals --package DIR --out DIR/signals.json

This is the sensor layer of the action evaluation, and it exists because the
pixel layer is not good enough: a mean-absolute-difference cannot tell "the hand
is still on the cheek" from "the whole shot drifted", and on this avatar the
control arm - no gesture at all - drifts as far from its own starting frame as a
gesture does.  What *is* separable is semantics:

* where the hands are relative to the face box (hand landmarks),
* how the head is oriented (face mesh geometry),
* what the face is doing (blendshapes: smile, jaw, blink, brow).

Everything is normalised by the face box, so the numbers survive the shot
drifting and hold at 256x416 and at the SR 512x832 the console shows.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

log = logging.getLogger("action_lab.signals")

MODEL_DIR = Path("/data/dh-engine-lab/action-lab/models")
HAND_MODEL = MODEL_DIR / "hand_landmarker.task"
FACE_MODEL = MODEL_DIR / "blaze_face_short_range.tflite"
FACE_LANDMARK_MODEL = MODEL_DIR / "face_landmarker.task"
POSE_MODEL = MODEL_DIR / "pose_landmarker_lite.task"

# Pose landmarks.  The hand model loses the hand exactly when it matters - a
# palm over the mouth or flat against the cheek - while the body model still
# finds the wrist, so "is the hand up" is read from the wrist and the detailed
# hand shape (where the hand model does work) from the palm.
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
POSE_VISIBILITY = 0.4

# Size the aligned head+shoulders crop is resampled to before comparing frames.
ALIGN_SIZE = (56, 88)

# Hand landmarks: the mean of these tracks "where is the hand" even when the
# fingers curl.
PALM = (0, 5, 9, 13, 17)
# Face mesh points used for head geometry (478-point canonical mesh).
NOSE_TIP = 1
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
LEFT_EYE_UPPER, LEFT_EYE_LOWER = 159, 145
RIGHT_EYE_UPPER, RIGHT_EYE_LOWER = 386, 374
MOUTH_LEFT, MOUTH_RIGHT = 61, 291

# A palm inside the face box grown by this much (in face heights) is contact.
CONTACT_MARGIN = 0.15
# Below the chin by this much of the face height counts as "down".
DOWN_BELOW_CHIN = 0.85

BLENDSHAPES = (
    "mouthSmileLeft",
    "mouthSmileRight",
    "jawOpen",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "mouthPucker",
)
# Channels that must be *held*, not just touched: a blink and a wink both spike
# eye asymmetry, and only the wink stays.
SUSTAINED = {"blink_asym": 0.08}


def _build(min_confidence: float):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(HAND_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
    )
    faces = vision.FaceDetector.create_from_options(
        vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
            min_detection_confidence=0.3,
        )
    )
    mesh = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARK_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
    )
    pose = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(POSE_MODEL)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.2,
            min_pose_presence_confidence=0.2,
            min_tracking_confidence=0.2,
        )
    )
    return hands, faces, mesh, pose


def _head_channels(points: np.ndarray, box: list[float]) -> dict[str, float]:
    """Head orientation as face-box-relative geometry, in face-width units."""
    width = max(1e-3, box[2] - box[0])
    height = max(1e-3, box[3] - box[1])
    centre_x = (box[0] + box[2]) / 2
    eye_centre_y = (points[LEFT_EYE_OUTER][1] + points[RIGHT_EYE_OUTER][1]) / 2
    nose = points[NOSE_TIP]
    eye_line = points[RIGHT_EYE_OUTER] - points[LEFT_EYE_OUTER]
    mouth_width = float(np.linalg.norm(points[MOUTH_RIGHT] - points[MOUTH_LEFT])) / width
    left_eye = abs(points[LEFT_EYE_LOWER][1] - points[LEFT_EYE_UPPER][1]) / height
    right_eye = abs(points[RIGHT_EYE_LOWER][1] - points[RIGHT_EYE_UPPER][1]) / height
    return {
        # yaw: the nose slides towards the side the head is turned to.
        "head_yaw": float((nose[0] - centre_x) / width),
        # pitch: the nose slides down the face as the head tips forward.
        "head_pitch": float((nose[1] - eye_centre_y) / height),
        "head_roll": float(np.degrees(np.arctan2(eye_line[1], eye_line[0]))),
        # Foreshortening: a head tipping forward or back shortens the projected
        # face, which moves the nose towards the chin or the forehead.
        "face_aspect": float((box[3] - box[1]) / width),
        "eye_to_chin": float((points[152][1] - eye_centre_y) / height),
        "nose_to_chin": float((points[152][1] - nose[1]) / height),
        "mouth_width": float(mouth_width),
        "blink_left": float(left_eye),
        "blink_right": float(right_eye),
    }


def frame_signals(package_dir: Path, *, scale: float = 2.0) -> list[dict[str, Any]]:
    """One record per frame, in media-clock order."""
    from mediapipe import Image as MpImage
    from mediapipe import ImageFormat
    from PIL import Image

    rows = [
        json.loads(line)
        for line in (package_dir / "frames.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    rows = [row for row in rows if row.get("pts_ms") is not None]
    rows.sort(key=lambda row: row["pts_ms"])
    hands, faces, mesh, pose = _build(0.2)
    records: list[dict[str, Any]] = []
    for row in rows:
        with Image.open(package_dir / row["file"]) as image:
            rgb = image.convert("RGB")
            if scale != 1.0:
                rgb = rgb.resize(
                    (int(rgb.width * scale), int(rgb.height * scale)), Image.LANCZOS
                )
            array = np.asarray(rgb, dtype=np.uint8)
        mp_image = MpImage(image_format=ImageFormat.SRGB, data=array)
        px_h, px_w = array.shape[:2]
        height, width = px_h, px_w
        hand_result = hands.detect(mp_image)
        face_result = faces.detect(mp_image)
        mesh_result = mesh.detect(mp_image)
        pose_result = pose.detect(mp_image)

        box = None
        if face_result.detections:
            detected = face_result.detections[0].bounding_box
            box = [
                float(detected.origin_x) / width,
                float(detected.origin_y) / height,
                float(detected.origin_x + detected.width) / width,
                float(detected.origin_y + detected.height) / height,
            ]
        elif mesh_result.face_landmarks:
            points = np.array(
                [
                    [item.x, item.y]
                    for item in mesh_result.face_landmarks[0]
                ]
            )
            box = [
                float(points[:, 0].min()),
                float(points[:, 1].min()),
                float(points[:, 0].max()),
                float(points[:, 1].max()),
            ]

        record: dict[str, Any] = {
            "t": round(row["pts_ms"] / 1000.0, 3),
            "box": None if box is None else [round(value, 5) for value in box],
            "hands": [],
            "blend": {},
            "pose": {},
        }
        if box is not None:
            # Head plus shoulders, aligned to the face box: this is the crop the
            # appearance channel compares, so framing drift cancels out and only
            # a real change (a hand at the mouth, a hug, a shoulder bared) shows.
            face_w = box[2] - box[0]
            face_h = box[3] - box[1]
            crop = (
                max(0, int((box[0] - 0.55 * face_w) * px_w)),
                max(0, int((box[1] - 0.35 * face_h) * px_h)),
                min(px_w, int((box[2] + 0.55 * face_w) * px_w)),
                min(px_h, int((box[3] + 1.60 * face_h) * px_h)),
            )
            if crop[2] - crop[0] > 8 and crop[3] - crop[1] > 8:
                record["aligned"] = (
                    rgb.crop(crop).resize(ALIGN_SIZE, Image.BILINEAR).convert("L")
                )
        for index, landmarks in enumerate(hand_result.hand_landmarks):
            points = np.array([[item.x, item.y] for item in landmarks], dtype=float)
            label = ""
            if index < len(hand_result.handedness):
                label = hand_result.handedness[index][0].category_name
            record["hands"].append(
                {
                    "label": label,
                    "palm": points[list(PALM)].mean(axis=0).round(5).tolist(),
                    "index_tip": points[8].round(5).tolist(),
                    "wrist": points[0].round(5).tolist(),
                }
            )
        if mesh_result.face_landmarks:
            points = np.array(
                [[item.x, item.y] for item in mesh_result.face_landmarks[0]], dtype=float
            )
            record["head"] = (
                _head_channels(points, box) if box is not None else {}
            )
            if mesh_result.facial_transformation_matrixes:
                matrix = np.array(
                    mesh_result.facial_transformation_matrixes[0], dtype=float
                ).reshape(4, 4)
                rotation = matrix[:3, :3]
                # Degrees, from the canonical-face transform MediaPipe returns.
                record["head"]["head_pitch_m"] = float(
                    np.degrees(np.arcsin(np.clip(rotation[1, 2], -1.0, 1.0)))
                )
                record["head"]["head_yaw_m"] = float(
                    np.degrees(
                        np.arctan2(-rotation[0, 2], rotation[2, 2])
                    )
                )
                record["head"]["head_roll_m"] = float(
                    np.degrees(np.arctan2(-rotation[1, 0], rotation[1, 1]))
                )
            if mesh_result.face_blendshapes:
                scores = {
                    item.category_name: float(item.score)
                    for item in mesh_result.face_blendshapes[0]
                }
                record["blend"] = {
                    name: round(scores.get(name, 0.0), 4) for name in BLENDSHAPES
                }
        if pose_result.pose_landmarks:
            points = pose_result.pose_landmarks[0]
            for name, index in (
                ("left_shoulder", LEFT_SHOULDER),
                ("right_shoulder", RIGHT_SHOULDER),
                ("left_elbow", LEFT_ELBOW),
                ("right_elbow", RIGHT_ELBOW),
                ("left_wrist", LEFT_WRIST),
                ("right_wrist", RIGHT_WRIST),
            ):
                item = points[index]
                visibility = getattr(item, "visibility", 1.0)
                if visibility is None or visibility < POSE_VISIBILITY:
                    continue
                record["pose"][name] = [round(item.x, 5), round(item.y, 5)]
        records.append(record)
    return records


def to_channels(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten one frame's signals into the channel values the verdicts use."""
    series: list[dict[str, Any]] = []
    last_box: Optional[list[float]] = None
    for record in records:
        box = record["box"] or last_box
        last_box = box
        channel: dict[str, Any] = {"t": record["t"]}
        head = record.get("head") or {}
        channel.update({name: head.get(name) for name in (
            "head_yaw", "head_pitch", "head_roll", "mouth_width",
            "blink_left", "blink_right", "face_aspect", "eye_to_chin",
            "nose_to_chin", "head_pitch_m", "head_yaw_m", "head_roll_m",
        )})
        blend = record.get("blend") or {}
        channel["smile"] = (
            (blend.get("mouthSmileLeft", 0.0) + blend.get("mouthSmileRight", 0.0)) / 2
            if blend
            else None
        )
        channel["jaw_open"] = blend.get("jawOpen")
        channel["blink_asym"] = (
            abs(blend.get("eyeBlinkLeft", 0.0) - blend.get("eyeBlinkRight", 0.0))
            if blend
            else None
        )
        channel["brow_up"] = (
            max(
                blend.get("browInnerUp", 0.0),
                blend.get("browOuterUpLeft", 0.0),
                blend.get("browOuterUpRight", 0.0),
            )
            if blend
            else None
        )
        channel["blink_geo"] = (
            abs((channel["blink_left"] or 0.0) - (channel["blink_right"] or 0.0))
            if channel["blink_left"] is not None
            else None
        )
        # Hands, judged against the face box of the same frame.
        state = "absent"
        palm = None
        if record["hands"] and box is not None:
            height = max(1e-3, box[3] - box[1])
            palm = min(
                (hand["palm"] for hand in record["hands"]),
                key=lambda point: abs(point[1] - (box[1] + box[3]) / 2),
            )
            inside_x = box[0] - CONTACT_MARGIN * height <= palm[0] <= (
                box[2] + CONTACT_MARGIN * height
            )
            inside_y = box[1] - CONTACT_MARGIN * height <= palm[1] <= (
                box[3] + CONTACT_MARGIN * height
            )
            if inside_x and inside_y:
                state = "contact"
            elif palm[1] <= box[3]:
                state = "raised"
            elif palm[1] <= box[3] + DOWN_BELOW_CHIN * height:
                state = "chest"
            else:
                state = "down"
        channel["hand_state"] = state
        channel["box"] = None if box is None else [round(value, 5) for value in box]
        channel["palm"] = palm
        channel["hands"] = len(record["hands"])
        channel["hand_up"] = 1.0 if state in {"contact", "raised"} else 0.0
        # Arms crossed over the chest (a hug) never put the palm above the chin,
        # so they need their own channel.
        channel["hand_chest"] = 1.0 if state == "chest" else 0.0
        channel["hand_face"] = 1.0 if state == "contact" else 0.0
        channel["hand_visible"] = 1.0 if record["hands"] else 0.0
        # Wrists, which survive a hand covering the face.  The resting pose has
        # the hands out of frame, so "a wrist is above the shoulder line" is
        # already evidence that the arm came up.
        pose_points = record.get("pose") or {}
        shoulders = [
            pose_points[name]
            for name in ("left_shoulder", "right_shoulder")
            if name in pose_points
        ]
        wrists = {
            name: pose_points[name]
            for name in ("left_wrist", "right_wrist")
            if name in pose_points
        }
        channel["wrist_visible"] = 1.0 if wrists else 0.0
        channel["wrist_y"] = None
        channel["wrist_high"] = 0.0
        channel["wrist_at_head"] = 0.0
        if wrists:
            highest = min(wrists.values(), key=lambda point: point[1])
            channel["wrist_y"] = round(highest[1], 4)
            if shoulders:
                shoulder_y = sum(point[1] for point in shoulders) / len(shoulders)
                channel["wrist_high"] = 1.0 if highest[1] < shoulder_y - 0.02 else 0.0
            if box is not None:
                height = max(1e-3, box[3] - box[1])
                nearest = min(wrists.values(), key=lambda point: point[1])
                inside_x = box[0] - 0.45 * height <= nearest[0] <= (
                    box[2] + 0.45 * height
                )
                inside_y = box[1] - 0.45 * height <= nearest[1] <= (
                    box[3] + 0.45 * height
                )
                channel["wrist_at_head"] = 1.0 if inside_x and inside_y else 0.0
        series.append(channel)
    return series


def add_appearance(
    series: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    cmd_sec: float,
) -> None:
    """Appearance change of the head+shoulders region, aligned to the face box.

    The pixel layer in :mod:`engine.tests.action_lab.metrics` is unusable on this
    avatar: the idle video drifts as far from its own starting frame as a gesture
    does, because the shot slowly rescales.  Aligning every frame to its own face
    box cancels exactly that drift, so what is left is the change *inside* the
    person: a hand at the mouth, a hug, a shoulder slipping out of the top.
    """
    import numpy as np

    crops = [record.get("aligned") for record in records]
    if len(crops) != len(series):
        return
    baseline = [
        np.asarray(crop, dtype=np.float32)
        for record, crop in zip(records, crops)
        if crop is not None and cmd_sec - 3.0 <= record["t"] <= cmd_sec - 0.3
    ]
    if len(baseline) < 4:
        for channel in series:
            channel["body_change"] = None
        return
    steps = [
        float(np.mean(np.abs(right - left)))
        for left, right in zip(baseline, baseline[1:])
    ]
    noise = max(float(np.median(steps)), 0.25)
    for channel, crop in zip(series, crops):
        if crop is None:
            channel["body_change"] = None
            continue
        picture = np.asarray(crop, dtype=np.float32)
        channel["body_change"] = round(
            min(float(np.mean(np.abs(picture - item))) for item in baseline) / noise, 3
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--out", default="")
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument(
        "--cmd-sec",
        type=float,
        default=None,
        help="media time of the gesture command, for the appearance baseline",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    package_dir = Path(args.package)
    records = frame_signals(package_dir, scale=args.scale)
    channels = to_channels(records)
    if args.cmd_sec is not None:
        add_appearance(channels, records, cmd_sec=args.cmd_sec)
    out = Path(args.out) if args.out else package_dir / "signals.json"
    out.write_text(json.dumps(channels, ensure_ascii=False), encoding="utf-8")
    visible = sum(1 for item in channels if item["hand_visible"])
    log.info(
        "%d frames, hands visible in %d, head pose in %d",
        len(channels),
        visible,
        sum(1 for item in channels if item.get("head_pitch") is not None),
    )
    print(json.dumps({"frames": len(channels), "hand_visible": visible, "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
