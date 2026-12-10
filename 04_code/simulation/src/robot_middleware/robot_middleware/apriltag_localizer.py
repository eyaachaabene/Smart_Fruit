#!/usr/bin/env python3
import paho.mqtt.client as mqtt
import numpy as np
import cv2
import base64, json, io, time
from PIL import Image
import pupil_apriltags as apriltag

# ── CONFIG ──────────────────────────────────────────────
BROKER   = "192.168.42.53"
SUB      = "strawberry/detection"
PUB      = "strawberry/position"

TAG_ROBOT_CORNERS = {
    0: (-86.5, 249.0),    # top left
    1: (164.5, 249.0),    # top right
    2: (164.5, 117.0),    # bottom right
    3: (-86.5, 117.0),    # bottom left
}
TAG_OUTER_CORNER_IDX = {
    0: 2,
    1: 3,
    2: 2,
    3: 2,
}
# ────────────────────────────────────────────────────────

def get_preprocessed_images(gray):
    clahe  = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    h, w   = gray.shape
    up     = cv2.resize(gray, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
    return [
        ("raw",             gray),
        ("clahe",           clahe.apply(gray)),
        ("sharp",           cv2.filter2D(gray, -1, kernel)),
        ("otsu",            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]),
        ("adaptive",        cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, 10)),
        ("upscale2x",       up),
        ("upscale2x+clahe", clahe.apply(up)),
        ("histeq",          cv2.equalizeHist(gray)),
        ("blur3",           cv2.GaussianBlur(gray, (3,3), 0)),
        ("morph_close",     cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)))),
    ]

def detect_tags(img_bgr):
    gray     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    variants = get_preprocessed_images(gray)
    param_sets = [
        dict(quad_decimate=1.0, quad_sigma=0.0, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=1.0, quad_sigma=0.8, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=1.0, quad_sigma=0.0, refine_edges=False, decode_sharpening=0.5),
        dict(quad_decimate=1.5, quad_sigma=0.5, refine_edges=True,  decode_sharpening=0.25),
        dict(quad_decimate=2.0, quad_sigma=0.0, refine_edges=True,  decode_sharpening=0.0),
    ]
    best = {}
    for params in param_sets:
        detector = apriltag.Detector(families="tag36h11", nthreads=4, **params)
        for name, img in variants:
            try:
                results = detector.detect(img)
            except Exception:
                continue
            scale = 0.5 if "upscale2x" in name else 1.0
            for r in results:
                tid    = r.tag_id
                margin = r.decision_margin
                if tid not in best or margin > best[tid][1]:
                    if scale != 1.0:
                        r.corners = r.corners * scale
                        r.center  = r.center  * scale
                    best[tid] = (r, margin)
        if len(best) >= 4:
            break
    return [v[0] for v in best.values()]

def build_homography(detections):
    cam_pts, rob_pts = [], []
    for det in detections:
        tid = det.tag_id
        if tid not in TAG_ROBOT_CORNERS:
            continue
        cam_pts.append(det.center)
        rob_pts.append(TAG_ROBOT_CORNERS[tid])
    H, _ = cv2.findHomography(
        np.array(cam_pts, dtype=np.float32),
        np.array(rob_pts, dtype=np.float32),
        cv2.RANSAC, 5.0
    )
    return H

def pixel_to_robot(H, px, py):
    pt  = np.array([[[float(px), float(py)]]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, H)
    return float(out[0,0,0]), float(out[0,0,1])


client = mqtt.Client()

def on_message(c, userdata, msg):
    try:
        data      = json.loads(msg.payload)
        img_bytes = base64.b64decode(data["image"])
        pil_img   = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_bgr   = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        detections = detect_tags(img_bgr)
        if len(detections) < 4:
            print(f"[SKIP] only {len(detections)}/4 tags found")
            return

        H = build_homography(detections)
        for d in detections:
            print(d.tag_id, pixel_to_robot(H, *d.corners[TAG_OUTER_CORNER_IDX[d.tag_id]]))
        cx, cy = float(data["centerX"]), float(data["centerY"])
        rx, ry = pixel_to_robot(H, cx, cy)

        result = json.dumps({
            "robot_x_mm": round(rx, 2),
            "robot_y_mm": round(ry, 2),
            "centerX":    round(cx, 2),
            "centerY":    round(cy, 2),
            "timestamp":  round(time.time(), 4),
        })
        c.publish(PUB, result)
        print(f"[OK] pixel=({cx:.1f},{cy:.1f}) → robot=({rx:.1f},{ry:.1f}) mm")

    except Exception as e:
        print(f"[ERROR] {e}")

client.on_message = on_message
client.connect(BROKER, 1883)
client.subscribe(SUB)
print(f"Listening on '{SUB}', publishing to '{PUB}' ...")
client.loop_forever()
