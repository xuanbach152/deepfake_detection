import os
import cv2
import torch
import numpy as np
from PIL import Image
from utils.image_model import crop_face, predict_image, load_image_model, DEVICE

THRESHOLD = 0.56


def predict_video(model, video_path, max_frames=20):
    if model is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models", "effnet_b4_v2.pth"
        )
        model = load_image_model(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"verdict": "UNKNOWN", "confidence": 0, "fake_count": 0,
                "real_count": 0, "total": 0, "frames": [], "images": []}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = max(cap.get(cv2.CAP_PROP_FPS), 1)
    indices = np.linspace(0, total_frames - 1, min(max_frames, total_frames), dtype=int)

    results = []
    frame_images = []

    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        face, found = crop_face(pil)
        if not found:
            face = pil

        result = predict_image(model, face)

        results.append({
            "fake_prob": result["fake_prob"],
            "real_prob": result["real_prob"],
            "label": result["label"],
            "time": round(i / fps, 1),
        })
        frame_images.append(face)

    cap.release()

    if not results:
        return {"verdict": "UNKNOWN", "confidence": 0, "fake_count": 0,
                "real_count": 0, "total": 0, "frames": [], "images": []}

    fake_count = sum(1 for r in results if r["label"] == "FAKE")
    real_count = len(results) - fake_count

    avg_fake = np.mean([r["fake_prob"] for r in results])
    avg_real = np.mean([r["real_prob"] for r in results])

    if fake_count > real_count:
        verdict = "FAKE"
        confidence = avg_fake
    else:
        verdict = "REAL"
        confidence = avg_real

    return {
        "verdict": verdict,
        "confidence": confidence,
        "fake_count": fake_count,
        "real_count": real_count,
        "total": len(results),
        "frames": results,
        "images": frame_images,
    }