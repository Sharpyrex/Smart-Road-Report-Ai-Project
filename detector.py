import os
import random

CLASSES = ["D00", "D10", "D20", "D40"]  # same order as training


class YoloDetector:
    def __init__(self, model_path):
        from ultralytics import YOLO  # imported lazily so tests can run without it
        self.model = YOLO(model_path)

    def predict(self, bgr, conf=0.25):
        h, w = bgr.shape[:2]
        r = self.model.predict(bgr, conf=conf, imgsz=640, verbose=False)[0]
        out = []
        for b in r.boxes:
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
            out.append({"cls": CLASSES[int(b.cls)], "conf": round(float(b.conf), 3),
                        "box": [x1, y1, x2, y2], "area_ratio": (x2 - x1) * (y2 - y1) / (w * h)})
        return out


class MockDetector:
    """FOR TESTING ONLY (MOCK_DETECTOR=1): fake detections, deterministic per image."""

    def predict(self, bgr, conf=0.25):
        h, w = bgr.shape[:2]
        rnd = random.Random(int(bgr.mean() * 1000))
        out = []
        for _ in range(rnd.randint(0, 3)):
            bw, bh = rnd.uniform(0.1, 0.4) * w, rnd.uniform(0.1, 0.3) * h
            x, y = rnd.uniform(0, w - bw), rnd.uniform(0, h - bh)
            out.append({"cls": rnd.choice(CLASSES), "conf": round(rnd.uniform(0.3, 0.9), 3),
                        "box": [x, y, x + bw, y + bh], "area_ratio": bw * bh / (w * h)})
        return out


_det = None


def get_detector(model_path):
    global _det
    if _det is None:
        if os.environ.get("MOCK_DETECTOR") == "1":
            _det = MockDetector()
        else:
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model tidak ditemukan: {model_path}. Taruh best.pt di folder models/.")
            _det = YoloDetector(model_path)
    return _det
