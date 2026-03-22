from ultralytics import YOLO
import numpy as np

model = YOLO("yolov8n.pt")

def detect_faces(image_path):
    results = model(image_path)

    boxes = []

    for box in results[0].boxes:
        conf = float(box.conf[0])

        if conf < 0.35:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        w = x2 - x1
        h = y2 - y1

        if w < 60 or h < 100:
            continue

        ratio = w / h
        if ratio < 0.3 or ratio > 1.2:
            continue

        face_w = int(w * 0.45)
        face_h = int(h * 0.3)

        face_x1 = x1 + (w - face_w) // 2
        face_y1 = y1
        face_x2 = face_x1 + face_w
        face_y2 = face_y1 + face_h

        boxes.append([face_x1, face_y1, face_x2, face_y2])

    return np.array(boxes)

