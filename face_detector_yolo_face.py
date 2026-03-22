from ultralytics import YOLO
import numpy as np

model = YOLO("yolov8n.pt") 

def detect_faces_yolo_face(image_path):
    results = model(image_path)

    print(len(results[0].boxes))

    boxes = []

    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        if cls != 0:
            continue

        if conf < 0.35:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        boxes.append([x1, y1, x2, y2])

    return np.array(boxes)
