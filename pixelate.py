import cv2

def pixelate_faces(image, boxes, blocks=5):
    for (x1, y1, x2, y2) in boxes:
        face = image[y1:y2, x1:x2]

        if face.size == 0:
            continue

        h, w = face.shape[:2]

        small = cv2.resize(face, (blocks, blocks), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

        image[y1:y2, x1:x2] = pixelated

    return image
