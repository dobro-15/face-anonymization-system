import cv2

def blur_faces(image, boxes):
    if len(boxes) == 0:
        return image

    for (x1, y1, x2, y2) in boxes:
        face = image[y1:y2, x1:x2]

        if face.size == 0:
            continue

        blurred_face = cv2.GaussianBlur(face, (51, 51), 0)
        image[y1:y2, x1:x2] = blurred_face

    return image
