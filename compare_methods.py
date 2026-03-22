import cv2
from src.detectors.face_detector import detect_faces
from src.detectors.face_detector_yolo_face import detect_faces_yolo_face
from src.anonymizers.blur import blur_faces
from src.anonymizers.pixelate import pixelate_faces

image_path = "data/input/test.jpg"

image = cv2.imread(image_path)

boxes_default = detect_faces(image_path)
boxes_face = detect_faces_yolo_face(image_path)

image_blur_default = image.copy()
image_pixel_default = image.copy()

image_blur_face = image.copy()
image_pixel_face = image.copy()

result_blur_default = blur_faces(image_blur_default, boxes_default)
result_pixel_default = pixelate_faces(image_pixel_default, boxes_default)

result_blur_face = blur_faces(image_blur_face, boxes_face)
result_pixel_face = pixelate_faces(image_pixel_face, boxes_face)

cv2.imwrite("data/output/compare_blur_default.jpg", result_blur_default)
cv2.imwrite("data/output/compare_pixel_default.jpg", result_pixel_default)

cv2.imwrite("data/output/compare_blur_face.jpg", result_blur_face)
cv2.imwrite("data/output/compare_pixel_face.jpg", result_pixel_face)

print("Сохранено")
print("Сравнение двух детекторов выполнено")
