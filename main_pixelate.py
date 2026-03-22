import cv2
from src.detectors.face_detector import detect_faces
from src.anonymizers.pixelate import pixelate_faces

image_path = "data/input/test.jpg"
output_path = "data/output/test_pixelate.jpg"

boxes = detect_faces(image_path)

image = cv2.imread(image_path)

result = pixelate_faces(image, boxes)

cv2.imwrite(output_path, result)

print("Готово (pixelate)")

cv2.imshow("Result", result)
cv2.waitKey(0)
cv2.destroyAllWindows()
