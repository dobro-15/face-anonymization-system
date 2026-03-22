import cv2
from src.detectors.face_detector import detect_faces
from src.anonymizers.blur import blur_faces

image_path = "data/input/test.jpg"
output_path = "data/output/test_blur.jpg"

boxes = detect_faces(image_path)

image = cv2.imread(image_path)

blurred = blur_faces(image, boxes)

cv2.imwrite(output_path, blurred)

print("Готово")
cv2.imshow("Result", blurred)
cv2.waitKey(0)
cv2.destroyAllWindows()
