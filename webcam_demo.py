
import cv2
import tempfile
from pathlib import Path

from src.predict import FacePredictor


predictor = FacePredictor()

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not open camera")
    exit()

temp_dir = Path(tempfile.gettempdir())
image_path = temp_dir / "webcam_frame.jpg"

print("Press Q to quit")

while True:

    ret, frame = camera.read()

    if not ret:
        break

    cv2.imwrite(str(image_path), frame)

    try:
        results, output_path = predictor.predict_face(image_path)
        frame = cv2.imread(output_path)

    except ValueError:
        pass

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
