
from pathlib import Path

import cv2
import torch
from PIL import Image
from torchvision import transforms

from src.config import PathConfig, PreprocessConfig
from src.model import create_model


class FacePredictor:

    def __init__(self, threshold=0.70):

        self.threshold = threshold

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        paths = PathConfig()
        model_path = paths.artifacts_dir / "tuning" / "mobilenet_v2_tl" / "mobilenet_v2_best.pt"

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.class_names = checkpoint["class_names"]

        self.model = create_model(
            checkpoint["model_name"],
            num_classes=len(self.class_names),
            pretrained=False
        )

        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

        config = PreprocessConfig()
        image_size = tuple(checkpoint["image_size"])

        self.transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std)
        ])

        cascade = (
            Path(cv2.data.haarcascades)
            / "haarcascade_frontalface_default.xml"
        )

        self.detector = cv2.CascadeClassifier(str(cascade))

    def predict_face(self, image_path):

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Image not found")

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.detector.detectMultiScale(
            gray, 1.1, 5, minSize=(30, 30)
        )

        if len(faces) == 0:
            raise ValueError("No face detected")

        results = []

        for (x, y, w, h) in faces:

            face = image[y:y+h, x:x+w]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = Image.fromarray(face)

            face = self.transform(face).unsqueeze(0)
            face = face.to(self.device)

            with torch.no_grad():
                output = self.model(face)
                probabilities = torch.softmax(output, dim=1)
                confidence, predicted = probabilities.max(1)

            confidence = confidence.item()
            name = self.class_names[predicted.item()]

            if confidence < self.threshold:
                name = "Unknown"

            label = f"{name}: {confidence * 100:.1f}%"

            cv2.rectangle(
                image, (x, y), (x+w, y+h), (0, 255, 0), 2
            )

            cv2.putText(
                image, label, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2
            )

            results.append({
                "name": name,
                "confidence": confidence
            })

        output_path = Path(image_path).with_name(
            Path(image_path).stem + "_result.jpg"
        )

        cv2.imwrite(str(output_path), image)

        return results, str(output_path)


def predict_face(image_path, threshold=0.70):

    predictor = FacePredictor(threshold)

    return predictor.predict_face(image_path)
