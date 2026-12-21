"""Face detection and embeddings with OpenCV Zoo YuNet and SFace."""

from types import SimpleNamespace

import cv2


class OpenCVFaceAnalysis:
    def __init__(self, model_directory):
        detector = model_directory / 'face_detection_yunet_2023mar.onnx'
        recognizer = model_directory / 'face_recognition_sface_2021dec.onnx'
        self.detector = cv2.FaceDetectorYN.create(str(detector), '', (640, 640), 0.65, 0.3)
        self.recognizer = cv2.FaceRecognizerSF.create(str(recognizer), '')

    def get(self, image):
        height, width = image.shape[:2]
        scale = min(1.0, 640 / max(width, height))
        size = (round(width * scale), round(height * scale))
        reduced = image if scale == 1 else cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        self.detector.setInputSize(size)
        _, rows = self.detector.detect(reduced)
        if rows is None:
            return []

        faces = []
        for row in rows:
            row[:14] /= scale
            x, y, w, h = row[:4]
            aligned = self.recognizer.alignCrop(image, row)
            vector = self.recognizer.feature(aligned).ravel().copy()
            faces.append(SimpleNamespace(bbox=(x, y, x + w, y + h), det_score=float(row[-1]), embedding=vector))
        return faces
