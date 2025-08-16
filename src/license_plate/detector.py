from typing import List
from ultralytics import YOLO
import numpy as np


class LicensePlateDetector:
    def __init__(
            self,
            weights_path: str,
            class_names: List[str]
    ):
        self.model = YOLO(weights_path)

    def detect(self, image: np.ndarray, conf: float = 0.3):
