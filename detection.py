import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
#Detector class that uses the path to the trained model to start the detection process:
class Detector: 
    def __init__(self, model_path: str, conf_threshold: float = 0.5, target_classes: list[str | int] | None = None):

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.target_classes = target_classes
        self.names = self.model.names

# keep_class checks if the detected class is in the target classes list
    def _keep_class(self, class_id: int) -> bool:
#class id is not None, then we check if the class id is in the target list 
        if self.target_classes is None:
            return True
        name = self.names.get(class_id, "")
        for t in self.target_classes:
            if isinstance(t, int) and t == class_id:
                return True
            if isinstance(t, str) and t == name:
                return True
        return False
#Method to detect object in the frame
    def detect(self, frame: np.ndarray) -> list[dict]:

        results = self.model(frame, verbose=False)[0] #results is a list of detections. 
        detections = [] 
        #loop through the detected boxes
        for box in results.boxes:
            conf = float(box.conf)
            if conf < self.conf_threshold:
                continue
            cid = int(box.cls)
            if not self._keep_class(cid):
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0]) #create a box with the coordinates of the detected object
            detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf, "class_id": cid, "class_name": self.names.get(cid, "?")})
        #output a list of dictionaries with the bounding box, confidence, class id, and class name of the detected objects
        return detections

#Method to draw the bounding boxes and labels on the frame
    def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        for d in detections: #loop through the list and use rectangle and putText to draw the bounding box and label on the frame
            x1, y1, x2, y2 = d["bbox"]
            label = f"{d.get('class_name', d.get('class_id', ''))} {d['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, label, (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
            )
        #return the bounding box around the target object in the frame
        return frame
