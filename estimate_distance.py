class distance_estimator:
    def __init__(self, focal_length: float = 902.55, known_width: int = 24, frame_width: int = 960, frame_height: int = 720, alpha: float = 0.3):
        self.focal_length = focal_length
        self.known_width = known_width
        self.cx = frame_width // 2 #center x coordinate of the frame
        self.cy = frame_height // 2 #center y coordinate of the frame
        self.alpha = alpha
        self.smoothed_distance = None

    def estimate_ps(self, box: list) -> dict | None:
        #Called for each bounding box.
        x1, y1, x2, y2 = box
        bbox_width_px = x2 - x1

        if bbox_width_px <= 0:
            return None

        # estimate distance.
        distance = (self.known_width * self.focal_length) / bbox_width_px

        # EMA smoothing
        if self.smoothed_distance is None:
            self.smoothed_distance = distance
        else:
            self.smoothed_distance = self.alpha * distance + (1 - self.alpha) * self.smoothed_distance

        return {
            "distance": self.smoothed_distance
        }