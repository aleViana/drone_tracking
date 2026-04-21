# Air-Ground Robotic Tracking System 

Real-time object detection and autonomous flight for a DJI Tello drone tracking a single object which is an Arduino/RaspberryPi controlled robot car. 

## Pipeline:

1. Detection: YOLOv8 model identifies target robot car and retruns bounding box on live video stream from drone's camera
2. Distance Estimation: The bounding box pixel width is converted to a real-world distance (cm)
3. Flight Controller: PID control for three independent axis to keep car centered at the desired position on the camera frame.
4. Output: Send commands to the drone via Tello SDK, press ctrl + c for quick land 

## System parameters: 

| Parameter | Default | Effect |
|---|---|---|
| `target_distance` | 100 cm | Standoff distance from target |
| `known_width` | 24 cm | Real width of target for distance estimation |
| `focal_length` | 902.55 px | Camera intrinsic; calibrate per device |
| `target_classes`| `["ArduinoCar"]` | Class filter passed to `Detector` |

## Flight command generation

### 1. Rotation (Yaw)
**Goal:** Keep the target horizontally centered in the frame.

If the target drifts to the right side of the frame, the drone rotates clockwise to bring it back to center. If it drifts left, the drone rotates counter-clockwise. The drone never strafes sideways — all left/right correction is done by rotating the whole drone body.

> **Key value to tune:** `yaw_gains = (0.40, 0.002, 0.12)`
> - The first number (0.40) controls how aggressively the drone reacts to horizontal drift. **Increase** it if the drone is too slow to re-center the target; **decrease** it if the drone overshoots and oscillates side to side.

---

### 2. Height (Vertical)
**Goal:** Keep the target at a specific vertical position in the frame.

The drone does not try to keep the target at the exact center of the frame. Instead, it aims for a point **60% of the way down** from the top. This is intentional — since the camera faces forward and the target is on the ground, centering it exactly would force the drone to descend constantly.

> **Key value to tune:** `target_vertical_ratio = 0.60`
> - This is a fraction from 0 (top of frame) to 1 (bottom of frame). **Increase** it (e.g. 0.70) to keep the target lower in the frame (drone flies higher). **Decrease** it (e.g. 0.50) to center the target vertically (drone flies lower).

> **Key value to tune:** `vertical_gains = (0.35, 0.002, 0.10)`
> - The first number (0.35) controls how aggressively the drone corrects its height. **Increase** it for faster altitude corrections; **decrease** it to reduce bobbing up and down.

---

### 3. Distance (Forward / Backward)
**Goal:** Maintain a fixed standoff distance from the target.

The system measures how far away the target is in real life (in centimeters) by looking at how large the target appears in the video frame — a bigger bounding box means the target is closer. The drone then moves forward or backward to stay at the desired distance.

> **Key value to tune:** `target_distance = 100.0` (cm)
> - This is how close the drone tries to get to the target. **Increase** it (e.g. 150) to make the drone keep its distance; **decrease** it (e.g. 60) to make it fly closer.

> **Key value to tune:** `distance_gains = (0.50, 0.001, 0.12)`
> - The first number (0.50) controls how aggressively the drone closes or opens distance. **Increase** it for faster approach/retreat; **decrease** it to prevent the drone from lurching forward.

---
## Quick Start

```bash
conda env create -f enviroment.yml
conda activate drone_environment
```
**Connect to the Tello's Wi-Fi**, then run:

```bash
python main.py
```
