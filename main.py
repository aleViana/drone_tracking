"""
main script to run YOLOv8 to detect a target object and control the Tello drone to follow it.
- estimation
- flight control
- detections
"""

import time
import cv2
import av
from djitellopy import Tello
from detection import Detector
from estimate_distance import distance_estimator
from flight_controller import FlightController

# Suppress H.264 decode warnings from PyAV/FFmpeg 
av.logging.set_level(av.logging.PANIC)


def main():
    #configuration for detection model and display
    model_path = 'weights/best.pt'  # path to custom model
    conf_threshold = 0.30 # this value ensures that only detections with a confidence of 50% or higher are considered valid. 
    target_classes = ["ArduinoCar"]  #TARGET CLASS NAME 
    display_size = (960, 720)  # resize for display (Tello is 720p)

    # Set known_width to the real physical width
    #   sports ball  ≈ 22 cm -> test subject 
    #   Arduino car  ≈ 24 cm -> real subject
    estimator = distance_estimator(
        focal_length=902.55,
        known_width=24.0,
        frame_width=display_size[0],
        frame_height=display_size[1],
        alpha=0.3,
    )
    #indicate frame width and height for the flight controller error calculations
    controller = FlightController(target_distance=100.0, frame_width=display_size[0], frame_height=display_size[1])

    #load the detection model
    detector = Detector(
        model_path=model_path,
        conf_threshold=conf_threshold,
        target_classes=target_classes,
    )

    tello = Tello() #initialize Tello object
    tello.connect() #connect calls the drone and checks battery
    battery = tello.get_battery()
    print(f"BATTERY LEVEL ========================> {battery}% !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    tello.streamon() #start video stream

    frame_read = tello.get_frame_read()
    # wait 
    time.sleep(1.0)
    frame = None

    for _ in range(50):#get frame loop
        f = frame_read.frame#check if frame is valid
        if f is not None and f.size > 0: #if valid, break loop
            frame = f
            break
        time.sleep(0.1)#wait for 100ms
    if frame is None: # if no valid, return error and stop
        print("Error: No frame01")
        tello.streamoff()
        return

    print("Ready for take off.")

    last_rc = (0, 0, 0, 0)  # last RC command sent; replayed during grace period
    no_det_frames = 0        
    GRACE_FRAMES = 10        
# Main control loop
# try block to ensure error handling for the system
    try:
        tello.takeoff() 

        #Loop to capture frames, run detection, and output results in real-time.
        while True:
            frame = frame_read.frame #get the frame
            if frame is None or frame.size == 0: #check if the frame is valid
                continue

            frame_display = cv2.resize(frame, display_size)
            # PyAV returns RGB; convert to BGR for OpenCV display and YOLO inference
            frame_display = cv2.cvtColor(frame_display, cv2.COLOR_RGB2BGR)

            detections = detector.detect(frame_display)#run detection on the current frame
            detector.draw(frame_display, detections)#draw

            if detections:
                no_det_frames = 0
                d = detections[0]  # highest-confidence detection
                x1, y1, x2, y2 = d["bbox"]
                pos = estimator.estimate_ps(d["bbox"])#pos stores the position results from estimation

                if pos:
                    rc = controller.compute(d, pos)
                    last_rc = rc
                    tello.send_rc_control(*rc)
                    #Print real time detections 
                    print(
                        f"bbox=[{x1},{y1},{x2},{y2}]  "
                        f"conf={d['confidence']:.3f}  "
                        f"class={d['class_name']}  "
                        f"dist={pos['distance']:.1f}cm  "
                        f"rc={rc}"
                    )
                    # Overlay distance and RC below the bounding box
                    cv2.putText(
                        frame_display,
                        f"d={pos['distance']:.0f}cm  rc={rc}",
                        (x1, y2 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2,
                    )
                else:
                    no_det_frames += 1
                    if no_det_frames > GRACE_FRAMES:
                        last_rc = controller.compute_no_target()
                    tello.send_rc_control(*last_rc)
            else:
                no_det_frames += 1
                if no_det_frames > GRACE_FRAMES:
                    last_rc = controller.compute_no_target()
                tello.send_rc_control(*last_rc)

            cv2.imshow("Tello YOLOv8", frame_display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        tello.land()
        tello.streamoff()
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
