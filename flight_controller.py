import time

class PID:
    #Initialize PID parameters and state
    def __init__(self, kp: float, ki: float, kd: float, output_limit: float = 100.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = output_limit

        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = None
    #Reset the PID state
    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_time = None
    #Compute the PID output based on the current error and time
    def compute(self, error: float, timestamp: float | None = None) -> float:
        #now holds the current time
        now = timestamp if timestamp is not None else time.monotonic()
        #check if the previous time is None, if so set dt to 0, otherwise calculate the time difference
        if self._prev_time is None:
            dt = 0.0
        else:
            dt = now - self._prev_time
            dt = max(dt, 1e-6)  # prevent zero division

        self._integral += error * dt #calculate the integral term
        derivative = (error - self._prev_error) / dt if dt > 0 else 0.0 #calculate the derivative term

        output = self.kp * error + self.ki * self._integral + self.kd * derivative #add the three terms 
        output = max(-self.output_limit, min(self.output_limit, output)) #apply output limits

        self._prev_error = error #update the previous error
        self._prev_time = now #update the previous time

        return output

class FlightController:
    """Tello RC commands via three PID controllers.

    Coordinate conventions (Tello send_rc_control):
        left_right       : negative = left,    positive = right
        forward_backward : negative = backward, positive = forward
        up_down          : negative = down,     positive = up
        yaw              : negative = counter clockwise,      positive = clockwise

    """

    def __init__(
        self,
        # Desired standoff distance from the target (cm)
        target_distance: float = 100.0,
        # Frame dimensions 
        frame_width: int = 960,
        frame_height: int = 720,
        # the lower part of the frame so the drone doesn't descend to center it.
        target_vertical_ratio: float = 0.60,
        # PID gains  (kp, ki, kd)  — tune parameters for environment
        yaw_gains: tuple[float, float, float] = (0.40, 0.002, 0.12),
        vertical_gains: tuple[float, float, float] = (0.35, 0.002, 0.10),
        distance_gains: tuple[float, float, float] = (0.50, 0.001, 0.12),
        # Per-axis output for the range (-100, 100)
        yaw_limit: float = 65.0,
        vertical_limit: float = 50.0,
        distance_limit: float = 85.0,
    ):
        self.target_distance = target_distance
        self.cx = frame_width // 2                          # frame horizontal centre
        self.cy = int(frame_height * target_vertical_ratio) # center the target in the lower part of the frame to avoid collisions)

        self.pid_yaw = PID(*yaw_gains, output_limit=yaw_limit) # *yaw gains feeds the tuple with tune parameters 
        self.pid_vertical = PID(*vertical_gains, output_limit=vertical_limit) # *vertical gains feeds the tuple with tune parameters
        self.pid_distance = PID(*distance_gains, output_limit=distance_limit) # *distance gains feeds the tuple with tune parameters

    # ------------------------------------------------------------------
    # Communication and control logic
    # ------------------------------------------------------------------

    def reset(self):
        # reset all PID controllers to clear state
        self.pid_yaw.reset()
        self.pid_vertical.reset()
        self.pid_distance.reset()

    def compute(
        self,
        detection: dict,
        position: dict,
        timestamp: float | None = None,
    ) -> tuple[int, int, int, int]:
        """
        Compute RC commands for one control tick.

        Returns ----> (left_right, forward_backward, up_down, yaw) : tuple[int, int, int, int]
            Integer RC values in [-100, 100].
        """
        now = timestamp if timestamp is not None else time.monotonic() #set current time 

        x1, y1, x2, y2 = detection["bbox"]
        # Compute pixel error between target centre and frame centre
        bbox_cx = (x1 + x2) // 2
        bbox_cy = (y1 + y2) // 2

        # positive yaw_error means the target is to the right of the center, drone needs to yaw right 
        yaw_error = float(bbox_cx - self.cx)

        #positive vertical errors means the target is below the center, drone needs to go down
        #Negative error, drone needs to go up
        vertical_error = float(self.cy - bbox_cy)

        # Positive error means the target is farther than the desired distance, drone needs to go forward
        # Negative error means the target is closer than the desired distance, drone needs to go backward
        distance_error = float(position["distance"] - self.target_distance)
        #Compute commands 
        yaw_cmd = self.pid_yaw.compute(yaw_error, now)
        vertical_cmd = self.pid_vertical.compute(vertical_error, now)
        forward_cmd = self.pid_distance.compute(distance_error, now)

        return (
            0,                   
            int(forward_cmd),    # forward_backward
            int(vertical_cmd),   # up_down
            int(yaw_cmd),        # yaw
        )

    def compute_no_target(self) -> tuple[int, int, int, int]:
        """
        RC command to issue when no target is detected (hover in place).
        Also resets PID state so there is no integral windup on reacquisition.
        """
        self.reset()
        return (0, 0, 0, 0)

    # ------------------------------------------------------------------
    # These methods are for tuning gains by allowing recursive calls 
    # ------------------------------------------------------------------

    def set_yaw_gains(self, kp: float, ki: float, kd: float):
        self.pid_yaw.kp, self.pid_yaw.ki, self.pid_yaw.kd = kp, ki, kd

    def set_vertical_gains(self, kp: float, ki: float, kd: float):
        self.pid_vertical.kp, self.pid_vertical.ki, self.pid_vertical.kd = kp, ki, kd

    def set_distance_gains(self, kp: float, ki: float, kd: float):
        self.pid_distance.kp, self.pid_distance.ki, self.pid_distance.kd = kp, ki, kd

    def set_target_distance(self, distance_cm: float):
        self.target_distance = distance_cm
