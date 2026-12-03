
from collections import deque

from velocity_estimator import seed_velocity


class ObjectTracker:
    """Manages object tracking using a Kalman filter."""

    def __init__(
        self,
        kalman,
        min_consecutive_detections: int,
        max_coast: float = 0.5,
        max_rejections: int = 5,
        seed_window_s: float = 0.30, # Window of recent detections used to seed the velocity state at initialization.
        logger=None,
    ):
        self.kalman = kalman
        self.min_consecutive_detections = min_consecutive_detections
        self.max_coast = max_coast
        self.max_rejections = max_rejections
        self.seed_window_s = seed_window_s
        self.logger = logger

        self.consecutive_detections = 0
        self.history = deque()
        self.last_detection_time = None

    @property
    def initialized(self):
        return self.kalman.initialized

    @property
    def position(self):
        return self.kalman.position

    @property
    def velocity(self):
        return self.kalman.velocity

    @property
    def is_valid(self):
        """
        True when the tracker is initialized and has enough
        consecutive detections to be considered stable.
        """
        return (
            self.kalman.initialized
            and self.consecutive_detections >= self.min_consecutive_detections
        )

    def update(self, detection, now: float, dt: float):
        """Update the tracker with a new detection."""

        if detection is not None:
            self._process_detection(detection, now, dt)
        else:
            self._process_missing_detection(now, dt)

        return self.is_valid

    def _process_detection(self, detection, now: float, dt: float):
        cx, cy = detection.center

        self.consecutive_detections += 1
        self.last_detection_time = now

        self.history.append((now, cx, cy))

        while (
            self.history
            and now - self.history[0][0] > self.seed_window_s
        ):
            self.history.popleft()

        if not self.kalman.initialized:
            self._try_initialize(cx, cy)
            return

        self.kalman.predict(dt)
        self.kalman.update((cx, cy))

        if not self.kalman.last_accepted:
            if self.logger:
                self.logger.warning(
                    "Rejected outlier detection (NIS=%.1f, %d in a row)",
                    self.kalman.last_nis,
                    self.kalman.consecutive_rejections,
                )

        if self.kalman.consecutive_rejections >= self.max_rejections:
            self._reset("Filter locked out after %d rejections")

    def _try_initialize(self, cx: float, cy: float):
        if self.consecutive_detections < self.min_consecutive_detections:
            return

        svx, svy = seed_velocity(self.history)

        self.kalman.initialize(cx, cy, svx, svy)

        if self.logger:
            self.logger.info(
                "Kalman initialized after %d consecutive detections "
                "(seed vx=%.1f vy=%.1f px/s)",
                self.consecutive_detections,
                svx,
                svy,
            )

    def _process_missing_detection(self, now: float, dt: float):
        coasting = (
            self.kalman.initialized
            and self.last_detection_time is not None
            and (now - self.last_detection_time) <= self.max_coast
        )

        if coasting:
            self.kalman.predict(dt)
        else:
            if self.kalman.initialized and self.logger:
                self.logger.info("Track lost, resetting filter")

            self._reset()

    def _reset(self, warning_message=None):
        if warning_message and self.logger:
            self.logger.warning(
                warning_message,
                self.kalman.consecutive_rejections,
            )

        self.kalman.reset()
        self.consecutive_detections = 0
        self.history.clear()
        self.last_detection_time = None

    @property
    def is_coasting(self):
        """
        True if the tracker is temporarily maintaining the
        target position after a missing detection.
        """
        return (
            self.kalman.initialized
            and self.last_detection_time is not None
            and self.consecutive_detections >= self.min_consecutive_detections
        )

    def is_coasting_at(self, now: float):
        return (
            self.kalman.initialized
            and self.last_detection_time is not None
            and (now - self.last_detection_time) <= self.max_coast
        )

    def reset(self):
        """Manually reset the tracker."""
        self._reset()
