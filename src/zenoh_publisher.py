
import logging

from message_serializer import serialize_twist, serialize_bool


class TrackingPublisher:
    """
    Handles Zenoh publication of tracking data.

    Internal drone conventions:
        X500B    -> cop1
        X500W    -> cop2
        BlueROV1 -> sub1
        BlueROV2 -> sub2
    """

    def __init__(self, session, drone_name: str, logger=None):
        self.drone_name = drone_name
        self.logger = logger or logging.getLogger(__name__)

        self.publisher = session.declare_publisher(
            self._get_topic()
        )

        self.is_publishing = False

    def _get_topic(self) -> str:
        """Return the Zenoh topic associated with the selected drone."""

        match self.drone_name:
            case "X500B":
                return "cop1/movement/kalman"

            case "X500W":
                return "cop2/movement/kalman"

            case "BlueROV1":
                return "sub1/movement/fakesensor"

            case "BlueROV2":
                return "sub2/movement/fakesensor"

            case _:
                raise ValueError(
                    f"Unsupported drone name: {self.drone_name}"
                )

    def publish(self, vx: float, vy: float, px: float, py: float):
        """
        Publish a valid tracking measurement.

        X500:
            Twist message containing velocity and position.

        BlueROV:
            Boolean message indicating a valid detection.
        """

        if "X500" in self.drone_name:
            msg = serialize_twist(
                vx, vy, 1.0,
                px, py, 0.0,
            )

        else:
            msg = serialize_bool(True)

        self.publisher.put(msg)
        self.is_publishing = True

        self.logger.debug(
            "Published tracking data: vx=%.3f vy=%.3f x=%.1f y=%.1f",
            vx, vy, px, py,
        )

    def publish_invalid(self):
        """
        Publish an invalid tracking state.

        This method is called when a previously valid track is lost.
        It publishes only once until a new valid track is published.
        """

        if not self.is_publishing:
            return

        if "X500" in self.drone_name:
            msg = serialize_twist(
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
            )

        else:
            msg = serialize_bool(False)

        self.publisher.put(msg)
        self.is_publishing = False

        self.logger.info("Published invalid tracking state")
