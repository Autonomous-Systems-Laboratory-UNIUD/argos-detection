
from argparse import ArgumentParser
import logging
import os
import sys
import time

import cv2
import zenoh

from draw import draw_tracking_overlay
from detector_adapter import DetectionService
from gstreamer import GStreamerFrameStreamer
from keyboard_manager import TerminalKeyReader
from kalman_filter import KalmanFilter2D
from tracking import ObjectTracker
from zenoh_publisher import TrackingPublisher


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


def parse_args():
    parser = ArgumentParser()

    parser.add_argument("--type", type=str, required=True, choices=["uxo", "usv"], help="Detection type")
    parser.add_argument("--model", type=str, required=True, help="Model name without extension")
    parser.add_argument("--drone_name", type=str, required=True, choices=["X500B", "X500W", "BlueROV1", "BlueROV2"], help="Drone name (used to select the Zenoh topic)",)
    parser.add_argument("--streaming_port", type=int, required=True, help="Port used to receive the streaming frames (UDP)")
    parser.add_argument("--min_consecutive_detections", type=int, required=True, help="Minimum number of consecutive detections to initialize the tracker")
    parser.add_argument("--confidence", type=float, required=True, help="Model confidence",)
    parser.add_argument("--max_coast", type=float, default=0.5, help="Seconds the filter may coast through missed detections before the track is dropped")
    parser.add_argument("--process_noise", type=float, default=20000.0, help="Kalman process noise (px^2/s^4). Higher is more responsive",)
    parser.add_argument("--measurement_noise", type=float, default=25.0, help="Kalman measurement noise (px^2)",)
    parser.add_argument("--max_rejections", type=int, default=5, help="Consecutive gated-out measurements before resetting the filter")
    parser.add_argument("--zenoh_connect", type=str, default="tcp/192.168.0.125:7447", help="Zenoh endpoint of the GCS router")
    parser.add_argument("--no_display", action="store_true", help="Do not open the OpenCV window")
    parser.add_argument("--save_dir", type=str, default=None, help="Directory where frames with overlays are saved")
    parser.add_argument("--save_every", type=int, default=0, help="Save one frame every N frames (0: never)")
    parser.add_argument("--target_label", type=str, default=None, help="Only accept detections with this label")
    parser.add_argument("--publish_hz", type=float, default=0.0,help="Maximum publication frequency (0: every frame)")

    return parser.parse_args()


def main():
    args = parse_args()

    if not 0.0 <= args.confidence <= 1.0:
        parser.error("--confidence must be between 0 and 1")

    if args.min_consecutive_detections < 1:
        parser.error("--min_consecutive_detections must be >= 1")

    if args.max_coast < 0:
        parser.error("--max_coast must be >= 0")

    if args.publish_hz < 0:
        parser.error("--publish_hz must be >= 0")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("app")

    # Initialize detector
    detector = DetectionService()

    if args.type == "usv":
        model_path = os.path.join(MODELS_DIR, f"usv_detection/{args.model}")
    else:
        model_path = os.path.join(MODELS_DIR, f"uxo_detection/{args.model}")

    # Initialize Kalman filter
    kalman = KalmanFilter2D(
        process_noise=args.process_noise,
        measurement_noise=args.measurement_noise,
    )

    # Initialize tracker
    tracker = ObjectTracker(
        kalman=kalman,
        min_consecutive_detections=args.min_consecutive_detections,
        max_coast=args.max_coast,
        max_rejections=args.max_rejections,
        seed_window_s=0.30,
        logger=logger,
    )

    # Initialize frame streamer
    streamer = GStreamerFrameStreamer(
        port=args.streaming_port,
        logger=logger,
    )

    if args.save_dir and args.save_every > 0:
        os.makedirs(args.save_dir, exist_ok=True)

    streamer.start()

    logger.info("Waiting for stream on UDP %s", args.streaming_port)

    last_time = time.monotonic()
    last_publish = 0.0
    last_seq = 0
    frame_count = 0

    publisher = None

    try:
        with TerminalKeyReader() as key_reader:
            conf = zenoh.Config()
            conf.insert_json5(
                "connect/endpoints",
                f'["{args.zenoh_connect}"]',
            )

            with zenoh.open(conf) as session:

                # Initialize Zenoh publisher
                publisher = TrackingPublisher(session=session, drone_name=args.drone_name, logger=logger)

                while True:

                    # Get latest frame
                    frame = streamer.get_frame()
                    seq = streamer.frame_seq()

                    # Process each decoded frame only once
                    if frame is None or seq == last_seq:
                        time.sleep(0.001)
                        continue

                    last_seq = seq

                    # Run object detection
                    detection = detector.detect(model_path=model_path, frame=frame, confidence=args.confidence, target_label=args.target_label)

                    # Calculate elapsed time
                    now = time.monotonic()
                    dt = now - last_time
                    last_time = now

                    # Update tracker
                    tracker.update(detection=detection, now=now, dt=dt)

                    # Check whether the tracker is still coasting
                    coasting_now = (detection is None and tracker.is_coasting_at(now))

                    # Publish valid tracking data
                    track_available = (tracker.is_valid and (detection is not None or coasting_now))

                    if track_available:

                        if (args.publish_hz <= 0 or now - last_publish >= 1.0 / args.publish_hz):
                            vx, vy = tracker.velocity
                            px, py = tracker.position

                            publisher.publish(vx=vx, vy=vy, px=px, py=py)

                            last_publish = now

                    # Publish invalid state when tracking is lost
                    elif publisher.is_publishing:
                        publisher.publish_invalid()

                    # Frame counter
                    frame_count += 1

                    # Draw overlay only when needed
                    should_save = (args.save_dir and args.save_every > 0 and frame_count % args.save_every == 0)

                    if should_save or not args.no_display:
                        display = draw_tracking_overlay(frame, detection)

                        if should_save:
                            filename = os.path.join(args.save_dir, f"{frame_count:06d}.jpg")
                            cv2.imwrite(filename, display)

                        if not args.no_display:
                            cv2.imshow(args.drone_name, display)

                            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                                break

                    # Terminal keyboard input
                    # (non-blocking)
                    # The context manager restores terminal settings on exit.
                    # We keep a reference to the reader below.
                    if key_reader.poll() == "q":
                        break

    except KeyboardInterrupt:
        logger.info("Interrupted by user")

    finally:
        logger.info("Shutting down")

        if publisher is not None and publisher.is_publishing:
            publisher.publish_invalid()

        streamer.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
