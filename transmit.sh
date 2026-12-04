#!/bin/bash

# Starts the transmission of a camera stream to the ground station
# Usage: ./transmit.sh [cam_type] <groundstation_ip> <port>
# Defaults: cam_type: siyi, groundstation_ip: 192.168.0.125, port: 5600
# common IPs: 192.168.0.125 MSI
#             192.168.0.188 GETAC
#             192.168.0.189 THINKPAD

CAM_TYPE="${1:-siyi}"
GROUNDSTATION_IP="${2:-192.168.0.125}"
PORT="${3:-5600}"

cleanup() {
    kill -- -$$ 2>/dev/null
}

# Cleans all child processes when the script is terminated
trap cleanup INT TERM

if [ "$CAM_TYPE" = "siyi" ]; then
    /home/pi/.local/bin/uv run --no-sync src/setup_camera.py --yaw 0 --pitch -90 &
    sleep 7
fi

gst-launch-1.0 \
    rtspsrc location=rtsp://192.168.144.25:8554/main.264 latency=0 ! \
    rtph264depay ! \
    h264parse ! \
    rtph264pay pt=96 config-interval=1 ! \
    udpsink host="$GROUNDSTATION_IP" port="$PORT"