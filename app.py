#!/usr/bin/env python
import argparse
import os
from importlib import import_module

from flask import Flask, Response, render_template

from video_processor import VideoPlateRecognizer

# import camera driver
if os.environ.get("CAMERA"):
    Camera = import_module("camera_" + os.environ["CAMERA"]).Camera
else:
    from camera import Camera

app = Flask(__name__)


@app.route("/")
def index():
    """Video streaming home page."""
    return render_template("index2.html")


def gen(camera):
    """Video streaming generator function."""
    while True:
        frame = camera.get_frame()
        yield (b"--frame\r\n" b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")


@app.route("/video_feed")
def video_feed():
    """Video streaming route."""
    return Response(gen(Camera()), mimetype="multipart/x-mixed-replace; boundary=frame")


def build_parser():
    parser = argparse.ArgumentParser(description="Traffic license plate recognition")
    parser.add_argument(
        "--mode",
        choices=["serve", "batch"],
        default="batch",
        help="serve: start Flask preview; batch: process all videos in a folder",
    )
    parser.add_argument(
        "--input-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "images"),
        help="input directory that contains video files for batch mode",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "batch"),
        help="output directory for processed videos in batch mode",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="show OpenCV preview window during batch mode",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=40, type=int)
    return parser


def run_batch(input_dir, output_dir, display):
    recognizer = VideoPlateRecognizer()
    summaries = recognizer.process_directory(input_dir=input_dir, output_dir=output_dir, display=display)
    print("\nBatch processing finished:")
    for item in summaries:
        print(f"- input:  {item['input']}")
        print(f"  output: {item['output']}")


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.mode == "batch":
        run_batch(args.input_dir, args.output_dir, args.display)
    else:
        app.run(host=args.host, threaded=True, debug=False, port=args.port)
