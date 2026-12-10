import os
import subprocess
import sys

# Keep model and requirements paths relative to this script's folder.
HERE = os.path.dirname(os.path.abspath(__file__))

# Install the listed packages before importing them.
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--disable-pip-version-check",
        "-r",
        os.path.join(HERE, "requirements.txt"),
    ],
    check=True,
)

import cv2
import numpy as np
import onnxruntime

# Load the local depth model and the color-normalization values it expects.
model = onnxruntime.InferenceSession(os.path.join(HERE, "depth.onnx"))
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def depth_map(frame):
    # Resize to the model's input height and a width divisible by 14.
    height = 252
    width = round(frame.shape[1] * height / frame.shape[0] / 14) * 14
    small = cv2.resize(frame, (width, height))

    # Convert OpenCV's BGR image to normalized RGB model input.
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    tensor = ((rgb - mean) / std).transpose(2, 0, 1)[None]

    # Predict depth, scale this frame's result to 0-1, and restore camera size.
    raw_depth = model.run(None, {model.get_inputs()[0].name: tensor})[0][0]
    normalized = (raw_depth - raw_depth.min()) / (raw_depth.max() - raw_depth.min() + 1e-6)
    return cv2.resize(normalized, frame.shape[1::-1])


# Open the default webcam and request a moderate resolution with little buffering.
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camera.isOpened():
    raise RuntimeError("Could not open the webcam.")

try:
    while True:
        # Read the newest camera image; stop if the camera cannot provide one.
        ok, frame = camera.read()
        if not ok:
            break

        # Mirror the camera view, estimate depth, and colorize it for display.
        frame = cv2.flip(frame, 1)
        depth = depth_map(frame)
        depth_view = cv2.applyColorMap((depth * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)

        # Show the camera and its depth map together with simple labels.
        view = np.hstack((frame, depth_view))
        cv2.putText(view, "Camera", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(view, "Depth: near = bright, far = dark", (frame.shape[1] + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Live Depth", view)

        # Quit on q, Esc, or when the display window is closed.
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty("Live Depth", cv2.WND_PROP_VISIBLE) == 0:
            break
finally:
    # Release the webcam and close OpenCV windows, even if an error occurs.
    camera.release()
    cv2.destroyAllWindows()