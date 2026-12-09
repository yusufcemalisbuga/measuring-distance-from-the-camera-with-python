from __future__ import annotations

import math

import cv2


def estimate_focal_length(distance_cm: float, known_width_cm: float, width_px: float) -> float:
    values = (distance_cm, known_width_cm, width_px)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("measurements must be finite and greater than zero")
    return width_px * distance_cm / known_width_cm


def distance_to_camera(known_width_cm: float, focal_length_px: float, width_px: float) -> float:
    values = (known_width_cm, focal_length_px, width_px)
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("measurements must be finite and greater than zero")
    return known_width_cm * focal_length_px / width_px


def main():
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("Face cascade could not be loaded")
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open camera device 0")

    known_width_cm = 10.0
    focal_length_px = 640.0  # Calibrate for the actual camera before using measurements.
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Could not read a camera frame")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x, y, width, height in cascade.detectMultiScale(
                gray, scaleFactor=1.3, minNeighbors=5
            ):
                distance = distance_to_camera(known_width_cm, focal_length_px, float(width))
                cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"~{distance:.2f} cm", (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                )
            cv2.imshow("Approximate distance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
