import cv2
import numpy as np
import tensorflow as tf

BOUNDARY_Y = 200

def tf_distance(p1, p2):
    p1 = tf.constant(p1, dtype=tf.float32)
    p2 = tf.constant(p2, dtype=tf.float32)
    return tf.sqrt(tf.reduce_sum(tf.square(p1 - p2)))

def get_fingertip(contour):
    hull = cv2.convexHull(contour)
    top_point = hull[hull[:, :, 1].argmin()][0]
    return tuple(top_point)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    cv2.line(frame, (0, BOUNDARY_Y), (w, BOUNDARY_Y), (0, 0, 255), 2)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 25, 60])
    upper_skin = np.array([20, 255, 255])
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) > 0:
        max_contour = max(contours, key=cv2.contourArea)

        if cv2.contourArea(max_contour) > 2000:
            fingertip = get_fingertip(max_contour)

            cv2.circle(frame, fingertip, 10, (255, 0, 0), -1)

            fx, fy = fingertip

            dist = tf_distance([fx, fy], [fx, BOUNDARY_Y])
            dist_val = dist.numpy()

            if fy < BOUNDARY_Y - 40:
                state = "SAFE"
                color = (0, 255, 0)
            elif fy < BOUNDARY_Y:
                state = "WARNING"
                color = (0, 255, 255)
            else:
                state = "DANGER"
                color = (0, 0, 255)

            cv2.putText(frame, f"{state} ({int(dist_val)} px)",
                        (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    cv2.imshow("Fingertip Safety System - OpenCV + TensorFlow + NumPy", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
