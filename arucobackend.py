
import cv2
import numpy as np
import cv2.aruco as aruco

marker_size = 0.05

# Camera parameters (from calibration)
Camera_matrix = np.array([
    [1.41220305e+03, 0.00000000e+00, 1.97162915e+02],
    [0.00000000e+00, 1.41173003e+03, 2.32610869e+02],
    [0.00000000e+00, 0.00000000e+00, 1.00000000e+00]
])

Distortion_Coefficients = np.array([[
    -7.69934815e-02, 1.39222784e+00,
    -3.56644432e-03, 4.50053330e-05,
    6.07756867e+00
]])

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
detector = aruco.ArucoDetector(aruco_dict, aruco.DetectorParameters())

# Marker 3D points
objp = np.array([
    [-marker_size/2,  marker_size/2, 0],
    [ marker_size/2,  marker_size/2, 0],
    [ marker_size/2, -marker_size/2, 0],
    [-marker_size/2, -marker_size/2, 0]
], dtype=np.float32)

# State variables
locked_id = None
prev_distance = 0
prev_yaw = 0
alpha = 0.4


def get_pose(frame):
    global locked_id, prev_distance, prev_yaw

    corners, ids, _ = detector.detectMarkers(frame)

    if ids is None:
        locked_id = None
        return None

    aruco.drawDetectedMarkers(frame, corners, ids)

    min_distance = float('inf')
    closest = None
    best = None

    # Compute pose for all markers
    for i in range(len(ids)):
        imgp = corners[i][0]

        success, rvec, tvec = cv2.solvePnP(
            objp,
            imgp,
            Camera_matrix,
            Distortion_Coefficients
        )

        if not success:
            continue

        distance = tvec[2][0]

        if distance < min_distance:
            min_distance = distance
            closest = (ids[i][0], rvec, tvec)

        if ids[i][0] == locked_id:
            best = (rvec, tvec)

    # Lock logic
    if locked_id is None and closest is not None:
        locked_id = closest[0]

    if best is None and closest is not None:
        locked_id = closest[0]
        best = (closest[1], closest[2])

    if best is None:
        return None

    rvec, tvec = best

    cv2.drawFrameAxes(
        frame,
        Camera_matrix,
        Distortion_Coefficients,
        rvec,
        tvec,
        0.03
    )

    # Yaw
    R, _ = cv2.Rodrigues(rvec)
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))

    distance = tvec[2][0]

    # Smoothing
    if prev_distance == 0:
        prev_distance = distance
        prev_yaw = yaw

    distance = alpha * distance + (1 - alpha) * prev_distance
    yaw = alpha * yaw + (1 - alpha) * prev_yaw

    prev_distance = distance
    prev_yaw = yaw

    return {
        "id": locked_id,
        "distance": distance,
        "yaw": yaw,
        "frame": frame
    }
