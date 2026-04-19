       
import cv2
from arucobackend import get_pose

cap = cv2.VideoCapture(0)

prev_distance = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = get_pose(frame)

    if result is not None:
        frame = result["frame"]
        distance = result["distance"]
        yaw = result["yaw"]

        # Distance state
        if distance < 0.3:
            dist_state = "TOO CLOSE"
        elif distance > 0.7:
            dist_state = "TOO FAR"
        else:
            dist_state = "GOOD"

        # Yaw state
        if yaw > 10:
            yaw_state = "RIGHT"
        elif yaw < -10:
            yaw_state = "LEFT"
        else:
            yaw_state = "STRAIGHT"

        # Motion detection
        delta = distance - prev_distance

        if delta > 0.01:
            motion = "MOVING AWAY"
        elif delta < -0.01:
            motion = "MOVING CLOSER"
        else:
            motion = "STABLE"

        prev_distance = distance

        # Action logic
        if yaw_state == "LEFT":
            action = "MOVE RIGHT"
        elif yaw_state == "RIGHT":
            action = "MOVE LEFT"
        else:
            if dist_state == "TOO FAR":
                action = "MOVE CLOSER"
            elif dist_state == "TOO CLOSE":
                action = "MOVE BACK"
            else:
                action = "STOP"

        # Display
        cv2.putText(frame, f"ID: {result['id']}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Dist: {distance:.2f}m", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Yaw: {yaw:.1f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, f"Motion: {motion}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(frame, f"Action: {action}", (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

    else:
        cv2.putText(frame, "NO MARKER DETECTED", (10, 50),
                    cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("Behaviour", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
