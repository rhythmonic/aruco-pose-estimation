import cv2
import numpy as np
import glob

checkerboard = (8, 5)

# Load all calibration images
images = glob.glob("images/*.jpg")
print("Found images:", images)

# Lists to store points
object_points = []
image_points = []

# 3D world coordinates
objpoints = np.zeros((8 * 5, 3), np.float32)
objpoints[:, :2] = np.mgrid[0:8, 0:5].T.reshape(-1, 2)

valid_images = 0

for fname in images:
    image = cv2.imread(fname)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    found, corners = cv2.findChessboardCornersSB(gray, checkerboard)

    if found:
        object_points.append(objpoints)
        image_points.append(corners)
        valid_images += 1

        # Draw for visual confirmation (optional but useful)
        cv2.drawChessboardCorners(image, checkerboard, corners, found)
        cv2.imshow("Corners", image)
        cv2.waitKey(200)

    else:
        print(f"Skipped (no corners): {fname}")

print("Valid calibration images:", valid_images)

# Safety check
if valid_images == 0:
    print("No valid images found. Calibration failed.")
    exit()

# Calibration
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    object_points,
    image_points,
    gray.shape[::-1],
    None,
    None
)

np.save("camera_matrix.npy", camera_matrix)
np.save("dist_coeffs.npy", dist_coeffs)

print("\nCamera Matrix:\n", camera_matrix)
print("\nDistortion Coefficients:\n", dist_coeffs)

# Reprojection error
mean_error = 0

for i in range(len(object_points)):
    imgpoints2, _ = cv2.projectPoints(
        object_points[i],
        rvecs[i],
        tvecs[i],
        camera_matrix,
        dist_coeffs
    )

    error = cv2.norm(image_points[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
    mean_error += error

print("Mean Reprojection Error:", mean_error / len(object_points))

cv2.destroyAllWindows()
