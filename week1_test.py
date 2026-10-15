
import os
import time
import cv2
import numpy as np

# ==================================================
# 1. CAU HINH
# ==================================================

VIDEO_PATH = "data/test_video.mp4"
SNAPSHOT_DIR = "snapshots"

USE_CAMERA = False
CAMERA_ID = 0

THRESHOLD_VALUE = 180
ROI_START_RATIO = 0.60

os.makedirs("data", exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ==================================================
# 2. TAO VIDEO GIA LAP NEU CHUA CO
# ==================================================

if not os.path.exists(VIDEO_PATH):
    print("Dang tao video gia lap...")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        VIDEO_PATH, fourcc, 30.0, (640, 480)
    )

    if not writer.isOpened():
        raise RuntimeError("Khong tao duoc video!")

    for i in range(150):
        frame = np.full((480, 640, 3), 50, dtype=np.uint8)

        # Gia lap vach duong dich chuyen sang hai ben
        offset = int(np.sin(i / 10.0) * 50)

        cv2.line(
            frame,
            (320 + offset, 0),
            (320 + offset, 479),
            (255, 255, 255),
            20
        )

        writer.write(frame)

    writer.release()
    print("Da tao video:", VIDEO_PATH)


# ==================================================
# 3. MO VIDEO HOAC CAMERA
# ==================================================

if USE_CAMERA:
    cap = cv2.VideoCapture(CAMERA_ID)
else:
    cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Khong mo duoc video/camera!")

print("Bat dau xu ly.")
print("Nhan 's' de luu anh, 'q' de thoat.")


# ==================================================
# 4. VONG LAP XU LY ANH
# ==================================================

previous_time = time.perf_counter()

while True:
    ret, frame = cap.read()

    if not ret:
        if USE_CAMERA:
            print("Khong doc duoc frame tu camera.")
            break

        # Video ket thuc: quay lai frame dau tien
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    height, width = frame.shape[:2]
    image_center_x = width // 2

    # ----------------------------------------------
    # Buoc 1: Grayscale
    # ----------------------------------------------
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ----------------------------------------------
    # Buoc 2: Gaussian Blur
    # ----------------------------------------------
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # ----------------------------------------------
    # Buoc 3: Binary Threshold
    # ----------------------------------------------
    _, binary = cv2.threshold(
        blurred,
        THRESHOLD_VALUE,
        255,
        cv2.THRESH_BINARY
    )

    # ----------------------------------------------
    # Buoc 4: Tao ROI o phan duoi anh
    # ----------------------------------------------
    roi_start_y = int(height * ROI_START_RATIO)

    roi = binary[roi_start_y:height, :]

    # ----------------------------------------------
    # Buoc 5: Tim contour trong ROI
    # ----------------------------------------------
    contours, _ = cv2.findContours(
        roi.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    line_detected = False
    line_x = None
    error = None

    if contours:
        # Lay contour co dien tich lon nhat
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)

        # Loai bo cac vung qua nho
        if area > 20:
            moments = cv2.moments(largest_contour)

            if moments["m00"] != 0:
                # Toa do x tuong doi voi toan bo anh
                line_x = int(
                    moments["m10"] / moments["m00"]
                )

                # Toa do y tuong doi voi toan bo anh
                line_y = int(
                    moments["m01"] / moments["m00"]
                ) + roi_start_y

                line_detected = True

                # Sai lech pixel: duong tru tam anh
                error = line_x - image_center_x

                # Ve tam anh va tam vach
                cv2.line(
                    frame,
                    (image_center_x, roi_start_y),
                    (image_center_x, height - 1),
                    (255, 0, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (line_x, line_y),
                    8,
                    (0, 0, 255),
                    -1
                )

                cv2.line(
                    frame,
                    (image_center_x, line_y),
                    (line_x, line_y),
                    (0, 255, 255),
                    2
                )

    # ----------------------------------------------
    # Buoc 6: Hien thi thong tin
    # ----------------------------------------------
    cv2.rectangle(
        frame,
        (0, roi_start_y),
        (width - 1, height - 1),
        (0, 255, 0),
        2
    )

    if line_detected:
        if error < 0:
            status = "VACH BEN TRAI"
        elif error > 0:
            status = "VACH BEN PHAI"
        else:
            status = "VACH O GIUA"

        cv2.putText(
            frame,
            f"Error: {error} px",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            status,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
    else:
        cv2.putText(
            frame,
            "LOST LINE",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    # FPS uoc luong
    current_time = time.perf_counter()
    dt = current_time - previous_time
    previous_time = current_time

    fps = 1.0 / dt if dt > 0 else 0.0

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    # Hien thi anh va mask
    cv2.imshow("Line Detection", frame)
    cv2.imshow("Binary", binary)
    cv2.imshow("ROI", roi)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):
        timestamp = int(time.time() * 1000)

        cv2.imwrite(
            f"{SNAPSHOT_DIR}/result_{timestamp}.jpg",
            frame
        )

        cv2.imwrite(
            f"{SNAPSHOT_DIR}/binary_{timestamp}.jpg",
            binary
        )

        print("Da luu anh ket qua.")

    elif key == ord("q"):
        break


# ==================================================
# 5. GIAI PHONG TAI NGUYEN
# ==================================================

cap.release()
cv2.destroyAllWindows()

print("Da ket thuc chuong trinh.")
