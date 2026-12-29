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
MIN_CONTOUR_AREA = 50.0
ROW_RATIOS = [0.25, 0.50, 0.75, 0.95]

os.makedirs("data", exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)


# ==================================================
# 2. TAO VIDEO GIA LAP NEU CHUA CO
# ==================================================

if not os.path.exists(VIDEO_PATH):
    print("Dang tao video gia lap...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, 30.0, (640, 480))

    if not writer.isOpened():
        raise RuntimeError("Khong tao duoc video!")

    for i in range(150):
        frame = np.full((480, 640, 3), 50, dtype=np.uint8)
        offset = int(np.sin(i / 10.0) * 40)

        points = []
        for y in range(0, 480, 5):
            curve = 0.0008 * (y - 240) ** 2
            x = int(320 + offset + curve - 46)
            points.append([x, y])

        points = np.array(points, dtype=np.int32)
        cv2.polylines(frame, [points], isClosed=False, color=(255, 255, 255), thickness=20)
        writer.write(frame)

    writer.release()
    print("Da tao video:", VIDEO_PATH)


# ==================================================
# 3. MO VIDEO HOAC CAMERA
# ==================================================

cap = cv2.VideoCapture(CAMERA_ID if USE_CAMERA else VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Khong mo duoc video/camera!")

print("Bat dau xu ly. Nhan 's' de luu anh, 'q' de thoat.")
previous_time = time.perf_counter()


# ==================================================
# 4. VONG LAP XU LY ANH
# ==================================================

while True:
    ret, frame = cap.read()
    if not ret:
        if USE_CAMERA:
            print("Khong doc duoc frame tu camera.")
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    height, width = frame.shape[:2]
    image_center_x = width // 2

    # 1-3. Tien xu ly
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

    # 4. Cat ROI
    roi_start_y = int(height * ROI_START_RATIO)
    roi = binary[roi_start_y:height, :]

    # 5. Loc nhieu bang dien tich contour
    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_roi = np.zeros_like(roi)
    valid_area = 0.0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= MIN_CONTOUR_AREA:
            cv2.drawContours(clean_roi, [cnt], -1, 255, thickness=cv2.FILLED)
            valid_area += area

    # Lay mau theo tung hang trong clean_roi
    points_found = []
    for ratio in ROW_RATIOS:
        y_roi = min(int(clean_roi.shape[0] * ratio), clean_roi.shape[0] - 1)
        xs = np.where(clean_roi[y_roi, :] > 0)[0]
        if len(xs) > 0:
            x_line = int(xs.mean())
            y_image = roi_start_y + y_roi
            points_found.append((x_line, y_image))

    line_detected = len(points_found) >= 2
    offset_error = None
    angle_error = None
    confidence = 0

    if line_detected:
        x_far, y_far = points_found[0]
        x_near, y_near = points_found[-1]

        offset_error = x_near - image_center_x
        dx = x_near - x_far
        dy = max(y_near - y_far, 1)
        angle_error = float(np.degrees(np.arctan2(dx, dy)))
        confidence = int(min(100, (len(points_found) / len(ROW_RATIOS)) * 100))

        # Ve duong tim duoc va diem x_near
        for pt in points_found:
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)
        cv2.line(frame, (x_far, y_far), (x_near, y_near), (0, 255, 255), 2)
        cv2.line(frame, (image_center_x, roi_start_y), (image_center_x, height - 1), (255, 0, 0), 2)
        cv2.circle(frame, (x_near, y_near), 7, (0, 255, 0), -1)

    # 6. Hien thi thong tin
    cv2.rectangle(frame, (0, roi_start_y), (width - 1, height - 1), (0, 255, 0), 2)

    if line_detected:
        if offset_error < 0:
            status = "VACH BEN TRAI"
        elif offset_error > 0:
            status = "VACH BEN PHAI"
        else:
            status = "VACH O GIUA"

        cv2.putText(frame, f"Offset: {offset_error} px | Angle: {angle_error:.1f} deg",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"{status} (Conf: {confidence}%)",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "LOST LINE", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    current_time = time.perf_counter()
    dt = current_time - previous_time
    previous_time = current_time
    fps = 1.0 / dt if dt > 0 else 0.0

    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.imshow("Line Detection", frame)
    cv2.imshow("Binary", binary)
    cv2.imshow("Clean ROI", clean_roi)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        timestamp = int(time.time() * 1000)
        cv2.imwrite(f"{SNAPSHOT_DIR}/result_{timestamp}.jpg", frame)
        cv2.imwrite(f"{SNAPSHOT_DIR}/roi_{timestamp}.jpg", clean_roi)
        print("Da luu anh ket qua.")
    elif key == ord("q"):
        break


# ==================================================
# 5. GIAI PHONG TAI NGUYEN
# ==================================================

cap.release()
cv2.destroyAllWindows()
print("Da ket thuc chuong trinh.")
