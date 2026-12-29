import os
import time
import cv2
import numpy as np

# ==================================================
# 1. CAU HINH MO PHONG
# ==================================================
VIDEO_PATH = "data/sim_hard_cases.mp4"
SNAPSHOT_DIR = "snapshots"
THRESHOLD_VALUE = 180
ROI_START_RATIO = 0.60
MIN_CONTOUR_AREA = 50.0
ROW_RATIOS = [0.25, 0.50, 0.75, 0.95]

os.makedirs("data", exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

rng = np.random.default_rng(42)


# ==================================================
# 2. TAO VIDEO GIA LAP CO VACH DUT, NHIEU VA BONG DO
# ==================================================
def generate_hard_video(path, num_frames=240, fps=30.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("Khong tao duoc video gia lap!")

    for i in range(num_frames):
        # Nen duong xam toi + nhieu hat nhe
        noise = rng.integers(-12, 13, size=(480, 640), dtype=np.int16)
        base_gray = np.clip(55 + noise, 0, 255).astype(np.uint8)
        frame = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)

        # Vach cong + dao dong theo thoi gian
        offset = int(np.sin(i / 14.0) * 55)
        points = []
        for y in range(0, 480, 5):
            curve = 0.0011 * (y - 240) ** 2 * np.sign(np.cos(i / 45.0))
            x = int(320 + offset + curve)
            points.append([x, y])

        # Gia lap vach dut doan theo chu ky
        # Cứ 40 frame thì có 10 frame ngắt vạch để test trạng thái mất làn
        is_dashed_gap = (i % 40) >= 30
        if not is_dashed_gap:
            pts_arr = np.array(points, dtype=np.int32)
            cv2.polylines(frame, [pts_arr], isClosed=False, color=(255, 255, 255), thickness=20)

        # Gia lap 1 vung bong do di chuyen ngang qua mat duong
        shadow_x1 = int((i * 4) % 760) - 120
        shadow_x2 = shadow_x1 + 140
        sx1 = max(0, shadow_x1)
        sx2 = min(640, shadow_x2)
        if sx2 > sx1:
            # Làm tối vùng bóng đổ (nhưng vẫn giữ vạch trắng sáng hơn nền tối)
            frame[180:480, sx1:sx2] = (frame[180:480, sx1:sx2].astype(np.float32) * 0.45).astype(np.uint8)

        # Them vai dom nhieu nho ngoai vach
        for _ in range(8):
            nx = int(rng.integers(20, 620))
            ny = int(rng.integers(280, 470))
            cv2.circle(frame, (nx, ny), int(rng.integers(2, 5)), (210, 210, 210), -1)

        writer.write(frame)

    writer.release()
    print("Da tao xong video mo phong:", path)


if not os.path.exists(VIDEO_PATH):
    generate_hard_video(VIDEO_PATH)


# ==================================================
# 3. CHAY THUAT TOAN KIEM TRA
# ==================================================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError("Khong mo duoc video!")

print("Nhan 's' de luu anh snapshot, 'q' de thoat.")
prev_t = time.perf_counter()

while True:
    ret, frame = cap.read()
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    h, w = frame.shape[:2]
    center_x = w // 2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, THRESHOLD_VALUE, 255, cv2.THRESH_BINARY)

    roi_y = int(h * ROI_START_RATIO)
    roi = binary[roi_y:h, :]

    contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_roi = np.zeros_like(roi)
    for cnt in contours:
        if cv2.contourArea(cnt) >= MIN_CONTOUR_AREA:
            cv2.drawContours(clean_roi, [cnt], -1, 255, thickness=cv2.FILLED)

    pts_found = []
    for ratio in ROW_RATIOS:
        yr = min(int(clean_roi.shape[0] * ratio), clean_roi.shape[0] - 1)
        xs = np.where(clean_roi[yr, :] > 0)[0]
        if len(xs) > 0:
            pts_found.append((int(xs.mean()), roi_y + yr))

    detected = len(pts_found) >= 2
    if detected:
        x_far, y_far = pts_found[0]
        x_near, y_near = pts_found[-1]
        offset_err = x_near - center_x
        angle_err = float(np.degrees(np.arctan2(x_near - x_far, max(y_near - y_far, 1))))
        conf = int(min(100, (len(pts_found) / len(ROW_RATIOS)) * 100))

        for pt in pts_found:
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)
        cv2.line(frame, (x_far, y_far), (x_near, y_near), (0, 255, 255), 2)
        cv2.putText(frame, f"Offset: {offset_err} px | Angle: {angle_err:.1f} deg | Conf: {conf}%",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    else:
        cv2.putText(frame, "LOST LINE (Conf: 0%)",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    now_t = time.perf_counter()
    fps = 1.0 / (now_t - prev_t) if (now_t - prev_t) > 0 else 0.0
    prev_t = now_t

    cv2.rectangle(frame, (0, roi_y), (w - 1, h - 1), (0, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.imshow("Hard Case Simulation", frame)
    cv2.imshow("Clean ROI", clean_roi)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        ts = int(time.time() * 1000)
        cv2.imwrite(f"{SNAPSHOT_DIR}/sim_{ts}.jpg", frame)
        cv2.imwrite(f"{SNAPSHOT_DIR}/sim_roi_{ts}.jpg", clean_roi)
        print("Da luu snapshot:", ts)
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
