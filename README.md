# AI Line Following Autonomous Car

## 1. Giới thiệu

Dự án xây dựng hệ thống xe tự hành có khả năng phát hiện vạch đường bằng camera và điều khiển xe bám theo vạch.

Dự án kết hợp Computer Vision, Machine Learning/Deep Learning và Hệ thống nhúng.

## 2. Mục tiêu

- Thu nhận hình ảnh từ video hoặc camera.
- Phát hiện vạch đường bằng OpenCV.
- Tính toán sai lệch giữa vị trí vạch và tâm ảnh.
- Xây dựng cơ sở để truyền lệnh điều khiển đến ESP32/STM32.
- Nghiên cứu và so sánh phương pháp OpenCV với Machine Learning và Deep Learning.

## 3. Công nghệ sử dụng

- Python
- NumPy
- OpenCV
- Git và GitHub

## 4. Chức năng đã hoàn thành

- Tạo video giả lập có vạch đường.
- Đọc và hiển thị video bằng OpenCV.
- Chụp và lưu khung hình.
- Chuyển ảnh sang Grayscale.
- Làm mượt ảnh bằng Gaussian Blur.
- Nhị phân hóa ảnh bằng Threshold.
- Phát hiện vạch và tính sai lệch theo pixel.
- Hiển thị ảnh nhị phân và thông tin phát hiện.

## 5. Cài đặt

Cài đặt Python phù hợp, sau đó chạy:

```bash
python -m pip install -r requirements.txt
```

## 6. Chạy chương trình

```bash
python opencv_line_detection.py
```

Phím điều khiển:

- `s`: lưu ảnh kết quả.
- `q`: thoát chương trình.

Nếu chưa có video thử nghiệm, chương trình sẽ tạo video giả lập khi chạy.

## 7. Lộ trình phát triển

- [x] Xây dựng pipeline OpenCV cơ bản.
- [ ] Cải thiện phát hiện vạch trên đường cong.
- [ ] Làm mượt tín hiệu sai lệch.
- [ ] Xây dựng bộ điều khiển dựa trên sai lệch.
- [ ] Tích hợp giao tiếp UART với vi điều khiển.
- [ ] Thử nghiệm Machine Learning.
- [ ] Xây dựng mô hình CNN.
- [ ] Đánh giá và so sánh các phương pháp.

## 8. Phạm vi hiện tại

Đây là phiên bản thử nghiệm thuật toán Computer Vision trên video. Hệ thống chưa được xác nhận hoạt động trên xe tự hành thực tế.