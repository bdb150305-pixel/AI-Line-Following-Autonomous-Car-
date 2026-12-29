#ifndef LANE_DETECTOR_HPP
#define LANE_DETECTOR_HPP

#include <opencv2/opencv.hpp>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>

struct LaneResult {
    int16_t offset_error_mm = 0;   // Sai lệch ngang so với tâm làn (mm)
    int16_t angle_error_cdeg = 0;  // Sai lệch góc hướng (0.01 độ)
    uint8_t confidence = 0;        // Độ tin cậy (0..100)
    bool line_detected = false;
    cv::Mat bev_debug;             // Ảnh debug Bird's-Eye View
};

class LaneDetector {
public:
    struct Config {
    int work_width = 640;
    int work_height = 480;
    double lane_width_mm = 300.0;      // Đổi theo bề rộng làn sân thực tế
    double pixels_per_mm = 0.8;        // Thay bằng hệ số đo thực tế từ ảnh BEV
    int brightness_thresh = 140;
    int sobel_thresh = 35;
    double ema_alpha = 0.35;
    int min_component_area = 120;
    int max_offset_step_mm = 20;       // Phù hợp xe rộng 150 mm
    int max_angle_step_cdeg = 700;     // 7.00 deg/frame
};

    LaneDetector() : LaneDetector(Config()) {}

    explicit LaneDetector(const Config& cfg) : cfg_(cfg) {
        updatePerspectiveMatrix();
    }

    LaneResult process(const cv::Mat& input) {
        LaneResult res;
        if (input.empty()) return res;


        // 0. Chuẩn hóa kích thước ảnh đầu vào (tránh lệch khi gặp các frame khác size)
        cv::Mat resized;
        if (input.cols != cfg_.work_width || input.rows != cfg_.work_height) {
            cv::resize(input, resized, cv::Size(cfg_.work_width, cfg_.work_height));
        } else {
            resized = input;
        }

        // 1. Biến đổi góc nhìn Bird's-Eye View (IPM)
        cv::Mat bev;
        cv::warpPerspective(resized, bev, m_persp_, cv::Size(cfg_.work_width, cfg_.work_height),
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        // 2. Tiền xử lý & tạo mặt nạ vạch làn (độ sáng + Sobel X)
        cv::Mat gray, blur, bright_mask, sobel_x, abs_sobel, grad_mask, mask;
        cv::cvtColor(bev, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, blur, cv::Size(5, 5), 0);

        cv::threshold(blur, bright_mask, cfg_.brightness_thresh, 255, cv::THRESH_BINARY);

        cv::Sobel(blur, sobel_x, CV_16S, 1, 0, 3);
        cv::convertScaleAbs(sobel_x, abs_sobel);
        cv::threshold(abs_sobel, grad_mask, cfg_.sobel_thresh, 255, cv::THRESH_BINARY);

        cv::bitwise_or(bright_mask, grad_mask, mask);
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5,3)));
        cv::dilate(mask, mask, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 3)));
        filterSmallComponents(mask, cfg_.min_component_area);

        // 3. Tìm tâm vạch ở dải gần (dưới) và dải xa hơn (giữa-dưới)
        const int h = mask.rows;
        const int w = mask.cols;
        const int mid_x = w / 2;

        const double near_center = findLaneCenterInBand(
            mask, static_cast<int>(h * 0.72), static_cast<int>(h * 0.92), mid_x);
        const double far_center = findLaneCenterInBand(
            mask, static_cast<int>(h * 0.48), static_cast<int>(h * 0.68), mid_x);

        cv::cvtColor(mask, res.bev_debug, cv::COLOR_GRAY2BGR);

        if (near_center < 0.0) {
            lost_streak_++;
            has_prev_ = false;
            res.line_detected = false;
            res.confidence = 0;
            res.offset_error_mm = 0;
            res.angle_error_cdeg = 0;
            return res;
        }

        lost_streak_ = 0;

        // Kết hợp dải gần và dải xa để ổn định tâm bám
        const double target_x = (far_center >= 0.0)
            ? (0.65 * near_center + 0.35 * far_center)
            : near_center;

        const double offset_px = target_x - static_cast<double>(mid_x);
        const double raw_offset_mm = offset_px / std::max(0.05, cfg_.pixels_per_mm);

        double raw_angle_deg = 0.0;
        if (far_center >= 0.0) {
            const double dy_px = (h * 0.82) - (h * 0.58);
            const double dx_px = far_center - near_center;
            raw_angle_deg = std::atan2(dx_px, dy_px) * 180.0 / CV_PI;
        }

        // 4. Làm mượt EMA để giảm rung giật khi gửi qua CAN
        // 4. Làm mượt EMA & giới hạn bước nhảy để giảm rung giật khi gửi qua CAN
        double smooth_offset_mm = raw_offset_mm;
        double smooth_angle_deg = raw_angle_deg;
        if (has_prev_) {
            const double ema_offset = cfg_.ema_alpha * raw_offset_mm + (1.0 - cfg_.ema_alpha) * prev_offset_mm_;
            const double ema_angle  = cfg_.ema_alpha * raw_angle_deg  + (1.0 - cfg_.ema_alpha) * prev_angle_deg_;

            smooth_offset_mm = clampStep(prev_offset_mm_, ema_offset, cfg_.max_offset_step_mm);
            smooth_angle_deg = clampStep(prev_angle_deg_, ema_angle,  cfg_.max_angle_step_cdeg / 100.0);
        }
        prev_offset_mm_ = smooth_offset_mm;
        prev_angle_deg_ = smooth_angle_deg;
        has_prev_ = true;

        res.line_detected = true;
        res.confidence = (far_center >= 0.0) ? 90 : 70;
        res.offset_error_mm = static_cast<int16_t>(
            std::clamp(std::llround(smooth_offset_mm), -32000LL, 32000LL));
        res.angle_error_cdeg = static_cast<int16_t>(
            std::clamp(std::llround(smooth_angle_deg * 100.0), -32000LL, 32000LL));

        // 5. Vẽ điểm tham chiếu lên ảnh debug
        cv::line(res.bev_debug, cv::Point(mid_x, 0), cv::Point(mid_x, h - 1), cv::Scalar(255, 0, 0), 1);
        cv::circle(res.bev_debug, cv::Point(static_cast<int>(near_center), static_cast<int>(h * 0.82)),
                   6, cv::Scalar(0, 255, 0), -1);
        if (far_center >= 0.0) {
            cv::circle(res.bev_debug, cv::Point(static_cast<int>(far_center), static_cast<int>(h * 0.58)),
                       6, cv::Scalar(0, 255, 255), -1);
        }

        return res;
    }

    int lostStreak() const { return lost_streak_; }

private:
    Config cfg_;
    cv::Mat m_persp_;
    bool has_prev_ = false;
    double prev_offset_mm_ = 0.0;
    double prev_angle_deg_ = 0.0;
    int lost_streak_ = 0;

    static double clampStep(double current, double target, double max_step) {
        if (max_step <= 0.0) return target;
        const double diff = target - current;
        if (diff > max_step) return current + max_step;
        if (diff < -max_step) return current - max_step;
        return target;
    }

    void filterSmallComponents(cv::Mat& mask, int min_area) const {
        if (mask.empty() || min_area <= 0) return;

        cv::Mat labels, stats, centroids;
        const int n_labels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
        if (n_labels <= 1) return;

        cv::Mat filtered = cv::Mat::zeros(mask.size(), CV_8U);
        for (int i = 1; i < n_labels; ++i) {
            const int area = stats.at<int>(i, cv::CC_STAT_AREA);
            const int width = stats.at<int>(i, cv::CC_STAT_WIDTH);
            const int height = std::max(1, stats.at<int>(i, cv::CC_STAT_HEIGHT));

            // Bỏ cụm quá nhỏ hoặc đường nằm ngang trải dài bất thường
            if (area >= min_area && static_cast<double>(width) <= static_cast<double>(height) * 3.0) {
                filtered.setTo(255, labels == i);
            }
        }
        mask = filtered;
    }

    void updatePerspectiveMatrix() {
        const float w = static_cast<float>(cfg_.work_width);
        const float h = static_cast<float>(cfg_.work_height);

        // 4 điểm vùng nhìn trước xe trên ảnh gốc -> ánh xạ ra khung BEV
        std::vector<cv::Point2f> src_pts = {
            cv::Point2f(w * 0.34f, h * 0.45f),
            cv::Point2f(w * 0.66f, h * 0.45f),
            cv::Point2f(w * 0.96f, h * 0.95f),
            cv::Point2f(w * 0.04f, h * 0.95f)
        };

        std::vector<cv::Point2f> dst_pts = {
            cv::Point2f(w * 0.20f, 0.0f),
            cv::Point2f(w * 0.80f, 0.0f),
            cv::Point2f(w * 0.80f, h),
            cv::Point2f(w * 0.20f, h)
        };

        m_persp_ = cv::getPerspectiveTransform(src_pts, dst_pts);
    }

    double findLaneCenterInBand(const cv::Mat& mask, int y_top, int y_bot, int ref_x) const {
        y_top = std::clamp(y_top, 0, mask.rows - 1);
        y_bot = std::clamp(y_bot, y_top + 1, mask.rows);

        const cv::Mat band = mask.rowRange(y_top, y_bot);
        cv::Mat col_sum;
        cv::reduce(band, col_sum, 0, cv::REDUCE_SUM, CV_32S);

        int left_best_x = -1, left_best_val = 0;
        int right_best_x = -1, right_best_val = 0;
        const int min_peak = std::max(255, (y_bot - y_top) * 128);

        for (int x = 0; x < mask.cols; ++x) {
            const int val = col_sum.at<int>(0, x);
            if (x < ref_x && val > left_best_val) {
                left_best_val = val;
                left_best_x = x;
            } else if (x >= ref_x && val > right_best_val) {
                right_best_val = val;
                right_best_x = x;
            }
        }

        const bool has_left = (left_best_x >= 0 && left_best_val >= min_peak);
        const bool has_right = (right_best_x >= 0 && right_best_val >= min_peak);
        const double half_lane_px = 0.5 * cfg_.lane_width_mm * cfg_.pixels_per_mm;

        if (has_left && has_right) {
            return 0.5 * (static_cast<double>(left_best_x) + static_cast<double>(right_best_x));
        }
        if (has_left) {
            return static_cast<double>(left_best_x) + half_lane_px;
        }
        if (has_right) {
            return static_cast<double>(right_best_x) - half_lane_px;
        }
        return -1.0;
    }
};

#endif // LANE_DETECTOR_HPP