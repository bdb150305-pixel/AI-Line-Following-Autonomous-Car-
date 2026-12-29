#include <chrono>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <string>
#include <sstream>
#include <thread>

#if defined(__has_include)
#if __has_include(<filesystem>)
#include <filesystem>
namespace fs = std::filesystem;
#elif __has_include(<experimental/filesystem>)
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#else
#error "No filesystem header found"
#endif
#else
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

#include <opencv2/opencv.hpp>
#include "frame_source.hpp"
#include "lane_detector.hpp"
#include "vision_data_type.h"
#include "can_sender.hpp"

namespace {

constexpr int kLostStreakLimit = 5;
constexpr uint8_t kLowConfThreshold = 75;

int readRateHz() {
    if (const char* env_rate = std::getenv("CAN_RATE_HZ")) {
        const int parsed = std::atoi(env_rate);
        if (parsed > 0 && parsed <= 200) {
            return parsed;
        }
    }
    return 0;  // 0 = không ép sleep (giữ tốc độ đọc video/snapshot như cũ)
}

uint8_t mapVisionStatus(bool detected, uint8_t confidence, int lost_streak) {
    if (!detected) {
        return (lost_streak >= kLostStreakLimit) ? VISION_STATUS_LOST_LINE
                                                : VISION_STATUS_LOW_CONF;
    }
    return (confidence < kLowConfThreshold) ? VISION_STATUS_LOW_CONF
                                            : VISION_STATUS_OK;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Cach dung: ./vision_node <duong_dan_nguon> [--save-bev] [--can <ifname>]\n";
        return 1;
    }

    const std::string source_path = argv[1];
    bool save_bev = false;
    std::string can_ifname;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--save-bev") {
            save_bev = true;
        } else if (arg == "--can" && i + 1 < argc) {
            can_ifname = argv[++i];
        }
    }

    if (can_ifname.empty()) {
        if (const char* env_if = std::getenv("CAN_IFACE")) {
            can_ifname = env_if;
        }
    }

    FrameSource src;
    if (!src.open(source_path)) {
        return 1;
    }

    CanSender can_sender(VISION_CAN_ID, can_ifname.empty() ? "can0" : can_ifname);
    if (!can_ifname.empty()) {
        if (!can_sender.open(can_ifname)) {
            std::cerr << "[CAN] Khong mo duoc giao dien " << can_ifname
                      << ", chay SIM mode cho frame khong gui SocketCAN.\n";
        }
    }

    if (save_bev) {
        fs::create_directories("bev_out");
    }

    LaneDetector detector;
    cv::Mat frame;
    size_t frame_count = 0;
    uint8_t alive = 0;

    int lost_streak = 0;
    int16_t last_offset_mm = 0;
    int16_t last_angle_cdeg = 0;

    const int rate_hz = readRateHz();
    const auto period = (rate_hz > 0) ? std::chrono::microseconds(1000000 / rate_hz)
                                     : std::chrono::microseconds(0);
    auto next_send_time = std::chrono::steady_clock::now();

    while (src.read(frame)) {
        const auto loop_start = std::chrono::steady_clock::now();
        ++frame_count;

        const LaneResult lr = detector.process(frame);

        int16_t out_offset_mm = 0;
        int16_t out_angle_cdeg = 0;
        uint8_t out_conf = 0;

        if (lr.line_detected) {
            lost_streak = 0;
            last_offset_mm = lr.offset_error_mm;
            last_angle_cdeg = lr.angle_error_cdeg;
            out_offset_mm = last_offset_mm;
            out_angle_cdeg = last_angle_cdeg;
            out_conf = lr.confidence;
        } else {
            ++lost_streak;
            if (lost_streak < kLostStreakLimit) {
                out_offset_mm = last_offset_mm;
                out_angle_cdeg = last_angle_cdeg;
                out_conf = (lr.confidence > 0) ? lr.confidence : 20;
            } else {
                out_offset_mm = 0;
                out_angle_cdeg = 0;
                out_conf = 0;
            }
        }

        VisionCanData pkt {};
        pkt.offset_mm = out_offset_mm;
        pkt.angle_cdeg = out_angle_cdeg;
        pkt.confidence = out_conf;
        pkt.alive_counter = alive++;
        pkt.status = mapVisionStatus(lr.line_detected, out_conf, lost_streak);

        uint8_t raw[VISION_CAN_DLC] {};
        vision_pack_frame(&pkt, raw);

        VisionCanData check {};
        const bool crc_ok = (vision_unpack_frame(raw, &check) != 0U);

        const bool can_open = can_sender.isOpen();
        const bool due_to_send = (rate_hz == 0) || (loop_start >= next_send_time);
        bool can_sent = false;

        if (due_to_send) {
            can_sent = can_sender.send(pkt);
            next_send_time = loop_start + period;
            const auto now = std::chrono::steady_clock::now();
            if (next_send_time < now) {
                next_send_time = now + period;
            }
        }

        std::cout << "Frame #" << frame_count
                  << " (" << frame.cols << "x" << frame.rows << ")"
                  << " | detected=" << (lr.line_detected ? "YES" : "NO")
                  << " | lost=" << lost_streak
                  << " | st=" << static_cast<int>(pkt.status)
                  << " | offset=" << pkt.offset_mm << "mm"
                  << " | angle=" << std::fixed << std::setprecision(2) << (pkt.angle_cdeg / 100.0) << "deg"
                  << " | conf=" << static_cast<int>(pkt.confidence)
                  << " | alive=" << static_cast<int>(pkt.alive_counter)
                  << " | crc_ok=" << (crc_ok ? "1" : "0");

        if (!can_ifname.empty()) {
            std::cout << " | can_tx=" << (due_to_send ? (can_sent ? "OK" : "ERR") : "SKIP")
                      << (can_open ? "" : "(SIM)");
        }
        std::cout << "\n";

        if (save_bev && !lr.bev_debug.empty()) {
            std::ostringstream oss;
            oss << "bev_out/bev_" << std::setw(4) << std::setfill('0') << frame_count << ".png";
            cv::imwrite(oss.str(), lr.bev_debug);
        }

        if (rate_hz > 0) {
            const auto elapsed = std::chrono::steady_clock::now() - loop_start;
            if (elapsed < period) {
                std::this_thread::sleep_for(period - elapsed);
            }
        }
    }

    std::cout << "Hoan tat. Tong so frame da doc: " << frame_count << "\n";
    return 0;
}