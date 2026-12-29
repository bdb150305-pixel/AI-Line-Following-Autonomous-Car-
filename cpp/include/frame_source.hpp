#ifndef FRAME_SOURCE_HPP
#define FRAME_SOURCE_HPP

#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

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

class FrameSource {
public:
    enum class Mode {
        NONE,
        IMAGES,
        VIDEO_OR_CAMERA
    };

    bool open(const std::string& input) {
        close();

        if (fs::exists(input) && fs::is_directory(input)) {
            for (const auto& entry : fs::directory_iterator(input)) {
                if (!fs::is_regular_file(entry.path())) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                    image_files_.push_back(entry.path().string());
                }
            }
            std::sort(image_files_.begin(), image_files_.end());
            if (!image_files_.empty()) {
                mode_ = Mode::IMAGES;
                img_idx_ = 0;
                return true;
            }
            std::cerr << "[FrameSource] Khong tim thay file anh trong thu muc: " << input << "\n";
            return false;
        }

        if (fs::exists(input)) {
            std::string ext = fs::path(input).extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
                image_files_.push_back(input);
                mode_ = Mode::IMAGES;
                img_idx_ = 0;
                return true;
            }
        }

        if (input.find("nvarguscamerasrc") != std::string::npos) {
            cap_.open(input, cv::CAP_GSTREAMER);
        } else if (input.size() == 1 && std::isdigit(static_cast<unsigned char>(input[0]))) {
            cap_.open(std::stoi(input));
        } else {
            cap_.open(input);
        }

        if (!cap_.isOpened()) {
            std::cerr << "[FrameSource] Khong mo duoc nguon: " << input << "\n";
            return false;
        }

        mode_ = Mode::VIDEO_OR_CAMERA;
        return true;
    }

    bool read(cv::Mat& frame) {
        if (mode_ == Mode::IMAGES) {
            if (img_idx_ >= image_files_.size()) return false;
            frame = cv::imread(image_files_[img_idx_++]);
            return !frame.empty();
        }
        if (mode_ == Mode::VIDEO_OR_CAMERA) {
            return cap_.read(frame) && !frame.empty();
        }
        return false;
    }

    void close() {
        if (cap_.isOpened()) cap_.release();
        image_files_.clear();
        img_idx_ = 0;
        mode_ = Mode::NONE;
    }

    ~FrameSource() { close(); }

private:
    Mode mode_ = Mode::NONE;
    cv::VideoCapture cap_;
    std::vector<std::string> image_files_;
    size_t img_idx_ = 0;
};

#endif // FRAME_SOURCE_HPP