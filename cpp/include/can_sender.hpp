#ifndef CAN_SENDER_HPP
#define CAN_SENDER_HPP

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>

#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "vision_data_type.h"

class CanSender {
public:
    explicit CanSender(uint32_t can_id = VISION_CAN_ID, std::string ifname = "can0")
        : can_id_(can_id), ifname_(std::move(ifname)) {}

    ~CanSender() { closeSocket(); }

    bool init() {
        closeSocket();

        sock_fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
        if (sock_fd_ < 0) {
            std::perror("[CAN] socket PF_CAN failed -> SIM mode");
            sim_mode_ = true;
            return false;
        }

        struct ifreq ifr {};
        std::strncpy(ifr.ifr_name, ifname_.c_str(), IFNAMSIZ - 1);
        if (::ioctl(sock_fd_, SIOCGIFINDEX, &ifr) < 0) {
            std::perror(("[CAN] missing iface " + ifname_ + " -> SIM mode").c_str());
            closeSocket();
            sim_mode_ = true;
            return false;
        }

        struct sockaddr_can addr {};
        addr.can_family = AF_CAN;
        addr.can_ifindex = ifr.ifr_ifindex;
        if (::bind(sock_fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
            std::perror(("[CAN] bind failed on " + ifname_ + " -> SIM mode").c_str());
            closeSocket();
            sim_mode_ = true;
            return false;
        }

        sim_mode_ = false;
        std::cout << "[CAN] SocketCAN ready on " << ifname_
                  << " (ID=0x" << std::hex << can_id_ << std::dec << ")\n";
        return true;
    }

    bool open(const std::string& ifname) {
        ifname_ = ifname;
        return init();
    }

    bool isOpen() const { return !sim_mode_ && sock_fd_ >= 0; }
    bool isSimMode() const { return sim_mode_; }

    bool send(const VisionCanData& data, uint8_t out_raw[8] = nullptr) {
        uint8_t payload[VISION_CAN_DLC];
        vision_pack_frame(&data, payload);
        if (out_raw) {
            std::memcpy(out_raw, payload, VISION_CAN_DLC);
        }

        if (sim_mode_) {
            printSimRx(payload);
            return true;
        }

        struct can_frame frame {};
        frame.can_id = can_id_;
        frame.can_dlc = VISION_CAN_DLC;
        std::memcpy(frame.data, payload, VISION_CAN_DLC);

        const ssize_t n = ::write(sock_fd_, &frame, sizeof(frame));
        if (n != static_cast<ssize_t>(sizeof(frame))) {
            std::perror("[CAN] write failed");
            return false;
        }
        return true;
    }

private:
    uint32_t can_id_;
    std::string ifname_;
    int sock_fd_ = -1;
    bool sim_mode_ = true;

    void closeSocket() {
        if (sock_fd_ >= 0) {
            ::close(sock_fd_);
            sock_fd_ = -1;
        }
    }

    static void printSimRx(const uint8_t payload[VISION_CAN_DLC]) {
        VisionCanData rx {};
        const uint8_t ok = vision_unpack_frame(payload, &rx);

        std::cout << "[CAN-RX-SIM] hex=";
        for (int i = 0; i < static_cast<int>(VISION_CAN_DLC); ++i) {
            std::cout << std::hex << std::setw(2) << std::setfill('0')
                      << static_cast<int>(payload[i])
                      << (i == static_cast<int>(VISION_CAN_DLC) - 1 ? "" : " ");
        }
        std::cout << std::dec
                  << " | off=" << rx.offset_mm << "mm"
                  << " | ang=" << std::fixed << std::setprecision(2)
                  << (rx.angle_cdeg / 100.0) << "deg"
                  << " | conf=" << static_cast<int>(rx.confidence)
                  << " | alive=" << static_cast<int>(rx.alive_counter)
                  << " | st=" << static_cast<int>(rx.status)
                  << " | crc=0x" << std::hex << std::setw(2) << std::setfill('0')
                  << static_cast<int>(rx.crc8) << std::dec
                  << (ok ? " (OK)" : " (ERR)") << "\n";
    }
};

#endif // CAN_SENDER_HPP