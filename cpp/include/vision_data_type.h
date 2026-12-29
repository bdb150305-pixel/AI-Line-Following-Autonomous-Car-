#ifndef VISION_DATA_TYPE_H
#define VISION_DATA_TYPE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* CAN ID thống nhất giữa Jetson Nano và STM32 */
#define VISION_CAN_ID   0x100U
#define VISION_CAN_DLC  8U

/* Trạng thái nhận diện làn đường (byte status hoặc dùng kèm confidence) */
typedef enum {
    VISION_STATUS_OK        = 0,
    VISION_STATUS_LOW_CONF  = 1,
    VISION_STATUS_LOST_LINE = 2
} VisionStatus;

/* Dữ liệu thị giác trước khi đóng gói CAN */
typedef struct {
    int16_t  offset_mm;      /* Sai lệch ngang (mm): quy ước + là xe lệch PHẢI */
    int16_t  angle_cdeg;     /* Góc lệch (0.01 deg): ví dụ -1826 = -18.26 deg */
    uint8_t  confidence;     /* Độ tin cậy 0..100 */
    uint8_t  alive_counter;  /* Bộ đếm tăng liên tục 0..255 */
    uint8_t  status;         /* VisionStatus */
    uint8_t  crc8;           /* CRC-8 tính trên 7 byte đầu */
} VisionCanData;

/* CRC-8 (polynomial 0x07, init 0x00) */
static inline uint8_t vision_crc8(const uint8_t* data, uint8_t len) {
    uint8_t crc = 0x00U;
    for (uint8_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (uint8_t b = 0; b < 8; ++b) {
            if (crc & 0x80U) {
                crc = (uint8_t)((crc << 1) ^ 0x07U);
            } else {
                crc = (uint8_t)(crc << 1);
            }
        }
    }
    return crc;
}

/* Đóng gói VisionCanData -> 8 byte CAN frame (Little-Endian) */
static inline void vision_pack_frame(const VisionCanData* in, uint8_t out[8]) {
    out[0] = (uint8_t)(in->offset_mm & 0xFF);
    out[1] = (uint8_t)((in->offset_mm >> 8) & 0xFF);
    out[2] = (uint8_t)(in->angle_cdeg & 0xFF);
    out[3] = (uint8_t)((in->angle_cdeg >> 8) & 0xFF);
    out[4] = in->confidence;
    out[5] = in->alive_counter;
    out[6] = in->status;
    out[7] = vision_crc8(out, 7);
}

/* Giải mã 8 byte CAN frame -> VisionCanData, trả về 1 nếu CRC đúng, 0 nếu sai */
static inline uint8_t vision_unpack_frame(const uint8_t in[8], VisionCanData* out) {
    uint8_t calc_crc = vision_crc8(in, 7);
    out->offset_mm     = (int16_t)((uint16_t)in[0] | ((uint16_t)in[1] << 8));
    out->angle_cdeg    = (int16_t)((uint16_t)in[2] | ((uint16_t)in[3] << 8));
    out->confidence    = in[4];
    out->alive_counter = in[5];
    out->status        = in[6];
    out->crc8          = in[7];
    return (calc_crc == in[7]) ? 1U : 0U;
}

#ifdef __cplusplus
}
#endif

#endif /* VISION_DATA_TYPE_H */