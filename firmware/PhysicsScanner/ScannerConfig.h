#pragma once
#include <stdint.h>

namespace config {
constexpr int kSda = 8;
constexpr int kScl = 9;
constexpr int kLpn = 7;
constexpr int kTrig = 4;
constexpr int kEcho = 5;
constexpr int kServo = 6;
constexpr int kMotorPins[] = {10, 11, 12, 13};

constexpr bool kEnableSonar = true;
constexpr int kServoBase = 160;
constexpr int kRadarTiltMin = 130;
constexpr int kRadarTiltMax = 170;
static_assert(kRadarTiltMin <= kServoBase && kServoBase <= kRadarTiltMax);
// 3D only: change elevation between complete horizontal passes.
constexpr int kServoScanMin = 140;
constexpr int kServoScanMax = 165;
constexpr int kServoScanStep = 5;
static_assert(kServoScanMin <= kServoBase && kServoBase <= kServoScanMax);
static_assert(kServoScanMin >= 0 && kServoScanMax <= 180 && kServoScanStep > 0);
constexpr int kServoMinUs = 500;
constexpr int kServoMaxUs = 2500;
constexpr float kPitchScale = -1.0f;
constexpr int64_t kServoSettleUs = 120000;

constexpr int kHalfStepsPerTurn = 4096;
constexpr bool kReverseMotor = false;
constexpr int kStepsPerPosition = 32;
constexpr int kPositionsPerSide = 14;
constexpr int kYawMinDeg = 10;
constexpr int kYawMaxDeg = 40;
constexpr int kSectorLimit = kStepsPerPosition * kPositionsPerSide;
constexpr int kBacklashHalfWidthSteps = 14;
constexpr int64_t kRadarStepUs = 1850;
constexpr int64_t kRadarPositionUs = 65500;
constexpr int kRadarRampSteps = 32;
constexpr int64_t kRadarRampExtraUs = 1400;
constexpr int64_t kRadarTurnPauseUs = 20000;
constexpr int64_t kScanStepUs = 2400;
constexpr int kScanRampSteps = 8;
constexpr int64_t kScanRampExtraUs = 1700;
constexpr int64_t kScanSettleUs = 65000;
constexpr int64_t kScanCaptureTimeoutUs = 260000;

constexpr uint32_t kI2cHz = 400000;
constexpr uint8_t kLidarHz = 10;
constexpr uint32_t kLidarIntegrationMs = 5;
constexpr int64_t kLidarPoseWindowUs = 4 * kLidarIntegrationMs * 1000LL + 20000;
constexpr int64_t kMaxReadyLatencyUs = 10000;
constexpr int kMaxRadarMotionCdeg = 370;
constexpr int64_t kSonarPeriodUs = 66000;
constexpr int64_t kEchoTimeoutUs = 32000;
constexpr float kSoundMmPerUs = 0.348268f;
constexpr int64_t kLinkTimeoutUs = 2300000;
}

