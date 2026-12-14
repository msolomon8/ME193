// Doodle Arm - UNO Q MCU side (STM32).
//   LED matrix : frame(r0..r7)         Python sends 8 rows, bit c = column c (bit 0 = leftmost)
//   Servos     : arm(shoulder_us, elbow_us), relax()
//                Shoulder servo signal on D9, elbow on D10. Servo power comes from the separate
//                5-6 V battery; its ground MUST be joined to the UNO Q GND.
//   IMU        : imu() -> "yaw,pitch,roll,gz,bumps"  or "NOIMU"
//                MPU-6050 on the Qwiic connector (Wire1) or the SDA/SCL header (Wire).
//                yaw is integrated from the gyro here at 100 Hz (drifts slowly; imu_zero() resets it).
//                bumps counts sudden jolts (|accel - 1 g| > 0.35 g): the pen catching, the arm hitting something.
#include <Arduino_RouterBridge.h>
#include <Arduino_LED_Matrix.h>
#include <Servo.h>
#include <Wire.h>

// ---------------- LED matrix ----------------
Arduino_LED_Matrix matrix;
uint8_t pixels[104];   // 13 columns x 8 rows

void frame(int r0, int r1, int r2, int r3, int r4, int r5, int r6, int r7) {
  int rows[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
  for (int r = 0; r < 8; r++)
    for (int c = 0; c < 13; c++)
      pixels[r * 13 + c] = ((rows[r] >> c) & 1) ? 255 : 0;
  matrix.draw(pixels);
}

// ---------------- Servos ----------------
const int SHOULDER_PIN = 9;
const int ELBOW_PIN = 10;
const int US_MIN = 500, US_MAX = 2500;   // hard limits, never sent outside these
Servo shoulder, elbow;

int lastS = -1, lastE = -1;
void arm_forget() { lastS = -1; lastE = -1; }

int clampUs(int us) { return us < US_MIN ? US_MIN : (us > US_MAX ? US_MAX : us); }

void arm(int s_us, int e_us) {
  if (!shoulder.attached()) shoulder.attach(SHOULDER_PIN, US_MIN, US_MAX);
  if (!elbow.attached()) elbow.attach(ELBOW_PIN, US_MIN, US_MAX);
  bool fresh = (lastS < 0);
  int s = clampUs(s_us), e = clampUs(e_us);
  // only touch a servo whose pulse changed: each write can restart the PWM period (a short/long pulse = a kick)
  if (fresh || s != lastS) shoulder.writeMicroseconds(s);
  if (fresh || e != lastE) elbow.writeMicroseconds(e);
  lastS = s; lastE = e;
}

void relax() {   // stop sending pulses: the servos go limp
  arm_forget();
  shoulder.detach();
  elbow.detach();
}

// ---------------- IMU (MPU-6050) ----------------
TwoWire *bus = nullptr;
uint8_t addr = 0;
float yaw = 0, pitch = 0, roll = 0, gz = 0, gzBias = 0;
int bumps = 0;
bool imuOn = true;
// ---- recording (debug 'record <shape>'): raw IMU at 100 Hz into RAM, fetched afterwards over the Bridge ----
const int REC_N = 6000;          // 60 s
int16_t rec[REC_N][4];           // gz, ax, ay, az (raw: 65.5 LSB per deg/s, 8192 LSB per g)
int recN = 0;
bool recOn = false;
void rec_start() { recN = 0; recOn = true; imuOn = true; }
void rec_stop() { recOn = false; }
int rec_count() { return recN; }
String rec_get(int i0) {         // 40 samples from i0: "gz,ax,ay,az;..."
  String s;
  for (int i = i0; i < i0 + 40 && i < recN; i++) {
    s += rec[i][0]; s += ','; s += rec[i][1]; s += ','; s += rec[i][2]; s += ','; s += rec[i][3]; s += ';';
  }
  return s;
}   // imu_enable(0) pauses reading (test: does I2C traffic make the servos jitter?)
uint32_t lastImu = 0;

void writeReg(uint8_t reg, uint8_t val) {
  bus->beginTransmission(addr);
  bus->write(reg);
  bus->write(val);
  bus->endTransmission();
}

bool findImu() {
  TwoWire *buses[] = {&Wire1, &Wire};   // Qwiic connector first, then the SDA/SCL header pins
  uint8_t addrs[] = {0x68, 0x69};
  for (TwoWire *b : buses) {
    b->begin();
    b->setClock(400000);
    for (uint8_t a : addrs) {
      b->beginTransmission(a);
      if (b->endTransmission() == 0) { bus = b; addr = a; return true; }
    }
  }
  return false;
}

bool readRaw(int16_t v[6]) {
  bus->beginTransmission(addr);
  bus->write(0x3B);
  if (bus->endTransmission(false) != 0) return false;
  if (bus->requestFrom(addr, (uint8_t)14) != 14) return false;
  uint8_t b[14];
  for (int i = 0; i < 14; i++) b[i] = bus->read();
  v[0] = (b[0] << 8) | b[1];  v[1] = (b[2] << 8) | b[3];  v[2] = (b[4] << 8) | b[5];
  v[3] = (b[8] << 8) | b[9];  v[4] = (b[10] << 8) | b[11]; v[5] = (b[12] << 8) | b[13];
  return true;
}

void imu_enable(int on) { imuOn = on != 0; lastImu = 0; }

void imu_zero() {   // also re-measures the gyro bias: keep the arm still for ~0.5 s
  if (!bus) return;
  float sum = 0;
  int n = 0;
  int16_t v[6];
  for (int i = 0; i < 50; i++) {
    if (readRaw(v)) { sum += v[5] / 65.5f; n++; }
    delay(10);
  }
  if (n) gzBias = sum / n;
  yaw = 0;
  bumps = 0;
}

String imu() {
  if (!bus) return String("NOIMU");
  String s = String(yaw, 1);
  s += ','; s += String(pitch, 1);
  s += ','; s += String(roll, 1);
  s += ','; s += String(gz, 1);
  s += ','; s += bumps;
  return s;
}

void updateImu() {
  int16_t v[6];
  if (!readRaw(v)) return;
  if (recOn && recN < REC_N) {
    rec[recN][0] = v[5]; rec[recN][1] = v[0]; rec[recN][2] = v[1]; rec[recN][3] = v[2];
    recN++;
  }
  uint32_t now = micros();
  float dt = lastImu ? (now - lastImu) * 1e-6f : 0;
  lastImu = now;
  if (dt > 0.1f) dt = 0.1f;
  float ax = v[0] / 8192.0f, ay = v[1] / 8192.0f, az = v[2] / 8192.0f;   // +-4 g
  gz = v[5] / 65.5f - gzBias;                                            // +-500 deg/s
  if (fabsf(gz) > 0.3f) yaw += gz * dt;                                  // ignore tiny drift
  float accPitch = atan2f(-ax, sqrtf(ay * ay + az * az)) * 57.2958f;
  float accRoll = atan2f(ay, az) * 57.2958f;
  pitch = 0.98f * (pitch + v[4] / 65.5f * dt) + 0.02f * accPitch;        // complementary filter
  roll = 0.98f * (roll + v[3] / 65.5f * dt) + 0.02f * accRoll;
  float g = sqrtf(ax * ax + ay * ay + az * az);
  static uint32_t lastBump = 0;
  if (fabsf(g - 1.0f) > 0.35f && millis() - lastBump > 300) { bumps++; lastBump = millis(); }
}

// ---------------- setup / loop ----------------
void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(8);
  frame(0, 0, 0, 0x40, 0, 0, 0, 0);   // one dot: MCU is alive, waiting for Python

  if (findImu()) {
    writeReg(0x6B, 0x00);   // wake
    delay(50);
    writeReg(0x1A, 0x03);   // ~44 Hz low-pass
    writeReg(0x1B, 0x08);   // gyro +-500 deg/s
    writeReg(0x1C, 0x08);   // accel +-4 g
    imu_zero();
  }

  Bridge.begin();
  Bridge.provide_safe("frame", frame);
  Bridge.provide_safe("arm", arm);
  Bridge.provide_safe("relax", relax);
  Bridge.provide_safe("imu", imu);
  Bridge.provide_safe("imu_zero", imu_zero);
  Bridge.provide_safe("imu_enable", imu_enable);
  Bridge.provide_safe("rec_start", rec_start);
  Bridge.provide_safe("rec_stop", rec_stop);
  Bridge.provide_safe("rec_count", rec_count);
  Bridge.provide_safe("rec_get", rec_get);
}

void loop() {
  static uint32_t next = 0;
  if (bus && imuOn && (int32_t)(millis() - next) >= 0) {   // 100 Hz
    next = millis() + 10;
    updateImu();
  }
}
