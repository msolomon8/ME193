# Doodle Arm: board app (Arduino UNO Q)

A copy of the app that runs on the UNO Q (the original lives in my private ArduinoApps repo).

- `app.yaml`: the Arduino App Lab app, including the LLM brick (`llamacpp:Qwen3.5-0.8B-Q4_0`)
- `python/main.py`: MQTT, fast rules, all the skills, calibration/debug commands
- `python/brain.py`: the LLM prompt, few-shot examples, grammar and plan check
- `python/arm.py`: inverse kinematics, placing drawings, safety limits
- `python/vision.py`, `python/cnn.py`: camera, card finding, cropping, the CNN in numpy (`doodle_cnn.npz`)
- `python/matrix.py`: LED matrix font and scrolling
- `python/shapes.json`: the pen paths for all 27 doodles
- `sketch/sketch.ino`: the MCU side: servos, LED matrix, MPU-6050 IMU

To run it: copy this folder to the UNO Q and start it with Arduino App Lab (or `arduino-app-cli app start <folder>`).
