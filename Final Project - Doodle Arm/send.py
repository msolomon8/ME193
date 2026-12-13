"""Send one command to the Doodle Arm and print every reply for a while (Mac terminal, ME193 folder).

    python3 "Final Project - Doodle Arm/send.py" 'Type "Hi" on the LED matrix and tell me when you are done'
    python3 "Final Project - Doodle Arm/send.py" /status
    python3 "Final Project - Doodle Arm/send.py" --debug center      (calibration topic, no LLM)

Shows the replies (ME193/q/mia), the LLM's plan (ME193/q/mia/plan) and status changes.
"""
import sys, time
import paho.mqtt.client as mqtt

NAME = "mia"
REPLY_TOPIC = f"ME193/q/{NAME}"
WAIT_S = 45

args = sys.argv[1:]
debug = bool(args) and args[0] == "--debug"
if debug:
    args = args[1:]
CMD_TOPIC = f"ME193/q/{NAME}/" + ("debug" if debug else "cmd")
text = " ".join(args) or "/status"


def _unused_on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(REPLY_TOPIC)
    client.subscribe(REPLY_TOPIC + "/status")
    client.subscribe(REPLY_TOPIC + "/plan")
    client.publish(CMD_TOPIC, text)
    print(f"sent on {CMD_TOPIC}: {text}   (listening {WAIT_S} s, Ctrl-C to quit)")


def on_message(client, userdata, msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg.topic}: {msg.payload.decode()}")


seen = set()


def on_message2(client, userdata, msg):
    key = (msg.topic, msg.payload)
    if key in seen:                              # same reply via the other broker
        return
    seen.add(key)
    on_message(client, userdata, msg)


clients = []
for host in ("test.mosquitto.org", "broker.hivemq.com"):   # mosquitto = the assignment's; hivemq = backup
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.on_message = on_message2
    try:
        c.connect(host, 1883, 30)
    except Exception as e:
        print(f"{host}: can't connect ({e})")
        continue
    c.loop_start()
    clients.append((host, c))
time.sleep(2)
up = [(h, c) for h, c in clients if c.is_connected()]
if not up:
    sys.exit("No MQTT broker reachable.")
for h, c in up:
    c.subscribe(REPLY_TOPIC); c.subscribe(REPLY_TOPIC + "/plan")
time.sleep(0.5)
for h, c in up:
    c.publish(CMD_TOPIC, text)
print(f"sent on {CMD_TOPIC} via {', '.join(h for h, _ in up)}: {text}   (listening {WAIT_S} s, Ctrl-C to quit)")
try:
    time.sleep(WAIT_S)
except KeyboardInterrupt:
    pass
