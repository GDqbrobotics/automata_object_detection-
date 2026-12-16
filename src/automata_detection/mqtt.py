import json

import paho.mqtt.client as mqtt


def mqtt_node(*, host: str, port: int, status_topic: str, results_topic: str, command_topic: str, send_queue, event_queue, username: str = "", password: str = "", verbose: bool = False) -> None:
    """MQTT process: publish what arrives on send_queue, put the received events in event_queue.

    The items of send_queue are (kind, message), where kind is "status" or "response".
    """
    topics = {"status": status_topic, "response": results_topic}

    def on_connect(client, userdata, flags, rc):
        print("[MQTT] Connected to %s:%d with result code %s" % (host, port, rc))
        if rc == 0:
            client.subscribe(command_topic, qos=1)

    def on_connect_fail(client, userdata):
        print("[MQTT] Broker %s:%d not reachable, retrying" % (host, port))

    def on_message(client, userdata, msg):
        # A retained event is an old one: it must not start a capture nobody asked for.
        if msg.retain:
            print("[MQTT] Ignoring a retained event")
            return
        try:
            payload = json.loads(msg.payload)
        except ValueError:
            print("[MQTT] Ignoring an event that is not valid JSON")
            return
        if verbose:
            print("[MQTT] Received event:", payload)
        event_queue.put(payload)

    client = mqtt.Client()
    if username or password:
        client.username_pw_set(username, password)

    client.on_connect = on_connect
    client.on_connect_fail = on_connect_fail
    client.on_message = on_message
    # connect_async + loop_start: if the broker is off, keep retrying in the background.
    client.connect_async(host, port, 60)
    client.loop_start()

    while True:
        kind, message = send_queue.get()
        if verbose:
            print("[MQTT] Sending %s: %s" % (kind, message))
        client.publish(topics[kind], json.dumps(message), qos=1)
