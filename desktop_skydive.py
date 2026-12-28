import os
import io
import base64
import platform

from PIL import Image

ALLOW_CONTROL = (
    os.getenv("ALLOW_DESKTOP_CONTROL", "false").lower() == "true"
)


def detect_device(user_agent=""):
    ua = user_agent.lower()

    if any(x in ua for x in ["iphone", "ipad", "android"]):
        return {
            "device": "mobile",
            "computer_control": False,
            "execution": "cloud"
        }

    if platform.system() in ("Windows", "Linux", "Darwin"):
        return {
            "device": "desktop",
            "computer_control": ALLOW_CONTROL,
            "execution": "local"
        }

    return {
        "device": "unknown",
        "computer_control": False,
        "execution": "cloud"
    }


def capture_screen():
    if not ALLOW_CONTROL:
        raise PermissionError("Desktop capture is disabled.")

    import pyautogui

    screenshot = pyautogui.screenshot()

    image = Image.open(screenshot)
    image.thumbnail((1600, 1000))

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)

    return base64.b64encode(buffer.getvalue()).decode()


def execute_approved_action(action, payload):
    if not ALLOW_CONTROL:
        raise PermissionError("Desktop control is disabled.")

    if action not in ("move_mouse", "click", "type_text", "press_key"):
        raise ValueError("Unsupported desktop action.")

    import pyautogui

    if action == "move_mouse":
        x = int(payload["x"])
        y = int(payload["y"])

        width, height = pyautogui.size()

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Coordinates outside screen.")

        pyautogui.moveTo(x, y, duration=0.2)

    elif action == "click":
        x = int(payload["x"])
        y = int(payload["y"])

        width, height = pyautogui.size()

        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("Coordinates outside screen.")

        pyautogui.click(x, y)

    elif action == "type_text":
        value = str(payload["text"])

        if len(value) > 500:
            raise ValueError("Text too long.")

        pyautogui.write(value, interval=0.03)

    elif action == "press_key":
        allowed = {
            "enter", "tab", "escape",
            "backspace", "delete", "space",
            "up", "down", "left", "right"
        }

        key = str(payload["key"]).lower()

        if key not in allowed:
            raise ValueError("Unsupported keyboard key.")

        pyautogui.press(key)

    return {"success": True}