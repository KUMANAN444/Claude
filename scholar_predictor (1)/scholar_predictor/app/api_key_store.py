"""
Local storage for the user's Gemini API key.

"""

import json
import os

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PACKAGE_DIR)
KEY_FILE = os.path.join(_PROJECT_ROOT, ".gemini_api_key.json")


def load_api_key():
    """Returns the saved key as a string, or None if there isn't one."""
    if not os.path.exists(KEY_FILE):
        return None
    try:
        with open(KEY_FILE, "r") as fh:
            data = json.load(fh)
        key = data.get("api_key", "").strip()
        return key or None
    except Exception:
        # Corrupt file, permissions issue, whatever — just treat it as "no key"
        # rather than crashing the app on startup.
        return None


def save_api_key(key):
    with open(KEY_FILE, "w") as fh:
        json.dump({"api_key": key}, fh)


def clear_api_key():
    if os.path.exists(KEY_FILE):
        os.remove(KEY_FILE)


def mask_key(key):
    """For display only — e.g. 'AQ.A••••••••NXfAg' instead of the real key."""
    if not key:
        return "not set"
    if len(key) <= 8:
        return "•" * len(key)
    return key[:4] + "••••••••" + key[-4:]
