"""Watermark-remover settings for Python callers (no GUI, no .exe).

  options_from({"cut": 0.8}, preset="balanced")  -> Options   (pure: nothing is saved)
  clean_pdf(src, dst, {"cut": 0.8})               -> the same result as the GUI with those values

Names are the GUI's own names (the keys of settings.json), so a value means the same in the GUI,
on the command line (--settings '{"cut": 0.8}') and from Jarvis.

settings.json (the GUI's last values) is only ever READ here, through load_saved(). Nothing in this
module writes it: a run with overrides changes that run only.
"""
import json
import os
from dataclasses import replace

from .pipeline import PRESETS, Options, process

GUI_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "settings.json"))

# GUI name -> (Options field, kind)
FIELDS = {
    "structural": ("structural", "bool"),
    "images": ("remove_images", "bool"),
    "forms": ("remove_forms", "bool"),
    "rotated": ("remove_rotated_text", "bool"),
    "repeated": ("remove_repeated_text", "bool"),
    "erase": ("erase_boxes", "str"),
    "raster": ("raster", "choice"),
    "dpi": ("dpi", "int"),
    "outdpi": ("out_dpi", "int"),
    "upscale": ("upscale", "choice"),
    "aimodel": ("ai_model", "str"),
    "gray": ("gray", "bool"),
    "safe": ("safe", "bool"),
    "vector": ("vectorize", "bool"),
    "colorpages": ("color_pages", "choice"),
    "multipage": ("multipage", "bool"),
    "levels": ("levels", "bool"),
    "repdark": ("repeat_dark", "bool"),
    "png": ("use_png", "bool"),
    "ink": ("ink_t", "float"),
    "cut": ("wm_cut", "float"),
    "floor": ("floor", "float"),
}
RANGES = {"dpi": (72, 600), "outdpi": (0, 2400), "ink": (0.0, 1.0), "cut": (0.0, 1.0), "floor": (0.0, 1.0)}
CHOICES = {"raster": ("auto", "always", "never"), "upscale": ("bicubic", "smooth", "ai"), "colorpages": ("keep", "grey")}
PRESET_NAMES = tuple(PRESETS)
ALLOWED = tuple(sorted(FIELDS)) + ("preset",)
_TRUE = {"true", "on", "yes", "1"}
_FALSE = {"false", "off", "no", "0"}


def _coerce(key, kind, val):
    if kind == "bool":
        if isinstance(val, bool):
            return val
        if isinstance(val, str) and val.strip().lower() in _TRUE | _FALSE:
            return val.strip().lower() in _TRUE
        raise ValueError(f"'{key}' must be true or false, not {val!r}")
    if kind == "str":
        return str(val)
    if kind == "choice":
        if str(val) not in CHOICES[key]:
            raise ValueError(f"'{key}' must be one of {', '.join(CHOICES[key])}, not {val!r}")
        return str(val)
    try:
        num = float(val)
    except (TypeError, ValueError):
        raise ValueError(f"'{key}' must be a number, not {val!r}")
    lo, hi = RANGES[key]
    if not lo <= num <= hi:
        raise ValueError(f"'{key}' must be between {lo:g} and {hi:g}, not {val!r}")
    return int(num) if kind == "int" else num


def options_from(overrides=None, preset="balanced") -> Options:
    """A preset plus the given GUI-named values. Unknown names and bad values raise ValueError."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset '{preset}'. Use one of: {', '.join(PRESET_NAMES)}")
    changes = {}
    for key, val in dict(overrides or {}).items():
        if key == "preset":
            preset = str(val)
            if preset not in PRESETS:
                raise ValueError(f"unknown preset '{preset}'. Use one of: {', '.join(PRESET_NAMES)}")
            continue
        if key not in FIELDS:
            raise ValueError(f"unknown setting '{key}'. Allowed: {', '.join(ALLOWED)}")
        field, kind = FIELDS[key]
        changes[field] = _coerce(key, kind, val)
    return replace(PRESETS[preset], **changes)


def load_saved(path=None) -> dict:
    """The GUI's last values, read-only, with only the names this module knows. Missing file -> {}."""
    try:
        with open(path or GUI_FILE, encoding="utf-8") as fh:
            values = json.load(fh).get("values", {})
    except (OSError, ValueError, AttributeError):
        return {}
    return {k: v for k, v in values.items() if k in FIELDS or k == "preset"}


def clean_pdf(src, dst, overrides=None, preset="balanced", progress=lambda f, m: None, cancel=lambda: False):
    """Clean one PDF with the preset and the given values. Returns process()'s result."""
    return process(src, dst, options_from(overrides, preset), progress, cancel)
