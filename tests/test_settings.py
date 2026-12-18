"""Checks for wm_remover.settings: names, ranges, presets, read-only saved values.

Run from the app folder:  .venv\\Scripts\\python.exe tests\\test_settings.py
"""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from wm_remover.pipeline import PRESETS  # noqa: E402
from wm_remover.settings import FIELDS, load_saved, options_from  # noqa: E402


def expect_error(fn, text):
    try:
        fn()
    except ValueError as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f"expected ValueError containing {text!r}")


def main():
    # no overrides: exactly the preset
    assert options_from({}, "balanced") == PRESETS["balanced"]
    # GUI names map to Options fields; strings from settings.json are accepted
    o = options_from({"cut": 0.8, "floor": "0.3", "ink": 0.5, "dpi": "300", "outdpi": 600,
                      "multipage": False, "repdark": "on", "raster": "always", "vector": "false"}, "print-600")
    assert (o.wm_cut, o.floor, o.ink_t, o.dpi, o.out_dpi) == (0.8, 0.3, 0.5, 300, 600), o
    assert o.multipage is False and o.repeat_dark is True and o.raster == "always" and o.vectorize is False, o
    assert o.gray == PRESETS["print-600"].gray, "untouched values keep the preset"
    # a 'preset' key inside the values picks the base
    assert options_from({"preset": "vector"}).vectorize is True
    # bad values and unknown names are refused with a clear message
    expect_error(lambda: options_from({"cut": 2}), "'cut' must be between 0 and 1")
    expect_error(lambda: options_from({"dpi": 10}), "'dpi' must be between 72 and 600")
    expect_error(lambda: options_from({"multipage": "maybe"}), "'multipage' must be true or false")
    expect_error(lambda: options_from({"raster": "sometimes"}), "'raster' must be one of")
    expect_error(lambda: options_from({"outname": "x"}), "unknown setting 'outname'")
    expect_error(lambda: options_from({}, "huge"), "unknown preset 'huge'")
    # every GUI name is known
    assert set(FIELDS) >= {"structural", "cut", "ink", "floor", "dpi", "outdpi", "raster", "vector", "repdark"}

    # load_saved reads settings.json and keeps only the names it knows; a missing file gives {}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "settings.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"values": {"cut": 0.99, "dpi": "200", "outname": "cleaned", "preset": "balanced"},
                       "geometry": "1536x841+156+0"}, fh)
        before = open(path, encoding="utf-8").read()
        saved = load_saved(path)
        assert saved == {"cut": 0.99, "dpi": "200", "preset": "balanced"}, saved
        assert open(path, encoding="utf-8").read() == before, "load_saved must not write the file"
        assert load_saved(os.path.join(d, "missing.json")) == {}
    print("test_settings: all checks passed")


if __name__ == "__main__":
    main()
