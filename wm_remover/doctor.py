"""Self-check: python -m wm_remover --doctor  (read-only: prints what works and what is missing)."""
import importlib
import os
import sys


def run():
    ok = True

    def line(tag, text):
        print(f"[{tag}] {text}")

    line("INFO", f"Python {sys.version.split()[0]}")
    for mod in ("pymupdf", "numpy", "PIL", "psutil", "skimage", "torch", "tkinterdnd2", "spandrel"):
        try:
            m = importlib.import_module(mod)
            line("OK", f"{mod} {getattr(m, '__version__', '')}".strip())
        except Exception:
            opt = mod in ("tkinterdnd2", "spandrel")
            line("WARN" if opt else "FAIL", f"{mod} not installed" + (" (optional)" if opt else ""))
            ok = ok and opt
    try:
        from .raster import MODELS, gpu_info
        line("OK" if "CUDA:" in gpu_info() else "WARN", gpu_info())
        folder = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
        for name, (fn, _url) in MODELS.items():
            have = os.path.exists(os.path.join(folder, fn))
            line("OK" if have else "WARN", f"AI model {name}: {'present' if have else 'not downloaded (only needed for --upscale ai)'}")
    except Exception as exc:
        line("FAIL", f"raster module: {type(exc).__name__}")
        ok = False
    try:
        import psutil
        line("INFO", f"free RAM {psutil.virtual_memory().available / 2**30:.1f} GB")
    except Exception:
        pass
    print("RESULT:", "ready" if ok else "problems found")
    return 0 if ok else 1
