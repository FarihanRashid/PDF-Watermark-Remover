import argparse
import os
import sys
from dataclasses import replace


def main():
    import multiprocessing
    multiprocessing.freeze_support()
    if "--doctor" in sys.argv[1:]:
        from .doctor import run as doctor
        raise SystemExit(doctor())
    if len(sys.argv) == 1:
        from .gui import run
        run()
        return
    from .pipeline import PRESETS, process
    from .raster import MODELS
    B = argparse.BooleanOptionalAction
    ap = argparse.ArgumentParser(prog="wm_remover", description="Remove watermarks from PDFs (GPU accelerated).")
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--batch", nargs="+", metavar="PATH", help="PDF files and/or folders; results go to a subfolder next to each PDF")
    ap.add_argument("--out-name", default="cleaned", help="batch output subfolder name (default: cleaned)")
    ap.add_argument("--inspect", type=int, metavar="PAGE", help="describe what is in the bottom 12%% of PAGE (1-based) and exit")
    ap.add_argument("--doctor", action="store_true", help="check Python, packages, GPU and models, then exit")
    ap.add_argument("--pages", type=int, metavar="N", help="trial run: process only the first N pages of SRC (writes DST, never touches SRC)")
    ap.add_argument("--preset", choices=list(PRESETS), default="balanced")
    ap.add_argument("--settings", metavar="JSON", help='GUI-named values for this run only, e.g. \'{"cut": 0.8, "multipage": false}\' (settings.json is not changed)')
    ap.add_argument("--raster", choices=["auto", "always", "never"])
    ap.add_argument("--dpi", type=int, help="minimum render DPI while cleaning")
    ap.add_argument("--out-dpi", type=int, help="output DPI, e.g. 600 / 1200 / 1600 (0 = keep)")
    ap.add_argument("--upscale", choices=["bicubic", "smooth", "ai"])
    ap.add_argument("--ai-model", choices=list(MODELS))
    ap.add_argument("--erase", help="boxes x0,y0,x1,y1 as 0-1 fractions from top-left; ';' separates")
    ap.add_argument("--color-pages", choices=["keep", "grey"], help="vectorise mode: keep colour pages as colour rasters (default) or force grey vector")
    ap.add_argument("--max-upscale", type=float, help="safe mode: max output DPI as a multiple of the scan DPI (default 3)")
    ap.add_argument("--ink", type=float, help="luminance below this is always kept (tone cleaning)")
    ap.add_argument("--cut", type=float, help="luminance above this becomes paper white (tone cleaning)")
    ap.add_argument("--floor", type=float, help="darkest watermark the multi-page model corrects")
    for flag in ("structural", "multipage", "levels", "repeated-text", "repeat-dark", "png", "gray", "safe", "vectorize"):
        ap.add_argument(f"--{flag}", action=B, default=None)
    a = vars(ap.parse_args())
    import json
    from .settings import options_from
    try:
        base_values = json.loads(a["settings"]) if a["settings"] else {}
        if not isinstance(base_values, dict):
            raise ValueError("--settings must be a JSON object")
        base = options_from(base_values, a["preset"])
    except ValueError as e:
        ap.error(str(e))
    if a["inspect"] and a["src"]:
        from .vector import inspect_page
        print(inspect_page(a["src"], a["inspect"] - 1))
        return
    if not a["batch"] and not (a["src"] and a["dst"]):
        ap.error("give SRC DST, or --batch PATH [PATH ...], or SRC --inspect PAGE")
    rename = {"erase": "erase_boxes", "ink": "ink_t", "cut": "wm_cut", "repeated_text": "remove_repeated_text",
              "png": "use_png"}
    over = {rename.get(k, k): v for k, v in a.items()
            if k not in ("src", "dst", "preset", "settings", "inspect", "batch", "out_name", "doctor", "pages") and v is not None}
    o = replace(base, **over)                    # preset + --settings, then the explicit flags win
    show = lambda f, m: print(f"{f:5.0%} {m}")
    if a["batch"]:
        from .pipeline import process_batch
        summ = process_batch(a["batch"], o, a["out_name"], show)
        for r in summ["results"]:
            print(r["status"].upper(), r["file"], r.get("output") or r.get("error") or "")
        return
    src = a["src"]
    trial = None
    if a["pages"]:
        import pymupdf
        with pymupdf.open(src) as full:
            n = min(a["pages"], len(full))
            trial = os.path.splitext(os.path.abspath(a["dst"]))[0] + ".trial_src.pdf"
            with pymupdf.open() as part:
                part.insert_pdf(full, from_page=0, to_page=n - 1)
                part.save(trial)
        src = trial
        print(f"trial run: first {n} page(s) only")
    try:
        print(process(src, a["dst"], o, show))
    finally:
        if trial and os.path.exists(trial):
            os.remove(trial)


if __name__ == "__main__":
    main()
