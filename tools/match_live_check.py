"""Match live check (PO OK 5 Dec 2026, about 0.10 USD): in the deployed worker image, with the worker's own secret,
(1) draw two motion graphics with the image's Chromium, (2) measure a synthetic reference and ask the REAL Claude for
the style recipe, apply it on a synthetic draft, (3) one real written request through the catalogue.
Nothing is stored; prints a JSON summary only (no keys, no links).

Run: modal run tools/match_live_check.py
"""
import json

import modal

from modal_cutsell_worker import image, secret

app = modal.App("cutsell-match-live-check")
# The container imports this script, which imports the worker module: ship both.
check_image = image.add_local_python_source("modal_cutsell_worker", "tools")


@app.function(image=check_image, secrets=[secret], timeout=900, cpu=2.0, memory=4096)
def check() -> dict:
    import subprocess
    import tempfile
    from pathlib import Path

    from cutsell_worker import advanced_edit, motion_graphics as mg
    from cutsell_worker.match_job import claude_call, claude_vision_call, copy_reference
    from cutsell_worker.serde import draft_from_dict

    out: dict = {}
    work = Path(tempfile.mkdtemp())
    # 1) graphics with the image's Chromium
    for template, fields in (("price", {"price": "$29", "label": "Only today"}), ("counter", {"to": 10000, "suffix": "+"})):
        spec = mg.spec_from_dict({"template": template, "fields": fields, "seconds": 2.0})
        path, drawn = mg.make_graphic(spec, str(work / f"{template}.mp4"))
        out[f"graphic_{template}"] = {"bytes": Path(path).stat().st_size, "scale": drawn.scale}

    # 2) a reference: flash cut, punch zoom, blur cut
    ref = work / "ref.mp4"
    graph = ("testsrc2=s=360x640:r=30:d=3,eq=brightness=0.9:enable='gte(t,2.9)'[a];"
             "testsrc=s=360x640:r=30:d=3,hue=h=90,zoompan=z='if(gte(on,45),1.35,1)':d=1:s=360x640:fps=30,"
             "eq=brightness=0.9:enable='lt(t,0.1)',gblur=sigma=12:enable='gte(t,2.85)'[b];"
             "mandelbrot=s=360x640:r=30,trim=duration=3,setpts=PTS-STARTPTS,gblur=sigma=12:enable='lt(t,0.15)'[c];"
             "[a][b][c]concat=n=3:v=1:a=0,format=yuv420p")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-filter_complex", graph, "-c:v", "libx264", str(ref)], check=True)

    def clip(cid, start, end, words):
        text = " ".join(w["text"] for w in words)
        return {"clip_id": cid, "source_asset_id": "src-1", "source_order": 0, "start": start, "end": end,
                "text": text, "caption_text": text, "words": words, "selected": True}
    draft = {"schema_version": "cutsell.v1", "project_id": "live", "strategy": "mixed", "diagnostics": {},
             "selected": [clip("a", 0.0, 4.0, [{"text": "Esta", "start": 0.2, "end": 0.5},
                                               {"text": "crema", "start": 0.6, "end": 1.0},
                                               {"text": "hidrata", "start": 1.6, "end": 2.1},
                                               {"text": "muchísimo", "start": 2.8, "end": 3.5}]),
                          clip("b", 5.0, 9.0, [{"text": "cuesta", "start": 5.5, "end": 6.0},
                                               {"text": "29", "start": 6.0, "end": 6.4},
                                               {"text": "dólares", "start": 7.2, "end": 7.8}]),
                          clip("c", 10.0, 13.0, [{"text": "cómprala", "start": 10.5, "end": 11.0},
                                                 {"text": "hoy", "start": 11.1, "end": 11.4}])],
             "alternates": [], "discarded": []}
    usage: dict = {"model": None, "calls": 0, "cost_usd": 0.0}
    copy = copy_reference(draft, str(ref), call_vision=claude_vision_call(usage), transcribe=None,
                          validate=draft_from_dict)
    out["reference"] = {"measures": copy["measures"], "recipe": copy["recipe"], "copied": copy["copied"],
                        "not_copied": copy["not_copied"], "not_done": copy["not_done"]}

    # 3) a written request through the catalogue
    call, used = claude_call()
    answer = advanced_edit.handle_request("pon un whip en el corte, un precio de 29 dólares cuando digo 29 y "
                                          "un zoom con rebote en 'muchísimo'", copy["draft"], call,
                                          validate=draft_from_dict)
    out["request"] = {"done": answer["done"], "not_done": answer["not_done"], "cannot": answer["cannot"],
                      "question": answer["question"], "pending_graphics": [p["spec"]["template"] for p in
                                                                          answer["draft"].get("_pending_graphics", [])]}
    out["usage"] = {"vision": usage, "request": used}
    return out


@app.local_entrypoint()
def main():
    print("MATCH_LIVE_CHECK " + json.dumps(check.remote(), ensure_ascii=False))
