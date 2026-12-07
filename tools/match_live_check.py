"""Match live check (PO OK 5 Dec / 6 Dec 2026, about 0.03 USD): in the deployed worker image, with the worker's own
secret, (1) draw two motion graphics with the image's Chromium, (2) the 6 Dec tools (crossfade render with karaoke
captions, her font check, freeze, reverse), (3) one real written request through the catalogue asking for them.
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
    from cutsell_worker.match_job import claude_call
    from cutsell_worker.serde import draft_from_dict

    out: dict = {}
    work = Path(tempfile.mkdtemp())
    # 1) graphics with the image's Chromium
    for template, fields in (("price", {"price": "$29", "label": "Only today"}), ("counter", {"to": 10000, "suffix": "+"})):
        spec = mg.spec_from_dict({"template": template, "fields": fields, "seconds": 2.0})
        path, drawn = mg.make_graphic(spec, str(work / f"{template}.mp4"))
        out[f"graphic_{template}"] = {"bytes": Path(path).stat().st_size, "scale": drawn.scale}

    # 2) the 6 Dec tools in this image: two-shot transition render, animated captions, her font, freeze, reverse
    from cutsell_worker.kit_store import check_font_file
    from cutsell_worker.match_job import freeze_video, reverse_video
    from cutsell_worker.render import render_preview
    from cutsell_worker.render_plan import build_render_plan
    from cutsell_worker.caption_render import FONTS_DIR
    src = work / "src.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:s=360x640:r=30:d=3",
                    "-f", "lavfi", "-i", "color=blue:s=360x640:r=30:d=11", "-f", "lavfi", "-i", "sine=f=300:d=14",
                    "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(src)], check=True)

    def clip(cid, start, end, words):
        text = " ".join(w["text"] for w in words)
        return {"clip_id": cid, "source_asset_id": "src-1", "source_order": 0, "start": start, "end": end,
                "text": text, "caption_text": text, "words": words, "selected": True}
    draft = {"schema_version": "cutsell.v1", "project_id": "live", "strategy": "mixed", "diagnostics": {},
             "selected": [clip("a", 0.0, 2.0, [{"text": "Esta", "start": 0.2, "end": 0.5},
                                               {"text": "crema", "start": 0.6, "end": 1.0},
                                               {"text": "hidrata", "start": 1.2, "end": 1.8}]),
                          clip("b", 5.0, 9.0, [{"text": "cuesta", "start": 5.5, "end": 6.0},
                                               {"text": "29", "start": 6.0, "end": 6.4},
                                               {"text": "dólares", "start": 7.2, "end": 7.8}]),
                          clip("c", 10.0, 13.0, [{"text": "cómprala", "start": 10.5, "end": 11.0},
                                                 {"text": "hoy", "start": 11.1, "end": 11.4}])],
             "alternates": [], "discarded": [], "caption_animation": "karaoke",
             "transitions": [{"transition_id": "t1", "after_clip_id": "a", "style": "crossfade", "duration": 0.6}]}

    def pixel(path, at):
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", path, "-frames:v", "1", "-vf",
                              "scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True,
                             check=True).stdout
        return list(raw[:3])
    plan = build_render_plan(draft_from_dict(draft), {"src-1": str(src)})
    rendered = render_preview(plan, str(work / "cross.mp4"), width=360, height=640, fps=30)
    out["crossfade"] = {"before": pixel(rendered, 1.0), "at_cut": pixel(rendered, 2.0), "after": pixel(rendered, 3.0)}
    out["kit_font_family"] = check_font_file(str(FONTS_DIR / "Anton-Regular.ttf"))
    frozen = freeze_video(str(src), 1.0, 1.5, str(work / "freeze.mp4"))
    backwards = reverse_video(str(src), 2.0, 4.0, str(work / "rev.mp4"))
    out["freeze_first_pixel"] = pixel(frozen, 0.5)
    out["reverse_start_end"] = [pixel(backwards, 0.0), pixel(backwards, 1.9)]

    # 3) a written request through the catalogue, with the new tools
    call, used = claude_call()
    answer = advanced_edit.handle_request("congela la imagen 2 segundos cuando digo 29, subtítulos tipo karaoke, "
                                          "un fundido cruzado entre la segunda y la tercera parte y el color un poco "
                                          "más cálido", draft, call, validate=draft_from_dict)
    out["request"] = {"done": answer["done"], "not_done": answer["not_done"], "cannot": answer["cannot"],
                      "question": answer["question"],
                      "pending_media": [p["kind"] for p in answer["draft"].get("_pending_media", [])]}
    out["usage"] = {"request": used}

    # 4) Auto-anuncio (7 Dec): the 8 new cards drawn by the image's Chromium, then one real storyboard from Claude
    for template, fields in (("strike_list", {"items": ["Rutinas de 10 pasos", "Mascarillas"], "answer": "Esta crema"}),
                             ("big_word", {"text": "¿SABES QUÉ ES LO MEJOR?"}), ("social_proof", {"to": 10000}),
                             ("affiliate_cta", {"price": "$29", "text": "Toca la canasta naranja"}),
                             ("problem_solution", {"before": "Piel seca", "after": "Hidratada"}),
                             ("benefits", {"items": ["Hidrata", "Sin grasa"]}), ("steps", {"items": ["Limpia", "Aplica"]}),
                             ("hook_question", {"text": "¿Piel seca aunque te pongas crema?"})):
        spec = mg.spec_from_dict({"template": template, "fields": fields})
        frames = mg.draw_frames(spec)
        out[f"card_{template}"] = mg.review(frames, spec) or "ok"
    from cutsell_worker import auto_ad
    ad_call, ad_used = claude_call()
    ad = auto_ad.make_ad(draft, ad_call, product={"name": "Crema", "price": "$29", "benefit": "Hidrata"},
                         validate=draft_from_dict)
    out["auto_ad"] = {"cards": [c["card"] for c in ad["cards"]], "dropped": ad["dropped"], "not_done": ad["not_done"],
                      "progress_bar": ad["draft"].get("progress_bar"),
                      "graphics": [p["spec"]["template"] for p in ad["draft"].get("_pending_graphics", [])]}
    out["usage"]["auto_ad"] = ad_used
    return out


@app.local_entrypoint()
def main():
    print("MATCH_LIVE_CHECK " + json.dumps(check.remote(), ensure_ascii=False))
