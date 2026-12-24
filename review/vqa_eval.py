#!/usr/bin/env python
"""Zero-shot baseline on the 100-image Mars VQA sample: one call per question, image + question only (no caption).

  .venv/bin/python review/vqa_eval.py --probe            one question per model (access check)
  .venv/bin/python review/vqa_eval.py                    all models, all 365 questions (resumable)
  .venv/bin/python review/vqa_eval.py --models gpt-5.5   a subset

Results: review/vqa_eval/<model>.jsonl, one row per question {id, pred, error, usage, seconds}.
Keys come from .env: CLAUDE_API_KEY (Fable), FOUNDRY_ENDPOINT + FOUNDRY_API_KEY (Opus, Haiku, GPT-5), GEMINI_API_KEY.
No refusal fallback is configured for the Claude models on purpose: a benchmark must score the named model.
"""
import argparse, base64, io, json, os, pathlib, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCH = ROOT.parent                                  # vqa_sample.jsonl, vqa_sample_choices.json, sample_media/
OUT = ROOT / "review" / "vqa_eval"
load_dotenv(ROOT / ".env")
Image.MAX_IMAGE_PIXELS = None
MAX_PX = 1024                                        # same downscale as the labelling pipeline
WORKERS = 4

MODELS = {  # name used in tables -> (provider, API model id)
    "claude-fable-5-2": ("anthropic", "claude-fable-5-2"),
    "claude-opus-5-5":  ("foundry", "mono6-de00030634-claude-opus-5-5"),
    "claude-sonnet-5-5": ("anthropic", "claude-sonnet-5-5"),          # also the model that labelled the dataset
    "claude-haiku-5-5": ("foundry", "mono6-de00030634-claude-haiku-5-5"),
    "gpt-5":            ("foundry_openai", "mono6-de00030634-gpt-5"),   # the direct OPENAI_API key has no credit (2026-12-22)
    "gemini-4-hydrogen": ("gemini", "gemini-4-hydrogen"),            # lab key is on the free tier: 20 requests/day (2026-12-22)
    "gemini-3.8-flash": ("gemini", "gemini-3.8-flash"),
}
SYSTEM = ("You are a planetary geologist looking at one image from a Mars mission. Answer the question from what "
          "the image shows. No caption or metadata is available.")
TYPES = json.load(open(BENCH / "vqa_sample_choices.json"))["q1"]     # image type -> definition


def prompt_and_schema(row):
    q, t, ch = row["question"], row["question_type"], row["choices"]
    if t == "single_choice":
        opts = "\n".join(f"- {c}: {TYPES[c]}" for c in ch)
        return (f"{q}\nChoose exactly one option.\n{opts}",
                {"type": "object", "properties": {"answer": {"type": "string", "enum": ch}},
                 "required": ["answer"], "additionalProperties": False})
    if t == "multi_select":
        return (f"{q}\nSelect every option that applies; select only what the image supports.\nOptions: " + "; ".join(ch),
                {"type": "object", "properties": {"answers": {"type": "array", "items": {"type": "string", "enum": ch}}},
                 "required": ["answers"], "additionalProperties": False})
    return (f"{q}\nAnswer in one or two sentences.",
            {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
             "additionalProperties": False})


_img = {}
def image_b64(rel):
    if rel not in _img:
        im = Image.open(BENCH / rel); im.thumbnail((MAX_PX, MAX_PX)); buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=85); _img[rel] = base64.standard_b64encode(buf.getvalue()).decode()
    return _img[rel]


_clients, _lock = {}, threading.Lock()
def client(provider):
    with _lock:
        if provider not in _clients:
            if provider == "anthropic":
                import anthropic; _clients[provider] = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=90)
            elif provider == "foundry":
                from anthropic import AnthropicFoundry
                _clients[provider] = AnthropicFoundry(api_key=os.environ["FOUNDRY_API_KEY"], base_url=os.environ["FOUNDRY_ENDPOINT"], timeout=90)
            elif provider == "openai":
                from openai import OpenAI; _clients[provider] = OpenAI(api_key=os.environ["OPENAI_API"], timeout=90)
            elif provider == "foundry_openai":
                from openai import OpenAI
                _clients[provider] = OpenAI(api_key=os.environ["FOUNDRY_API_KEY"], timeout=90,
                                            base_url=os.environ["FOUNDRY_ENDPOINT"].replace("/anthropic", "") + "/openai/v1")
            else:
                from google import genai; from google.genai import types
                _clients[provider] = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=90_000))
        return _clients[provider]


def ask(provider, model, row):
    """-> (parsed JSON answer, usage dict). Raises on API errors and refusals."""
    text, schema = prompt_and_schema(row); b64 = image_b64(row["image"]); c = client(provider)
    if provider in ("anthropic", "foundry"):
        r = c.messages.create(
            model=model, max_tokens=4000, system=SYSTEM,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": text}]}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
        if r.stop_reason == "refusal":
            raise RuntimeError(f"refusal: {getattr(r.stop_details, 'category', None)}")
        out = json.loads(next(b.text for b in r.content if b.type == "text"))
        return out, {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    if provider in ("openai", "foundry_openai"):
        r = c.responses.create(
            model=model, instructions=SYSTEM, reasoning={"effort": "low"},
            input=[{"role": "user", "content": [
                {"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"},
                {"type": "input_text", "text": text}]}],
            text={"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True}})
        return json.loads(r.output_text), {"in": r.usage.input_tokens, "out": r.usage.output_tokens}
    from google.genai import types
    r = c.models.generate_content(
        model=model, contents=[types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/jpeg"), text],
        config=types.GenerateContentConfig(system_instruction=SYSTEM, response_mime_type="application/json",
                                           response_json_schema=schema))
    u = r.usage_metadata
    return json.loads(r.text), {"in": u.prompt_token_count, "out": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)}


def run_model(name, rows):
    provider, model = MODELS[name]; OUT.mkdir(parents=True, exist_ok=True); path = OUT / f"{name}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    if not todo: print(f"{name}: complete ({len(done)})"); return
    wl = threading.Lock(); f = open(path, "a"); n = [0, 0]

    def one(row):
        t0 = time.time(); rec = {"id": row["id"], "pred": None, "error": None}
        for attempt in range(6):
            try:
                out, usage = ask(provider, model, row)
                rec.update(pred=out.get("answers", out.get("answer")), usage=usage, error=None); break
            except Exception as e:                     # recorded per item; rerun to retry failed ones
                rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                if "refusal" in rec["error"] or "RESOURCE_EXHAUSTED" in rec["error"] or attempt == 5: break
                time.sleep(10 * (attempt + 1))
        rec["seconds"] = round(time.time() - t0, 1)
        with wl:
            if rec["error"] is None: f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            n[0] += 1; n[1] += rec["error"] is not None
            if n[0] % 50 == 0 or rec["error"]: print(f"  {name}: {n[0]}/{len(todo)} errors {n[1]}" + (f"  last: {rec['error']}" if rec["error"] else ""), flush=True)
        return rec

    with ThreadPoolExecutor(WORKERS) as ex: recs = list(ex.map(one, todo))
    f.close()
    print(f"{name}: {sum(r['error'] is None for r in recs)}/{len(todo)} new, {sum(r['error'] is not None for r in recs)} failed (rerun to retry)")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS)); ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(BENCH / "vqa_sample.jsonl")]
    if a.probe:
        row = next(r for r in rows if r["question_type"] == "multi_select")
        for name in a.models:
            try:
                t0 = time.time(); out, usage = ask(*MODELS[name], row)
                print(f"OK  {name:18} {out} {usage} {time.time()-t0:.1f}s", flush=True)
            except Exception as e:
                print(f"ERR {name:18} {type(e).__name__}: {str(e)[:260]}", flush=True)
        return
    for name in a.models: run_model(name, rows)


if __name__ == "__main__":
    main()
