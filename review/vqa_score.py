#!/usr/bin/env python
"""Score review/vqa_eval/<model>.jsonl against vqa_sample.jsonl.

Metrics (reference lists are known to be incomplete, so recall is the headline for select-all questions):
  Q1  image type            accuracy
  Q2  landforms             mean recall, mean F1 (select all that apply)
  Q3  rock/sediment         mean recall, mean F1
  Q4a process, labelled     mean recall, mean F1 over the 23 questions with a process label
  Q4b process, no label     share of the 77 fallback questions answered with exactly "cannot be determined"
  Q5  water evidence        mean recall, mean F1
  Q6  quote question        token F1 against the NASA quote, and an LLM-judge score (1 / 0.5 / 0)
95% intervals are percentile bootstraps over questions (2,000 resamples, seed 0).

  .venv/bin/python review/vqa_score.py            tables from existing results (Q6 judge only if cached)
  .venv/bin/python review/vqa_score.py --judge    also run the Q6 judge (claude-fable-5-2, text only)
"""
import argparse, collections, json, os, pathlib, random, re, string, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "review"))
from vqa_eval import BENCH, OUT, MODELS  # noqa: E402

FALLBACK = "cannot be determined from the image"
JUDGE_MODEL = "claude-fable-5-2"         # user's choice 2026-12-22; note it is also an evaluated model
JUDGE_SYSTEM = ("You grade answers to questions about Mars images. You see the question, a reference answer quoted from "
                "NASA's caption, and a candidate answer written without the caption. Grade only whether the candidate "
                "states the same key fact as the reference. Extra correct detail is fine. 'correct': same key fact. "
                "'partial': related and not wrong, but misses or blurs the key fact. 'incorrect': a different or wrong claim, "
                "or no answer.")


def norm_tokens(s):
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return "".join(ch if ch not in string.punctuation + "“”‘’—–" else " " for ch in s).split()


def token_f1(pred, ref):
    p, r = norm_tokens(pred), norm_tokens(ref)
    common = sum((collections.Counter(p) & collections.Counter(r)).values())
    if not common: return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)


def set_scores(pred, ref):
    pred, ref = set(pred or []), set(ref)
    tp = len(pred & ref); rec = tp / len(ref); prec = tp / len(pred) if pred else 0.0
    return rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def boot(vals, n=2000):
    if not vals: return None
    rng = random.Random(0); m = sum(vals) / len(vals)
    means = sorted(sum(rng.choices(vals, k=len(vals))) / len(vals) for _ in range(n))
    return {"mean": m, "lo": means[int(0.025 * n)], "hi": means[int(0.975 * n) - 1], "n": len(vals)}


def judge(model_name, items):
    """items: [(id, question, reference, candidate)] -> {id: score}; cached in vqa_eval/judge_<model>.jsonl"""
    import anthropic, threading
    from concurrent.futures import ThreadPoolExecutor
    from dotenv import load_dotenv; load_dotenv(ROOT / ".env")
    path = OUT / f"judge_{model_name}.jsonl"
    cache = {j["id"]: j for j in map(json.loads, open(path))} if path.exists() else {}
    client = anthropic.Anthropic(api_key=os.environ["CLAUDE_API_KEY"], timeout=120)
    schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]}},
              "required": ["verdict"], "additionalProperties": False}
    lock = threading.Lock(); f = open(path, "a")

    def one(item):
        qid, q, ref, cand = item
        c = cache.get(qid)
        if c and c["candidate"] == cand and c.get("judge") == JUDGE_MODEL: return
        if not cand.strip(): rec = {"id": qid, "candidate": cand, "verdict": "incorrect", "judge": JUDGE_MODEL}   # no answer: no call
        else:
            r = client.messages.create(
                model=JUDGE_MODEL, max_tokens=4000, system=JUDGE_SYSTEM,
                messages=[{"role": "user", "content": f"Question: {q}\nReference answer: {ref}\nCandidate answer: {cand}"}],
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}})
            v = json.loads(next(b.text for b in r.content if b.type == "text"))["verdict"] if r.stop_reason != "refusal" else "incorrect"
            rec = {"id": qid, "candidate": cand, "verdict": v, "judge": JUDGE_MODEL}
        with lock: cache[qid] = rec; f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()

    with ThreadPoolExecutor(4) as ex: list(ex.map(one, items))
    f.close()
    return {k: {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}[v["verdict"]] for k, v in cache.items()}


def score_model(name, refs, run_judge):
    path = OUT / f"{name}.jsonl"
    if not path.exists(): return None
    preds = {j["id"]: j for j in map(json.loads, open(path))}
    v = collections.defaultdict(list); usage = collections.Counter(); secs = []
    q6 = []
    for qid, ref in refs.items():
        p = preds.get(qid); q = qid.rsplit("-", 1)[1]
        pred = p["pred"] if p else None                      # a missing prediction scores zero
        if p: usage["in"] += p["usage"]["in"] or 0; usage["out"] += p["usage"]["out"] or 0; secs.append(p["seconds"])
        if q == "q1": v["q1_acc"].append(float(pred == ref["answer"]))
        elif q == "q6":
            v["q6_f1"].append(token_f1(pred or "", ref["answer"])); q6.append((qid, ref["question"], ref["answer"], pred or ""))
        elif q == "q4" and ref["answer_status"].startswith("fallback"):
            v["q4b_abstain"].append(float(pred == [FALLBACK]))
        else:
            key = "q4a" if q == "q4" else q
            rec, f1 = set_scores(pred, ref["correct_choices"]); v[key + "_recall"].append(rec); v[key + "_f1"].append(f1)
            v[key + "_npred"].append(float(len(pred or [])))
            if q == "q4": v["q4a_abstain"].append(float(FALLBACK in (pred or [])))
    jpath = OUT / f"judge_{name}.jsonl"
    if run_judge or jpath.exists():
        js = judge(name, q6) if run_judge else {j["id"]: {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}[j["verdict"]] for j in map(json.loads, open(jpath))}
        v["q6_judge"] = [js.get(qid, 0.0) for qid, *_ in q6]
    out = {k: boot(x) for k, x in v.items()}
    out["_answered"] = len(preds); out["_tokens"] = dict(usage); out["_sec_median"] = sorted(secs)[len(secs) // 2] if secs else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", action="store_true"); a = ap.parse_args()
    refs = {r["id"]: r for r in map(json.loads, open(BENCH / "vqa_sample.jsonl"))}
    scores = {m: s for m in MODELS if (s := score_model(m, refs, a.judge))}
    (OUT / "scores.json").write_text(json.dumps(scores, indent=1))
    cols = [("q1_acc", "Q1 acc"), ("q2_recall", "Q2 rec"), ("q2_f1", "Q2 F1"), ("q3_recall", "Q3 rec"), ("q3_f1", "Q3 F1"),
            ("q4a_recall", "Q4a rec"), ("q4a_f1", "Q4a F1"), ("q4b_abstain", "Q4b abst"), ("q5_recall", "Q5 rec"),
            ("q6_f1", "Q6 tokF1"), ("q6_judge", "Q6 judge")]
    print("| model | n | " + " | ".join(c for _, c in cols) + " |\n|---|---|" + "---|" * len(cols))
    for m, s in scores.items():
        cell = lambda k: f"{100*s[k]['mean']:.1f}" if s.get(k) else "-"
        print(f"| {m} | {s['_answered']} | " + " | ".join(cell(k) for k, _ in cols) + " |")
    print("\nn per column:", {c: next(iter(scores.values()))[k]["n"] for k, c in cols if next(iter(scores.values())).get(k)})
    print("picks per question (mean):", {m: {q: round(s[q + '_npred']['mean'], 1) for q in ('q2', 'q3', 'q4a', 'q5')} for m, s in scores.items()})
    print("tokens:", {m: s["_tokens"] for m, s in scores.items()}, "\nmedian s/call:", {m: s["_sec_median"] for m, s in scores.items()})


if __name__ == "__main__":
    main()
