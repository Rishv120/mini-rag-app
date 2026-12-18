"""Runs the gold set against a deployed/local instance.
Usage: python eval/run_eval.py https://your-app.onrender.com
Success = answerable Qs: all `expect` strings appear in the answer or cited sources,
          unanswerable Qs: system returns no_answer. Also reports retrieval hit-rate
          (precision@k proxy: fraction of answerable Qs where an expected string is
          present in ANY returned source)."""
import json, sys, pathlib, httpx
base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://localhost:8000"
here = pathlib.Path(__file__).parent
httpx.post(f"{base}/api/ingest", json={"title": "Aurora Bikes Handbook", "text": (here/"sample_doc.md").read_text()}, timeout=120).raise_for_status()
gold = json.loads((here/"gold.json").read_text())
ok = hits = n_ans = 0
for g in gold:
    r = httpx.post(f"{base}/api/query", json={"query": g["q"]}, timeout=120).json()
    src = " ".join(s["text"] for s in r.get("sources", [])).lower()
    ans = (r.get("answer") or "").lower()
    if g["answerable"]:
        n_ans += 1
        hit = all(e.lower() in src for e in g["expect"]); hits += hit
        good = all(e.lower() in ans or e.lower() in src for e in g["expect"]) and not r["no_answer"]
    else:
        good = r["no_answer"]
    ok += good
    print(("PASS" if good else "FAIL"), "-", g["q"])
print(f"\nSuccess rate: {ok}/{len(gold)}   Retrieval hit-rate: {hits}/{n_ans}")
