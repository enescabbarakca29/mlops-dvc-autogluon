import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--metrics", required=True)
p.add_argument("--eval", dest="eval_", required=True)
p.add_argument("--out", required=True)
args = p.parse_args()

def read_json(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return "{}"

html = f"""<html><body>
<h1>Model Report</h1>
<h2>metrics.json</h2><pre>{read_json(args.metrics)}</pre>
<h2>eval.json</h2><pre>{read_json(args.eval_)}</pre>
</body></html>"""

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(html, encoding="utf-8")
print("Report written to", args.out)
