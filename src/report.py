import argparse
from pathlib import Path


def read_json(path):
    if not path:
        return "{}"
    try:
        return Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return "{}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", required=True)
    p.add_argument("--eval", dest="eval_", required=True)
    p.add_argument("--update", dest="update_", default=None)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    html = f"""<html><body>
<h1>Model Report</h1>
<h2>metrics.json (initial training)</h2><pre>{read_json(args.metrics)}</pre>
<h2>eval.json (holdout evaluation)</h2><pre>{read_json(args.eval_)}</pre>
<h2>update_comparison.json (runtime update on new data)</h2><pre>{read_json(args.update_)}</pre>
</body></html>"""

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(html, encoding="utf-8")
    print("Report written to", args.out)


if __name__ == "__main__":
    main()
