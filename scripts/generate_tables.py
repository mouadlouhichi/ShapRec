"""
Generate simple LaTeX tables from experiment result JSON files.
"""

import argparse
import json
from pathlib import Path
import pandas as pd


def load_results(path: Path):
    with open(path) as fp:
        return json.load(fp)


def results_to_dataframe(results) -> pd.DataFrame:
    rows = []
    for model, metrics in results.items():
        row = {"model": model}
        for k, v in metrics.items():
            if isinstance(v, dict) and "mean" in v:
                row[k] = v["mean"]
            elif isinstance(v, (int, float)):
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=str, default="results",
                        nargs="?", help="Directory containing JSON result files")
    parser.add_argument("--pattern", type=str, default="*.json")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in results_dir.rglob(args.pattern):
        try:
            data = load_results(path)
        except Exception:
            continue

        # Try common nesting
        if "models" in data:
            data = data["models"]
        elif "summary" in data and isinstance(data["summary"], dict):
            data = data["summary"]

        df = results_to_dataframe(data)
        if df.empty:
            continue

        tex_path = out_dir / f"{path.stem}.tex"
        df.to_latex(tex_path, index=False, float_format="%.4f")
        print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
