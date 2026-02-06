"""
Thin wrappers to turn pandas DataFrames into styled LaTeX tables.
"""

from pathlib import Path
import pandas as pd


def dataframe_to_latex(df: pd.DataFrame,
                       caption: str = "Results",
                       label: str = "tab:results",
                       save_path: str = "paper/tables/results.tex") -> str:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    latex = df.to_latex(index=False, float_format="%.4f",
                        caption=caption, label=label, escape=False)
    with open(save_path, "w") as fp:
        fp.write(latex)
    return save_path


if __name__ == "__main__":
    df = pd.DataFrame({"Model": ["A", "B"], "NDCG@10": [0.12, 0.15]})
    print("Saved to", dataframe_to_latex(df))
