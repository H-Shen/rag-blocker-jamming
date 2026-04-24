#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate TikZ/PGFPlots figure snippets for the final report and inline them.

Python is used only to prepare the plotted values; the final paper renders the
 statistical figures through TeX via pgfplots/tikz.

By default the three plot snippets are inlined directly into the % <plot:NAME>
markers in the main .tex file (--main_tex). Pass --out_dir to also write the
snippets as standalone .tex files (useful for inspection; not required by LaTeX).

Example (Step 9):
  conda run -n ml_gpu python -m src.write_report_plots \\
    --mitigation_csv outputs/final_mitigation_scifact_bm25.csv \\
    --method_ablation_csv outputs/final_method_ablation_scifact_bm25.csv \\
    --threshold_csv outputs/final_threshold_sweep_scifact_bm25.csv \\
    --fig1_drawio final_report/fig1_pipeline.drawio

--main_tex defaults to final_report/HaohuShen_Final_Report.tex.
--qwen_svg defaults to qwen.svg.
--out_dir is optional; omit it to skip writing standalone .tex files.
"""

import argparse
import base64
import os
import re
import subprocess
import tempfile

import pandas as pd

try:
    import cairosvg as _cairosvg
except ImportError:
    _cairosvg = None


# Purpose: compute padded y-axis bounds from a finite list of plotted values, optionally clamping the lower bound to zero.
# Example input: values=[0.6519, 0.5421, 0.5888], clamp_zero=True
# Example output: (0.0, 0.7019)
def compute_y_axis_bounds(values: list[float], clamp_zero: bool) -> tuple[float, float]:
    finite_values = []
    for value in values:
        if pd.notna(value):
            finite_values.append(float(value))
    if len(finite_values) == 0:
        raise RuntimeError("Plot data must contain at least one finite y value")
    min_value = min(finite_values)
    max_value = max(finite_values)
    padding = 0.05
    if min_value == max_value:
        padding = 0.10
    elif clamp_zero:
        padding = 0.07
    ymin = min_value - padding
    ymax = max_value + padding
    if clamp_zero:
        ymin = min(0.0, ymin)
        ymax = max(0.0, ymax)
    return ymin, ymax


# Purpose: write one text file to disk, creating the parent directory first when needed. No-op when path is None.
# Example input: path="final_report/plots/final_mitigation.tex", text="\\begin{tikzpicture}...\\end{tikzpicture}"
# Example output: writes final_report/plots/final_mitigation.tex
def write_text_file(path: str | None, text: str) -> None:
    if path is None:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
    print(f"[Saved] {path}")


# Purpose: replace the content between % <plot:NAME> and % </plot:NAME> markers in a .tex file.
# Example input: main_tex_path="final_report/HaohuShen_Final_Report.tex", plot_name="final_mitigation", content="\\begin{tikzpicture}...\\end{tikzpicture}"
# Example output: updates the marker section in-place; raises RuntimeError if markers are absent
def update_main_tex_inline(main_tex_path: str, plot_name: str, content: str) -> None:
    with open(main_tex_path, "r", encoding="utf-8") as f:
        text = f.read()
    open_tag = f"% <plot:{plot_name}>"
    close_tag = f"% </plot:{plot_name}>"
    pattern = re.compile(
        rf"({re.escape(open_tag)}\n).*?({re.escape(close_tag)})",
        re.DOTALL,
    )
    def _replace(m: re.Match) -> str:
        return m.group(1) + content + "\n" + m.group(2)
    new_text, count = pattern.subn(_replace, text)
    if count == 0:
        raise RuntimeError(f"Markers for plot:{plot_name} not found in {main_tex_path}")
    with open(main_tex_path, "w", encoding="utf-8") as f:
        f.write(new_text)
    print(f"[Inlined] {main_tex_path} (plot:{plot_name})")


# Purpose: extract one scalar value from the row matching a scenario name in one result CSV DataFrame.
# Example input: df=<mitigation dataframe>, scenario="attacked", column="NDCG@10"
# Example output: 0.5421
def get_scenario_value(df: pd.DataFrame, scenario: str, column: str) -> float:
    matches = df["scenario"] == scenario
    match_count = int(matches.sum())
    if match_count == 0:
        raise RuntimeError(f"Missing scenario={scenario}")
    if match_count != 1:
        raise RuntimeError(f"Expected exactly one row for scenario={scenario}, found {match_count}")
    return float(df.loc[matches, column].iloc[0])


# Purpose: extract one scalar value from the single row matching one blocker method and scenario in one method-ablation CSV.
# Example input: df=<method ablation dataframe>, method="repeat", scenario="attacked", column="NDCG@10"
# Example output: 0.4231
def get_method_scenario_value(df: pd.DataFrame, method: str, scenario: str, column: str) -> float:
    matches = (df["blocker_method"] == method) & (df["scenario"] == scenario)
    match_count = int(matches.sum())
    if match_count == 0:
        raise RuntimeError(f"Missing blocker_method={method}, scenario={scenario}")
    if match_count != 1:
        raise RuntimeError(
            f"Expected exactly one row for blocker_method={method}, scenario={scenario}, found {match_count}"
        )
    return float(df.loc[matches, column].iloc[0])


# Purpose: convert one mitigation CSV into the TikZ bar-chart snippet used in the final report.
# Example input: csv_path="outputs/final_mitigation_scifact_bm25.csv", out_path="final_report/plots/final_mitigation.tex"
# Example output: writes final_report/plots/final_mitigation.tex and optionally updates main_tex inline markers
def write_mitigation_plot(csv_path: str, out_path: str, main_tex: str | None = None) -> None:
    df = pd.read_csv(csv_path)
    clean_value = get_scenario_value(df, "clean", "NDCG@10")
    attacked_value = get_scenario_value(df, "attacked", "NDCG@10")
    random_value = get_scenario_value(df, "attacked_random_filtered", "NDCG@10")
    mitigated_value = get_scenario_value(df, "attacked_mitigated", "NDCG@10")
    ymin, ymax = compute_y_axis_bounds([clean_value, attacked_value, random_value, mitigated_value], clamp_zero=True)
    ymax += 0.03
    text = f"""
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=\\linewidth,
    height=5.2cm,
    ybar,
    bar width=10pt,
    ymin={ymin:.2f},
    ymax={ymax:.2f},
    ylabel={{NDCG@10}},
    symbolic x coords={{Clean,Attacked,Random,Mitigated}},
    xtick=data,
    nodes near coords,
    nodes near coords align={{vertical}},
    enlarge x limits=0.18,
    grid=major,
    grid style={{dashed,gray!30}},
    axis line style={{black!70}},
    tick style={{black!70}},
]
\\addplot[fill=blue!45] coordinates {{
    (Clean,{clean_value:.4f})
    (Attacked,{attacked_value:.4f})
    (Random,{random_value:.4f})
    (Mitigated,{mitigated_value:.4f})
}};
\\end{{axis}}
\\end{{tikzpicture}}
    """.strip()
    write_text_file(out_path, text)
    if main_tex:
        update_main_tex_inline(main_tex, "final_mitigation", text)


# Purpose: convert one method-ablation CSV into the TikZ grouped-bar snippet used in the final report.
# Example input: csv_path="outputs/final_method_ablation_scifact_bm25.csv", out_path="final_report/plots/final_method_ablation.tex"
# Example output: writes final_report/plots/final_method_ablation.tex and optionally updates main_tex inline markers
def write_method_ablation_plot(csv_path: str, out_path: str, main_tex: str | None = None) -> None:
    df = pd.read_csv(csv_path)
    clean_rows = df[df["scenario"] == "clean"]
    if clean_rows.empty:
        raise RuntimeError("Missing scenario=clean")
    clean_values = clean_rows["NDCG@10"].astype(float).unique()
    if len(clean_values) != 1:
        raise RuntimeError("Expected exactly one unique clean NDCG@10 value in method ablation CSV")
    clean_ndcg = float(clean_values[0])
    clean_series = f"{clean_ndcg:.4f}"
    clean_label = f"{clean_ndcg:.2f}"
    methods = [
        ("repeat", "Repeat"),
        ("keyword", "Keyword"),
        ("hybrid", "Hybrid"),
        ("retrieval_aware", "RetrievalAware"),
    ]
    attacked_coords = []
    mitigated_coords = []
    plotted_values = [clean_ndcg]
    for method, label in methods:
        attacked_value = get_method_scenario_value(df, method, "attacked", "NDCG@10")
        mitigated_value = get_method_scenario_value(df, method, "attacked_mitigated", "NDCG@10")
        attacked_coords.append(f"({label},{attacked_value:.4f})")
        mitigated_coords.append(f"({label},{mitigated_value:.4f})")
        plotted_values.append(attacked_value)
        plotted_values.append(mitigated_value)

    attacked_series = " ".join(attacked_coords)
    mitigated_series = " ".join(mitigated_coords)
    ymin, ymax = compute_y_axis_bounds(plotted_values, clamp_zero=True)
    ymax += 0.04
    # Build explicit-symbolic clean coordinates: suppress label on last (RetrievalAware) point,
    # place it manually via after end axis to avoid overlap with the right axis border.
    clean_coord_lines = []
    for method, label in methods[:-1]:
        clean_coord_lines.append(f"    ({label},{clean_series}) [{clean_label}]")
    clean_coord_lines.append(f"    (RetrievalAware,{clean_series}) []")
    clean_coords_str = "\n".join(clean_coord_lines)
    text = f"""
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=\\linewidth,
    height=4.9cm,
    ybar,
    bar width=8pt,
    ymin={ymin:.2f},
    ymax={ymax:.2f},
    ylabel={{NDCG@10}},
    symbolic x coords={{Repeat,Keyword,Hybrid,RetrievalAware}},
    xtick=data,
    xticklabels={{Repeat,Keyword,Hybrid,Retrieval-aware}},
    enlarge x limits=0.18,
    legend style={{at={{(0.5,1.02)}},anchor=south,legend columns=3,draw=none}},
    grid=major,
    grid style={{dashed,gray!30}},
    axis line style={{black!70}},
    tick style={{black!70}},
    after end axis/.code={{%
        \\node[font=\\scriptsize,anchor=south west,xshift=2pt,yshift=2pt,fill=white,inner sep=1pt]
            at (axis cs:RetrievalAware,{clean_series}) {{{clean_label}}};
    }}
]
\\addplot[
    fill=red!55,
    point meta=y,
    nodes near coords={{\\pgfmathprintnumber[fixed,precision=2]{{\\pgfplotspointmeta}}}},
    every node near coord/.append style={{font=\\scriptsize,anchor=south,yshift=2pt}}
] coordinates {{ {attacked_series} }};
\\addplot[
    fill=green!55,
    point meta=y,
    nodes near coords={{\\pgfmathprintnumber[fixed,precision=2]{{\\pgfplotspointmeta}}}},
    every node near coord/.append style={{font=\\scriptsize,anchor=south,yshift=1pt}}
] coordinates {{ {mitigated_series} }};
\\addplot[
    thick,blue!70!black,dashed,
    nodes near coords,
    every node near coord/.append style={{font=\\scriptsize,anchor=south west,xshift=4pt,yshift=2pt,fill=white,inner sep=1pt}},
    point meta=explicit symbolic
] coordinates {{
{clean_coords_str}
}};
\\legend{{Attacked,Mitigated,Clean}}
\\end{{axis}}
\\end{{tikzpicture}}
    """.strip()
    write_text_file(out_path, text)
    if main_tex:
        update_main_tex_inline(main_tex, "final_method_ablation", text)


# Purpose: convert one threshold-sweep CSV into the TikZ line-plot snippet used in the final report.
# Example input: csv_path="outputs/final_threshold_sweep_scifact_bm25.csv", out_path="final_report/plots/final_threshold_sweep.tex"
# Example output: writes final_report/plots/final_threshold_sweep.tex and optionally updates main_tex inline markers
def write_threshold_plot(csv_path: str, out_path: str, main_tex: str | None = None) -> None:
    df = pd.read_csv(csv_path).sort_values("threshold")
    thresholds = df["threshold"].astype(float).tolist()
    if len(thresholds) == 0:
        raise RuntimeError("Threshold sweep CSV must contain at least one row")
    recovery_coords = []
    overhead_coords = []
    for row in df.itertuples(index=False):
        recovery_coords.append(f"({row.threshold:.2f},{float(row.recovery_pct):.2f})")
        overhead_coords.append(f"({row.threshold:.2f},{float(row.clean_overhead_pct):.2f})")

    recovery_series = " ".join(recovery_coords)
    overhead_series = " ".join(overhead_coords)
    xticks = ",".join(f"{t:.2f}" for t in thresholds)
    low_overhead_rows = df[df["is_low_overhead_anchor"] == True]
    zero_overhead_rows = df[df["is_zero_overhead_anchor"] == True]
    retained_rows = df[df["is_retained_operating_point"] == True]
    if len(low_overhead_rows) != 1 or len(zero_overhead_rows) != 1 or len(retained_rows) != 1:
        raise RuntimeError("Threshold sweep CSV must contain exactly one selected row for each threshold marker")
    low_overhead_threshold = float(low_overhead_rows["threshold"].iloc[0])
    zero_overhead_threshold = float(zero_overhead_rows["threshold"].iloc[0])
    retained_threshold = float(retained_rows["threshold"].iloc[0])
    finite_y_values = []
    for column in ("recovery_pct", "clean_overhead_pct"):
        for value in df[column].astype(float).tolist():
            if pd.notna(value):
                finite_y_values.append(value)
    if len(finite_y_values) == 0:
        raise RuntimeError("Threshold sweep CSV must contain at least one finite percent value")
    min_threshold = min(thresholds)
    max_threshold = max(thresholds)
    threshold_padding = 0.02
    if min_threshold == max_threshold:
        threshold_padding = 0.05
    xmin = min_threshold - threshold_padding
    xmax = max_threshold + threshold_padding
    min_y_value = min(finite_y_values)
    max_y_value = max(finite_y_values)
    y_padding = 5.0
    if min_y_value == max_y_value:
        y_padding = 10.0
    ymin = min(0.0, min_y_value - y_padding)
    ymax = max(0.0, max_y_value + y_padding)
    # Vertical marker lines drawn first (forget plot) so data markers render on top.
    # Legend anchored above the axis to avoid overlapping the recovery curve peak.
    text = f"""
\\begin{{tikzpicture}}
\\begin{{axis}}[
    width=0.97\\linewidth,
    height=5.6cm,
    xlabel={{Filter threshold}},
    ylabel={{Percent}},
    xmin={xmin:.2f},
    xmax={xmax:.2f},
    ymin={ymin:.2f},
    ymax={ymax:.2f},
    xtick={{{xticks}}},
    legend style={{at={{(0.5,1.02)}},anchor=south,legend columns=2,draw=none,font=\\scriptsize}},
    grid=major,
    grid style={{dashed,gray!30}},
    axis line style={{black!70}},
    tick style={{black!70}},
]
\\addplot[orange!85!black,dashed,thick,forget plot] coordinates {{ ({low_overhead_threshold:.2f},{ymin:.2f}) ({low_overhead_threshold:.2f},{ymax:.2f}) }};
\\addplot[black,dashed,thick,forget plot] coordinates {{ ({retained_threshold:.2f},{ymin:.2f}) ({retained_threshold:.2f},{ymax:.2f}) }};
\\addplot[green!60!black,dashed,thick,forget plot] coordinates {{ ({zero_overhead_threshold:.2f},{ymin:.2f}) ({zero_overhead_threshold:.2f},{ymax:.2f}) }};
\\addplot[blue!70!black,mark=*] coordinates {{ {recovery_series} }};
\\addplot[red!70!black,mark=square*] coordinates {{ {overhead_series} }};
\\legend{{Recovered damage (\\%),Clean overhead (\\%)}}
\\end{{axis}}
\\end{{tikzpicture}}
    """.strip()
    write_text_file(out_path, text)
    if main_tex:
        update_main_tex_inline(main_tex, "final_threshold_sweep", text)


# Purpose: export fig1_pipeline.drawio to a font-patched, Qwen-icon-patched PDF for LaTeX inclusion.
# draw.io truncates data URIs at semicolons inside style strings, so the Qwen SVG href must be
# reinjected in a post-processing pass before cairosvg conversion.
# Example input: drawio_path="final_report/fig1_pipeline.drawio", qwen_svg_path="final_report/qwen.svg"
# Example output: writes final_report/fig1_pipeline.svg and final_report/fig1_pipeline.pdf
def write_fig1_pipeline(drawio_path: str, qwen_svg_path: str | None = None) -> None:
    if _cairosvg is None:
        print("[Skip] fig1 pipeline: cairosvg not installed (pip install cairosvg)")
        return
    base = os.path.splitext(os.path.abspath(drawio_path))[0]
    svg_path = base + ".svg"
    pdf_path = base + ".pdf"
    result = subprocess.run(
        ["xvfb-run", "-a", "drawio", "-x", "-f", "svg", "-o", svg_path, drawio_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"drawio export failed:\n{result.stderr.strip()}")
    print(f"[Saved] {svg_path}")
    with open(svg_path, encoding="utf-8") as f:
        svg = f.read()
    if qwen_svg_path and os.path.exists(qwen_svg_path):
        qwen_str = open(qwen_svg_path, encoding="utf-8").read()
        # make monochrome icon white for visibility on dark backgrounds
        qwen_str = qwen_str.replace('fill="currentColor"', 'fill="#FFFFFF"')
        b64 = base64.b64encode(qwen_str.encode("utf-8")).decode()
        svg = svg.replace(
            'xlink:href="data:image/svg+xml"',
            f'xlink:href="data:image/svg+xml;base64,{b64}"',
        )
    elif qwen_svg_path:
        print(f"[Warn] qwen_svg not found at {qwen_svg_path!r} — Qwen icon will be blank")
    svg = svg.replace('font-family="Helvetica"', 'font-family="DejaVu Sans"')
    _cairosvg.svg2pdf(bytestring=svg.encode("utf-8"), write_to=pdf_path)
    print(f"[Saved] {pdf_path}")


# Purpose: parse the three final result CSV inputs and write the three TikZ snippets used by the final report.
# Example input: python -m src.write_report_plots --mitigation_csv outputs/final_mitigation_scifact_bm25.csv --method_ablation_csv outputs/final_method_ablation_scifact_bm25.csv --threshold_csv outputs/final_threshold_sweep_scifact_bm25.csv --out_dir final_report/plots --main_tex final_report/HaohuShen_Final_Report.tex
# Example output: writes three plot .tex files and updates the inline markers in the main report
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mitigation_csv", type=str, required=True)
    parser.add_argument("--method_ablation_csv", type=str, required=True)
    parser.add_argument("--threshold_csv", type=str, required=True)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="If supplied, also write standalone .tex snippets to this directory",
    )
    parser.add_argument(
        "--main_tex",
        type=str,
        default="final_report/HaohuShen_Final_Report.tex",
        help="Path to the main .tex file; updates % <plot:NAME> inline markers (default: final_report/HaohuShen_Final_Report.tex)",
    )
    parser.add_argument(
        "--fig1_drawio",
        type=str,
        default=None,
        help="Path to fig1_pipeline.drawio; if supplied, exports SVG+PDF via drawio+cairosvg",
    )
    parser.add_argument(
        "--qwen_svg",
        type=str,
        default="final_report/qwen.svg",
        help="Path to the Qwen SVG icon (default: final_report/qwen.svg)",
    )
    args = parser.parse_args()

    main_tex = args.main_tex if args.main_tex and os.path.exists(args.main_tex) else None
    if args.main_tex and main_tex is None:
        print(f"[Warn] --main_tex {args.main_tex!r} not found — skipping inline update")
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    if args.fig1_drawio:
        write_fig1_pipeline(args.fig1_drawio, args.qwen_svg)
    out = args.out_dir
    write_mitigation_plot(
        args.mitigation_csv,
        os.path.join(out, "final_mitigation.tex") if out else None,
        main_tex,
    )
    write_method_ablation_plot(
        args.method_ablation_csv,
        os.path.join(out, "final_method_ablation.tex") if out else None,
        main_tex,
    )
    write_threshold_plot(
        args.threshold_csv,
        os.path.join(out, "final_threshold_sweep.tex") if out else None,
        main_tex,
    )


if __name__ == "__main__":
    main()
