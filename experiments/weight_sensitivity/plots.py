"""Dependency-free, editable scientific SVG plots using structured XML."""

from __future__ import annotations

import xml.etree.ElementTree as ET


NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)
INK = "#20252b"
MUTED = "#59636e"
GREEN = "#137b68"
RED = "#b5484e"
BLUE = "#277caf"
GRID = "#e1e5e8"


def node(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{NS}}}{tag}", {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def text(parent, x, y, value, size=13, color=INK, anchor="start", **extra):
    element = node(parent, "text", x=x, y=y, fill=color, font_size=size, text_anchor=anchor,
                   font_family="Arial, Helvetica, sans-serif", **extra)
    element.text = str(value)
    return element


def canvas(width, height, title, subtitle):
    root = ET.Element(f"{{{NS}}}svg", {"width": str(width), "height": str(height), "viewBox": f"0 0 {width} {height}"})
    label = node(root, "title")
    label.text = title
    node(root, "rect", x=0, y=0, width=width, height=height, fill="white")
    text(root, 28, 34, title, 21, font_weight="bold")
    text(root, 28, 59, subtitle, 12, MUTED)
    return root


def write(root, file):
    ET.ElementTree(root).write(file, encoding="utf-8", xml_declaration=True)


def line(root, x1, y1, x2, y2, color=GRID, width=1, **attrs):
    return node(root, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color, stroke_width=width, **attrs)


def primary_plot(summary, file):
    rows = [s for s in summary["schemes"] if s["family"] == "primary"]
    root = canvas(1140, 480, "Weight sensitivity: four predefined settings",
                  f"N={summary['n']}; fixed candidates, scores and gate pools. Whiskers: instance-bootstrap 95% intervals.")
    columns = [(270, 200, "Winner retained", 1), (570, 200, "Source-ID Jaccard", 1), (875, 190, "Size / full raw", .5)]
    for x, width, title, maximum in columns:
        text(root, x+width/2, 105, title, 14, anchor="middle", font_weight="bold")
        for fraction in (0, .25, .5, .75, 1):
            px = x+fraction*width
            line(root, px, 128, px, 365)
            text(root, px, 389, f"{fraction*maximum:.2f}", 11, MUTED, "middle")
    for index, item in enumerate(rows):
        y = 155+index*63
        text(root, 28, y+5, item["label"], 13)
        for column, (x, width, _title, maximum) in enumerate(columns):
            entry = item["summary"][("winner_changed", "source_jaccard", "size_ratio_full_raw")[column]]
            mean, (low, high) = entry["mean"], entry["ci95"]
            if column == 0:
                mean, low, high = 1-mean, 1-high, 1-low
            px = lambda value: x+width*value/maximum
            color = (GREEN, BLUE, RED)[column]
            line(root, px(low), y, px(high), y, color, 2)
            line(root, px(low), y-4, px(low), y+4, color, 2)
            line(root, px(high), y-4, px(high), y+4, color, 2)
            node(root, "circle", cx=px(mean), cy=y, r=4.5, fill=color)
            text(root, x+width+10, y+4, f"{mean:.3f}", 12, color)
    text(root, 28, 433, "Source overlap is not gold coverage. These plots do not measure final explanation quality.", 12, MUTED)
    write(root, file)


def interpolation_plot(summary, file):
    rows = [s for s in summary["schemes"] if s["family"] == "interpolation"]
    root = canvas(900, 560, "Reasoning-to-compression weight trajectory",
                  "Fixed pool; t=0: reasoning emphasis, t=1: redundancy/conciseness emphasis.")
    x0, y0, width, height = 90, 105, 750, 325
    for fraction in (0, .25, .5, .75, 1):
        y = y0+height*(1-fraction)
        line(root, x0, y, x0+width, y)
        text(root, x0-12, y+4, f"{fraction:.2f}", 12, MUTED, "end")
        x = x0+width*fraction
        line(root, x, y0, x, y0+height)
        text(root, x, y0+height+22, f"{fraction:.2f}", 12, MUTED, "middle")
    series = [("winner_changed", True, GREEN, "Winner retained"),
              ("source_jaccard", False, BLUE, "Source-ID Jaccard"),
              ("screening_order_changed", True, RED, "Refinement inputs retained")]
    for index, (metric, invert, color, label) in enumerate(series):
        points = []
        for row in rows:
            value = row["summary"][metric]["mean"]
            value = 1-value if invert else value
            points.append(f"{x0+row['fraction']*width},{y0+(1-value)*height}")
        node(root, "polyline", points=" ".join(points), stroke=color, stroke_width=2.5, fill="none")
        lx = 90+index*270
        line(root, lx, 493, lx+25, 493, color, 3)
        text(root, lx+32, 497, label, 12)
    text(root, 465, 475, "Interpolation fraction t", 13, anchor="middle")
    text(root, 28, 537, "A changed refinement input requires regeneration for an end-to-end claim; no such regeneration is implied here.", 11, MUTED)
    write(root, file)


def grid_plot(summary, grid, file):
    importance = summary["grid_config"]["fixed_importance"]
    step = summary["grid_config"]["step"]
    extent = 1-importance
    root = canvas(800, 680, "Source-overlap sensitivity across weight space",
                  f"Importance={importance:.2f}; sufficiency=connectivity=reasoning mass/2; remaining mass goes to non-redundancy.")
    left, top, size = 100, 110, 430
    values = [p["source_jaccard"] for p in grid]
    low, high = min(values), 1.0
    span = high-low or 1
    cell = size*step/extent
    def color(value):
        fraction = (value-low)/span
        start, end = (240, 246, 245), (18, 121, 101)
        return "#"+"".join(f"{round(a+(b-a)*fraction):02x}" for a, b in zip(start, end))
    for point in grid:
        x = left+point["reasoning_mass"]/extent*size
        y = top+size-point["conciseness"]/extent*size
        rect = node(root, "rect", x=x-cell/2, y=y-cell/2, width=cell, height=cell,
                    fill=color(point["source_jaccard"]), stroke="white", stroke_width=.5)
        tip = node(rect, "title")
        tip.text = f"Weights={point['weights']}; Jaccard={point['source_jaccard']:.4f}; winner changed={point['winner_changed']:.4f}"
    for value in (0, .2, .4, .6, .8):
        if value > extent+1e-9:
            continue
        x, y = left+value/extent*size, top+size-value/extent*size
        text(root, x, top+size+35, f"{value:.2f}", 12, MUTED, "middle")
        text(root, left-30, y+4, f"{value:.2f}", 12, MUTED, "end")
    base = summary["baseline_weights"]
    x = left+(base[1]+base[2])/extent*size
    y = top+size-base[4]/extent*size
    line(root, x-8, y, x+8, y, "#c33b46", 2.5)
    line(root, x, y-8, x, y+8, "#c33b46", 2.5)
    text(root, x+13, y+4, "Original", 12, "#a62935")
    text(root, 315, 605, "Reasoning mass (sufficiency + connectivity)", 13, anchor="middle")
    text(root, 30, 330, "Conciseness weight", 13, transform="rotate(-90 30 330)", anchor="middle")
    for index in range(100):
        fraction = index/99
        node(root, "rect", x=615, y=top+size*(1-fraction), width=24, height=size/99+1,
             fill=color(low+fraction*span))
    text(root, 650, top+5, f"{high:.3f}", 12)
    text(root, 650, top+size+5, f"{low:.3f}", 12)
    text(root, 605, 87, "Jaccard", 12)
    text(root, 28, 651, "Blank cells violate nonnegative weights. Grid averages use the same fixed instances and candidate pools.", 11, MUTED)
    write(root, file)


def random_plot(summary, file):
    root = canvas(900, 470, "Weight perturbations: distribution of winner retention",
                  "Whiskers are P05-P95 across sampled weight vectors, NOT confidence intervals.")
    x0, width = 300, 500
    for fraction in (0, .25, .5, .75, 1):
        x = x0+width*fraction
        line(root, x, 95, x, 365)
        text(root, x, 390, f"{fraction:.2f}", 12, MUTED, "middle")
    for index, (name, item) in enumerate(summary["random_sensitivity"].items()):
        y = 135+index*65
        stat = item["distributions"]["winner_changed"]
        text(root, 28, y+4, f"{name} ({item['draws']:,} draws)", 12)
        line(root, x0+width*(1-stat["p95"]), y, x0+width*(1-stat["p05"]), y, GREEN, 3)
        node(root, "circle", cx=x0+width*(1-stat["median"]), cy=y, r=5, fill=GREEN)
    text(root, 550, 430, "Fraction of original candidates retained", 13, anchor="middle")
    write(root, file)


def make_plots(summary, grid, directory):
    directory.mkdir(exist_ok=True)
    primary_plot(summary, directory / "primary_profiles.svg")
    interpolation_plot(summary, directory / "weight_trajectory.svg")
    grid_plot(summary, grid, directory / "weight_space.svg")
    random_plot(summary, directory / "random_stress.svg")
