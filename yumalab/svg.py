"""Tiny dependency-free SVG charts (line chart and heatmap)."""
from __future__ import annotations

from html import escape

PALETTE = ["#2f6fdf", "#e0702b", "#2a9d6f", "#b5429c", "#8a6d1f", "#5b5b5b"]


def _frame(w, h, title, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" font-family="Helvetica,Arial,sans-serif">'
            f'<rect width="{w}" height="{h}" fill="white"/>'
            f'<text x="{w/2}" y="22" text-anchor="middle" font-size="15" font-weight="bold">{escape(title)}</text>'
            f'{body}</svg>')


def line_chart(series: dict[str, tuple[list[float], list[float]]], title: str, xlabel: str,
               ylabel: str, hline: float | None = None, w: int = 640, h: int = 400) -> str:
    left, right, top, bottom = 64, 150, 40, 54
    xs = [x for xs_, _ in series.values() for x in xs_]
    ys = [y for _, ys_ in series.values() for y in ys_ if y == y]
    if hline is not None:
        ys.append(hline)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(0.0, min(ys)), max(ys) * 1.08 or 1.0
    pw, ph = w - left - right, h - top - bottom

    def X(x):
        return left + (x - x0) / ((x1 - x0) or 1) * pw

    def Y(y):
        return top + ph - (y - y0) / ((y1 - y0) or 1) * ph

    b = [f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>']
    for k in range(6):
        yv = y0 + (y1 - y0) * k / 5
        b.append(f'<line x1="{left}" x2="{left+pw}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="#eee"/>'
                 f'<text x="{left-6}" y="{Y(yv)+4:.1f}" font-size="11" text-anchor="end">{yv:.2f}</text>')
    for xv in sorted(set(xs)):
        b.append(f'<text x="{X(xv):.1f}" y="{top+ph+16}" font-size="11" text-anchor="middle">{xv:g}</text>')
    if hline is not None:
        b.append(f'<line x1="{left}" x2="{left+pw}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}" '
                 f'stroke="#c00" stroke-dasharray="5,4"/>')
    for n, (name, (sx, sy)) in enumerate(series.items()):
        col = PALETTE[n % len(PALETTE)]
        pts = " ".join(f"{X(a):.1f},{Y(c):.1f}" for a, c in zip(sx, sy) if c == c)
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        for a, c in zip(sx, sy):
            if c == c:
                b.append(f'<circle cx="{X(a):.1f}" cy="{Y(c):.1f}" r="3" fill="{col}"/>')
        ly = top + 14 + 18 * n
        b.append(f'<rect x="{left+pw+12}" y="{ly-9}" width="12" height="12" fill="{col}"/>'
                 f'<text x="{left+pw+30}" y="{ly+1}" font-size="12">{escape(name)}</text>')
    b.append(f'<text x="{left+pw/2}" y="{h-12}" font-size="12" text-anchor="middle">{escape(xlabel)}</text>')
    b.append(f'<text transform="translate(16,{top+ph/2}) rotate(-90)" font-size="12" '
             f'text-anchor="middle">{escape(ylabel)}</text>')
    return _frame(w, h, title, "".join(b))


def heatmap(matrix: list[list[float]], rows: list[str], cols: list[str], title: str,
            xlabel: str, ylabel: str, center: float = 1.0, w: int = 640, h: int = 420) -> str:
    left, right, top, bottom = 90, 30, 44, 60
    pw, ph = w - left - right, h - top - bottom
    cw, ch = pw / len(cols), ph / len(rows)
    flat = [v for r in matrix for v in r]
    span = max(abs(v - center) for v in flat) or 1.0
    b = []
    for i, r in enumerate(matrix):
        for j, v in enumerate(r):
            t = max(-1.0, min(1.0, (v - center) / span))
            if t >= 0:   # above center: red (copier wins)
                col = f"rgb(255,{int(255*(1-t*0.75))},{int(255*(1-t*0.75))})"
            else:        # below center: blue (copier loses)
                col = f"rgb({int(255*(1+t*0.75))},{int(255*(1+t*0.55))},255)"
            x, y = left + j * cw, top + i * ch
            b.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw:.1f}" height="{ch:.1f}" fill="{col}" stroke="white"/>'
                     f'<text x="{x+cw/2:.1f}" y="{y+ch/2+4:.1f}" font-size="12" text-anchor="middle">{v:.2f}</text>')
    for i, r in enumerate(rows):
        b.append(f'<text x="{left-8}" y="{top+i*ch+ch/2+4:.1f}" font-size="11" text-anchor="end">{escape(r)}</text>')
    for j, c in enumerate(cols):
        b.append(f'<text x="{left+j*cw+cw/2:.1f}" y="{top+ph+16}" font-size="11" text-anchor="middle">{escape(c)}</text>')
    b.append(f'<text x="{left+pw/2}" y="{h-14}" font-size="12" text-anchor="middle">{escape(xlabel)}</text>')
    b.append(f'<text transform="translate(18,{top+ph/2}) rotate(-90)" font-size="12" text-anchor="middle">{escape(ylabel)}</text>')
    return _frame(w, h, title, "".join(b))
