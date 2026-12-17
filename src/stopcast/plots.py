"""Zero-dependency SVG chart generators for stopcast benchmark reports."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _esc(s: str) -> str:
    return html.escape(str(s))


def render_unseen_repo_svg(report: dict[str, Any], out_path: str | Path) -> Path:
    """Render False-Abort Rate vs Failed-Run Tokens Saved scatter/frontier SVG."""
    rows = [
        r for r in report.get("unseen_repo_negative_policies", []) if r.get("policy") != "No Stop"
    ]
    w, h = 820, 430
    pad_l, pad_r, pad_t, pad_b = 78, 260, 56, 62
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    max_x = max([20.0] + [100.0 * r["false_abort_rate"] * 1.15 for r in rows])
    max_y = max([50.0] + [r["failed_tokens_saved_pct"] * 1.15 for r in rows])
    max_x = min(max(max_x, 15.0), 100.0)
    max_y = min(max(max_y, 40.0), 100.0)

    def sx(x: float) -> float:
        return pad_l + (x / max_x) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y / max_y) * ph

    palette = {
        "Stopcast LightGBM": "#0f766e",
        "Stopcast LogReg": "#2563eb",
        "Naive Per-Step": "#dc2626",
        "Heuristic": "#d97706",
        "Fixed Step Cap": "#64748b",
    }

    def color_for(name: str) -> str:
        for prefix, col in palette.items():
            if name.startswith(prefix):
                return col
        return "#334155"

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; background:#ffffff;">',
        f'<text x="{pad_l}" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        "Unseen-Repo Early Stopping Frontier (SWE-rebench OpenHands)</text>",
        f'<text x="{pad_l}" y="46" font-size="11.5" fill="#475569">'
        "Lower false-abort rate (left) and higher failed-run tokens saved (up) is better</text>",
    ]

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yv = max_y * frac
        yy = sy(yv)
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv:.0f}%</text>'
        )

        xv = max_x * frac
        xx = sx(xv)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{xv:.0f}%</text>'
        )

    # Target alpha = 5% vertical guide
    if 5.0 <= max_x:
        x5 = sx(5.0)
        lines.append(
            f'<line x1="{x5:.1f}" y1="{pad_t}" x2="{x5:.1f}" y2="{pad_t + ph}" '
            'stroke="#0f766e" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        lines.append(
            f'<text x="{x5 + 5:.1f}" y="{pad_t + 14}" font-size="10.5" font-weight="600" fill="#0f766e">'
            "target alpha = 5%</text>"
        )

    # Axes
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#334155" stroke-width="1.5"/>'
    )
    lines.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">'
        "Empirical False-Abort Rate on Solvable Runs (%)</text>"
    )
    lines.append(
        f'<text x="20" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a" '
        f'transform="rotate(-90 20 {pad_t + ph / 2:.1f})">Failed-Run Est. Tokens Saved (%)</text>'
    )

    # Connect Stopcast LightGBM frontier points
    lgb_pts = [
        (sx(100.0 * r["false_abort_rate"]), sy(r["failed_tokens_saved_pct"]))
        for r in rows
        if r["policy"].startswith("Stopcast LightGBM")
    ]
    if len(lgb_pts) >= 2:
        pts_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in sorted(lgb_pts))
        lines.append(
            f'<polyline fill="none" stroke="#0f766e" stroke-width="2" points="{pts_str}"/>'
        )

    # Points + right-hand legend
    leg_x = pad_l + pw + 18
    leg_y = pad_t + 10
    for idx, r in enumerate(rows):
        far = 100.0 * r["false_abort_rate"]
        sav = r["failed_tokens_saved_pct"]
        cx, cy = sx(far), sy(sav)
        col = color_for(r["policy"])
        radius = 6 if r["policy"].startswith("Stopcast LightGBM") else 5
        lines.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>'
        )

        short = (
            r["policy"]
            .replace("Stopcast LightGBM Selection-Safe Conformal", "Stopcast LGBM")
            .replace("Stopcast LogReg Selection-Safe Conformal", "Stopcast LogReg")
            .replace(
                "Naive Per-Step Threshold (alpha=0.05, peeking bug)", "Naive Per-Step (a=0.05)"
            )
        )
        ly = leg_y + idx * 34
        lines.append(f'<circle cx="{leg_x}" cy="{ly - 4}" r="4.5" fill="{col}"/>')
        lines.append(
            f'<text x="{leg_x + 11}" y="{ly}" font-size="10.5" font-weight="600" fill="#0f172a">{_esc(short)}</text>'
        )
        lines.append(
            f'<text x="{leg_x + 11}" y="{ly + 13}" font-size="10" fill="#64748b">'
            f"FAR {far:.2f}% | Saved {sav:.1f}% fail tok</text>"
        )

    lines.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def render_ood_shift_svg(report: dict[str, Any], out_path: str | Path) -> Path | None:
    """Render Cross-Harness OOD False-Abort Rate & Failed-Token Savings grouped bar SVG."""
    ood = report.get("cross_harness_ood")
    if not ood:
        return None
    rows = ood.get("negative_policies", [])
    if not rows:
        return None

    w, h = 820, 360
    pad_l, pad_r, pad_t, pad_b = 270, 40, 58, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    max_val = max(
        [25.0]
        + [max(100.0 * r["false_abort_rate"], r["failed_tokens_saved_pct"]) * 1.15 for r in rows]
    )

    def sx(v: float) -> float:
        return pad_l + (v / max_val) * pw

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif; background:#ffffff;">',
        '<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">'
        "Cross-Harness Distribution Shift: OpenHands (Qwen3) -> SWE-agent (Claude / GPT-4o)</text>",
        '<text x="24" y="46" font-size="11.5" fill="#475569">'
        "SWE-smith target corpus | target false-abort rate alpha = 5% (vertical dashed line)</text>",
    ]

    # Grid + 5% target line
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        v = max_val * frac
        xx = sx(v)
        lines.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ph}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{xx:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{v:.0f}%</text>'
        )

    x5 = sx(5.0)
    lines.append(
        f'<line x1="{x5:.1f}" y1="{pad_t}" x2="{x5:.1f}" y2="{pad_t + ph}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>'
    )

    row_h = ph / max(len(rows), 1)
    for i, r in enumerate(rows):
        y0 = pad_t + i * row_h + 10
        far = 100.0 * r["false_abort_rate"]
        sav = r["failed_tokens_saved_pct"]
        label = (
            r["policy"]
            .replace(" (OpenHands threshold, alpha=0.05)", " (Zero-Shot)")
            .replace(" (streaming, alpha=0.05)", " (Online ACI)")
            .replace("Few-Shot Recalibrated (1-param threshold on ", "Few-Shot Recal (n=")
            .replace(" target runs, alpha=0.05)", ")")
        )
        lines.append(
            f'<text x="{pad_l - 12}" y="{y0 + 18:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">{_esc(label)}</text>'
        )

        # Bar 1: False Abort Rate
        bw1 = max(2.0, sx(far) - pad_l)
        col1 = "#dc2626" if far > 6.0 else "#0f766e"
        lines.append(
            f'<rect x="{pad_l}" y="{y0:.1f}" width="{bw1:.1f}" height="14" rx="2" fill="{col1}"/>'
        )
        lines.append(
            f'<text x="{pad_l + bw1 + 6:.1f}" y="{y0 + 11:.1f}" font-size="10.5" fill="{col1}">FAR {far:.2f}%</text>'
        )

        # Bar 2: Failed Tokens Saved
        bw2 = max(2.0, sx(sav) - pad_l)
        lines.append(
            f'<rect x="{pad_l}" y="{y0 + 18:.1f}" width="{bw2:.1f}" height="14" rx="2" fill="#2563eb"/>'
        )
        lines.append(
            f'<text x="{pad_l + bw2 + 6:.1f}" y="{y0 + 29:.1f}" font-size="10.5" fill="#2563eb">Saved {sav:.1f}% fail tok</text>'
        )

    lines.append("</svg>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def generate_all_plots(report_path: str | Path, artifacts_dir: str | Path) -> list[Path]:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    out_dir = Path(artifacts_dir)
    saved = [render_unseen_repo_svg(report, out_dir / "pareto_unseen_repos.svg")]
    ood_p = render_ood_shift_svg(report, out_dir / "ood_shift_recovery.svg")
    if ood_p is not None:
        saved.append(ood_p)
    return saved
