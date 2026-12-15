#!/usr/bin/env python3
"""Generate clean, Keynote/Raschka-style SVG architecture diagrams for CASMI 2026.

Pure Python standard library (zero external dependencies). Outputs:
  - docs/diagrams/pipeline_overview.svg
  - docs/diagrams/denovo_architecture.svg
  - docs/diagrams/embedding_confidence_gate.svg

Run:
  python3 docs/generate_diagrams.py
"""

from __future__ import annotations

import html
import pathlib
from typing import List, Optional


FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"

# Restrained Keynote-inspired pastel palette (crisp contrast on white canvas)
PALETTE = {
    "io":        ("#E8F1FD", "#3B82F6", "#0F172A"),  # Soft sky blue
    "norm":      ("#FEF3C7", "#D97706", "#78350F"),  # Thin warm amber bar
    "attn":      ("#D9F5EE", "#0D9488", "#0F172A"),  # Soft teal
    "ffn":       ("#E8EAFC", "#4F46E5", "#0F172A"),  # Soft indigo
    "latent":    ("#F1E8FF", "#7C3AED", "#2E1065"),  # Soft lavender (key innovation)
    "chem":      ("#FFEDD5", "#EA580C", "#431407"),  # Soft peach/orange
    "green":     ("#DCFCE7", "#16A34A", "#14532D"),  # Soft mint (DB confident)
    "slate":     ("#EEF2F6", "#475569", "#0F172A"),  # Neutral slate
    "container": ("#F8FAFC", "#CBD5E1", "#475569"),  # Outer block container
    "white":     ("#FFFFFF", "#CBD5E1", "#0F172A"),
}


class SVGCanvas:
    """Minimal pure-Python helper for crisp vector architecture diagrams."""

    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.elements: List[str] = []

    def add(self, snippet: str) -> None:
        self.elements.append(snippet)

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 13,
        weight: int = 600,
        color: str = "#0F172A",
        anchor: str = "middle",
    ) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'dominant-baseline="central" font-family="{FONT_STACK}" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">'
            f'{html.escape(content)}</text>'
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        style: str = "slate",
        sublabel: Optional[str] = None,
        rx: float = 8,
        font_size: float = 12.5,
        stroke_width: float = 1.5,
        dashed: bool = False,
        shadow: bool = True,
    ) -> None:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        filt = ' filter="url(#softShadow)"' if shadow else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{dash}{filt}/>'
        )
        cx = x + w / 2.0
        if sublabel:
            self.text(cx, y + h * 0.37, label, size=font_size, weight=600, color=fg)
            self.text(cx, y + h * 0.72, sublabel, size=font_size - 2.3, weight=500, color="#64748B")
        else:
            self.text(cx, y + h / 2.0, label, size=font_size, weight=600, color=fg)

    def container(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: Optional[str] = None,
        badge: Optional[str] = None,
        fill: str = "#F8FAFC",
        stroke: str = "#CBD5E1",
        rx: float = 12,
        dashed: bool = False,
        title_color: str = "#475569",
    ) -> None:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>'
        )
        if title:
            self.text(x + 12, y + 16, title, size=11, weight=700, color=title_color, anchor="start")
        if badge:
            bw = max(36, len(badge) * 7.6 + 14)
            bx = x + w - bw - 10
            by = y + 6
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" '
                f'rx="10" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.text(bx + bw / 2.0, by + 10, badge, size=10.5, weight=700, color=title_color)

    def plus_node(self, cx: float, cy: float, r: float = 11.0) -> None:
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="#FFFFFF" stroke="#334155" stroke-width="1.6"/>'
        )
        self.add(
            f'<line x1="{cx - 4.8:.1f}" y1="{cy:.1f}" x2="{cx + 4.8:.1f}" y2="{cy:.1f}" '
            f'stroke="#334155" stroke-width="1.8" stroke-linecap="round"/>'
        )
        self.add(
            f'<line x1="{cx:.1f}" y1="{cy - 4.8:.1f}" x2="{cx:.1f}" y2="{cy + 4.8:.1f}" '
            f'stroke="#334155" stroke-width="1.8" stroke-linecap="round"/>'
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: str = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}{m_attr}/>'
        )

    def path(
        self,
        d: str,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{m_attr}/>'
        )

    def pill_label(
        self,
        cx: float,
        cy: float,
        label: str,
        color: str = "#475569",
        bg: str = "#FFFFFF",
        stroke: str = "#E2E8F0",
    ) -> None:
        w = max(40, len(label) * 6.5 + 14)
        h = 19
        self.add(
            f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h}" '
            f'rx="9.5" fill="{bg}" stroke="{stroke}" stroke-width="1.0"/>'
        )
        self.text(cx, cy, label, size=10.5, weight=600, color=color)

    def render(self, extra_markers: bool = False) -> str:
        more = ""
        if extra_markers:
            more = """
    <marker id="arrowOrange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#EA580C"/>
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#3B82F6"/>
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#16A34A"/>
    </marker>"""
        defs = f"""  <defs>
    <filter id="softShadow" x="-8%" y="-8%" width="116%" height="122%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>
    </marker>
    <marker id="arrowPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#7C3AED"/>
    </marker>
    <marker id="arrowTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0D9488"/>
    </marker>{more}
  </defs>"""
        bg = (
            f'  <rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" '
            f'rx="16" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>'
        )
        body = "\n  ".join(self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f"{defs}\n{bg}\n  {body}\n</svg>\n"
        )


def build_pipeline_overview() -> str:
    """Clean horizontal end-to-end hybrid identification pipeline."""
    W, H = 1096, 395
    c = SVGCanvas(W, H)

    # Header
    c.text(32, 34, "End-to-End Identification Pipeline", size=17.5, weight=700, color="#0F172A", anchor="start")
    c.text(32, 56, "Spectral Matching  ·  Forward Physics  ·  Confidence-Gated De Novo", size=11.5, weight=500, color="#64748B", anchor="start")

    # Legend
    legend = [
        ("io", "Input / Output"),
        ("attn", "Forward Physics & Verification"),
        ("chem", "Difficulty Gate & Rescue"),
        ("latent", "Neural De Novo"),
    ]
    lx = 32
    for st, lbl in legend:
        fill, stroke, _ = PALETTE[st]
        c.add(f'<rect x="{lx}" y="356" width="12" height="12" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        c.text(lx + 18, 362, lbl, size=10.5, weight=500, color="#64748B", anchor="start")
        lx += len(lbl) * 6.4 + 42

    # Col 1: Input
    c.box(32, 174, 130, 58, "MS/MS Spectra", style="io", sublabel="Multi-CE · Adducts")

    # Col 2: Retrieval Container
    c.container(198, 92, 166, 152, title="Candidate Sources")
    c.box(212, 124, 138, 46, "Spectral Libraries", style="slate", sublabel="Open Reference")
    c.box(212, 184, 138, 46, "Structure DBs", style="slate", sublabel="PubChem · COCONUT")

    # Col 3: Physics Reranking Container
    c.container(400, 92, 168, 224, title="Physics Scoring")
    c.box(414, 126, 140, 46, "Candidate Pool", style="white", sublabel="Exact-mass filter")
    c.box(414, 192, 140, 50, "Forward Physics", style="attn", sublabel="Graph → MS/MS")
    c.box(414, 258, 140, 44, "Cross-Formula Fix", style="attn", font_size=12)

    # Col 4: Confidence Gate
    c.box(606, 168, 132, 68, "Disagreement", style="chem", sublabel="Confidence Gate", rx=12)

    # Col 5: Conditional Recovery & De Novo Branches
    c.box(786, 186, 128, 46, "Outsider Rescue", style="chem", sublabel="Overflow pools")
    c.box(786, 256, 128, 50, "De Novo Engine", style="latent", sublabel="Multi-backbone")

    # Col 6: Verification Court + Final Output
    c.box(954, 212, 112, 62, "Verification", style="attn", sublabel="Multi-Judge")
    c.box(954, 96, 112, 56, "Final Top-25", style="io", sublabel="Ranked List")

    # ---- Arrows ----
    c.path("M 162 192 L 180 192 Q 186 192 186 186 L 186 153 Q 186 147 192 147 L 209 147")
    c.path("M 162 206 L 209 206")
    c.path("M 97 232 L 97 272 Q 97 280 105 280 L 382 280 Q 388 280 388 274 L 388 223 Q 388 217 394 217 L 411 217", color="#0D9488", marker="arrowTeal")

    c.path("M 350 147 L 411 147")
    c.path("M 350 207 L 374 207 Q 380 207 380 201 L 380 160 Q 380 154 386 154 L 411 154")

    c.arrow(484, 172, 484, 189)
    c.arrow(484, 242, 484, 255)
    c.path("M 568 202 L 603 202")

    # Low -> Direct to Final Top-25
    c.path("M 672 168 L 672 130 Q 672 124 678 124 L 951 124")
    c.pill_label(812, 124, "Low  (DB Confident)", color="#15803D", bg="#F0FDF4", stroke="#BBF7D0")

    # Medium -> Outsider Rescue
    c.arrow(738, 209, 783, 209)
    c.pill_label(760, 193, "Med", color="#C2410C", bg="#FFF7ED", stroke="#FED7AA")

    # High -> De Novo Engine
    c.path("M 672 236 L 672 275 Q 672 281 678 281 L 783 281", color="#7C3AED", marker="arrowPurple")
    c.pill_label(724, 281, "High", color="#6D28D9", bg="#F5F3FF", stroke="#DDD6FE")

    # Smooth curves into Verification -> Final Top-25
    c.path("M 914 209 L 928 209 Q 934 209 934 215 L 934 226 Q 934 232 940 232 L 951 232")
    c.path("M 914 281 L 928 281 Q 934 281 934 275 L 934 264 Q 934 258 940 258 L 951 258", color="#7C3AED", marker="arrowPurple")
    c.arrow(1010, 212, 1010, 155, color="#0D9488", marker="arrowTeal")

    return c.render()


def build_denovo_architecture() -> str:
    """Sebastian Raschka Keynote-style De Novo Architecture diagram.

    Bottom-to-top Transformer stack for Spectral Encoder (Col 1) and
    Latent-Reasoning Decoder (Col 2) with thin RMSNorm bars, `+` residual skips,
    `×N` block containers, outside DCA residual rail, and clean Top-to-Bottom
    Consensus & Verification (Col 3).
    """
    W, H = 1180, 856
    c = SVGCanvas(W, H)

    # Header
    c.text(32, 34, "De Novo Architecture  —  Latent-Reasoning Spectrum-to-SMILES", size=17.5, weight=700, color="#0F172A", anchor="start")
    c.text(32, 56, "DeepCrossAttention Encoder  ·  Commitment-Tuned Latent Decoder  ·  Multi-Judge Verification", size=11.5, weight=500, color="#64748B", anchor="start")

    # Column Titles (generous vertical gap above top blocks)
    c.text(222, 92, "1. Spectral Encoder", size=12.5, weight=700, color="#334155")
    c.text(606, 92, "2. Latent-Reasoning Decoder", size=12.5, weight=700, color="#334155")
    c.text(992, 92, "3. Consensus & Verification", size=12.5, weight=700, color="#334155")

    # ==========================================================================
    # COLUMN 1: SPECTRAL ENCODER (Bottom -> Top, center x = 222)
    # ==========================================================================
    ex = 222
    ew = 182
    ex0 = ex - ew / 2  # 131..313

    c.box(ex0, 738, ew, 48, "MS/MS Spectrum", style="io", sublabel="Peaks · Precursor · Adduct")
    c.arrow(ex, 738, ex, 710)
    c.box(ex0, 664, ew, 42, "Fourier Mass Embedding", style="slate", font_size=12)

    # Encoder Block Container (×12): y = 286..624 (clean margin from outside DCA rail!)
    c.container(94, 286, 266, 338, title="Encoder Block", badge="× 12")
    c.arrow(ex, 664, ex, 594)

    rx1 = 338
    # Sub-block 1: RMSNorm -> Peak Self-Attention -> (+)
    c.box(ex0, 564, ew, 26, "RMSNorm", style="norm", rx=6, font_size=11.5, shadow=False)
    c.arrow(ex, 564, ex, 549)
    c.box(ex0, 504, ew, 42, "Peak Self-Attention", style="attn", font_size=12.5)
    c.arrow(ex, 504, ex, 489)
    c.plus_node(ex, 476)
    c.path(f"M {ex} 606 L {rx1 - 8} 606 Q {rx1} 606 {rx1} 598 L {rx1} 484 Q {rx1} 476 {rx1 - 8} 476 L {ex + 14} 476")

    # Sub-block 2: RMSNorm -> SwiGLU FFN -> (+)
    c.arrow(ex, 465, ex, 447)
    c.box(ex0, 418, ew, 26, "RMSNorm", style="norm", rx=6, font_size=11.5, shadow=False)
    c.arrow(ex, 418, ex, 403)
    c.box(ex0, 358, ew, 42, "SwiGLU Feed-Forward", style="ffn", font_size=12.5)
    c.arrow(ex, 358, ex, 343)
    c.plus_node(ex, 330)
    c.path(f"M {ex} 454 L {rx1 - 8} 454 Q {rx1} 454 {rx1} 446 L {rx1} 338 Q {rx1} 330 {rx1 - 8} 330 L {ex + 14} 330")

    # Outside Left DeepCrossAttention multi-layer residual rail (ZERO overlap with title!)
    dca_x = 58
    c.path(
        f"M {ex} 642 L {dca_x + 8} 642 Q {dca_x} 642 {dca_x} 634 L {dca_x} 230 Q {dca_x} 222 {dca_x + 8} 222 L {ex0 - 4} 222",
        color="#0D9488",
        width=1.5,
        dashed=True,
        marker="arrowTeal",
    )
    c.add(
        f'<text x="41" y="446" text-anchor="middle" font-family="{FONT_STACK}" '
        f'font-size="10.5" font-weight="600" fill="#0F766E" '
        f'transform="rotate(-90 41 446)">DeepCrossAttention Residuals</text>'
    )

    # Top of Encoder -> Spectral Memory (y = 198..246)
    c.arrow(ex, 319, ex, 250)
    c.box(ex0, 198, ew, 48, "Spectral Memory", style="attn", sublabel="Cross-layer readout")

    # ==========================================================================
    # COLUMN 2: LATENT-REASONING DECODER (Bottom -> Top, center x = 606)
    # ==========================================================================
    dx = 606
    dw = 204
    dx0 = dx - dw / 2  # 504..708

    # Bottom input (y = 738..786)
    c.box(dx0, 738, dw, 48, "SMILES Prefix + RoPE", style="io", sublabel="Canonical · Randomized")

    # Highlighted Latent Reasoning Module (y = 632..720)
    c.container(456, 632, 300, 88, title="Latent Reasoning", badge="× K steps", fill="#FAF5FF", stroke="#A855F7", title_color="#6D28D9")
    c.box(470, 664, 126, 44, "Continuous Loop", style="latent", sublabel="AttnRes steps", font_size=11.5)
    c.box(616, 664, 126, 44, "Discrete Thoughts", style="latent", sublabel="Commitment Jq", font_size=11.5)
    c.text(606, 686, "/", size=13, weight=700, color="#7C3AED")
    c.arrow(dx, 738, dx, 723, color="#7C3AED", marker="arrowPurple")

    # Decoder Block Container (×10): y = 250..614 (generous 32px header clear of top (+)!)
    c.container(456, 250, 300, 364, title="Decoder Block", badge="× 10")
    c.arrow(dx, 632, dx, 588)

    rx2 = 732
    # Sub-block 1: RMSNorm (564..586) -> Causal Self-Attention (520..552) -> (+) (502)
    c.box(dx0, 564, dw, 22, "RMSNorm", style="norm", rx=5, font_size=11, shadow=False)
    c.arrow(dx, 564, dx, 555)
    c.box(dx0, 520, dw, 32, "Causal Self-Attention", style="attn", font_size=12)
    c.arrow(dx, 520, dx, 513)
    c.plus_node(dx, 502, r=9.5)
    c.path(f"M {dx} 598 L {rx2 - 7} 598 Q {rx2} 598 {rx2} 591 L {rx2} 509 Q {rx2} 502 {rx2 - 7} 502 L {dx + 12} 502")

    # Sub-block 2: RMSNorm (458..480) -> Spectral Cross-Attention (414..446) -> (+) (396)
    c.arrow(dx, 492, dx, 482)
    c.box(dx0, 458, dw, 22, "RMSNorm", style="norm", rx=5, font_size=11, shadow=False)
    c.arrow(dx, 458, dx, 449)
    c.box(dx0, 414, dw, 32, "Spectral Cross-Attention", style="attn", font_size=12)
    c.arrow(dx, 414, dx, 407)
    c.plus_node(dx, 396, r=9.5)
    c.path(f"M {dx} 486 L {rx2 - 7} 486 Q {rx2} 486 {rx2} 479 L {rx2} 403 Q {rx2} 396 {rx2 - 7} 396 L {dx + 12} 396")

    # Sub-block 3: RMSNorm (352..374) -> SwiGLU FFN (308..340) -> (+) (290)
    c.arrow(dx, 386, dx, 376)
    c.box(dx0, 352, dw, 22, "RMSNorm", style="norm", rx=5, font_size=11, shadow=False)
    c.arrow(dx, 352, dx, 343)
    c.box(dx0, 308, dw, 32, "SwiGLU Feed-Forward", style="ffn", font_size=12)
    c.arrow(dx, 308, dx, 301)
    c.plus_node(dx, 290, r=9.5)
    c.path(f"M {dx} 380 L {rx2 - 7} 380 Q {rx2} 380 {rx2} 373 L {rx2} 297 Q {rx2} 290 {rx2 - 7} 290 L {dx + 12} 290")

    # Output Head above Decoder Block (clean 24px gap below Column 2 title!)
    c.arrow(dx, 280, dx, 232)
    c.box(dx0, 208, dw, 22, "Final RMSNorm", style="norm", rx=5, font_size=11, shadow=False)
    c.arrow(dx, 208, dx, 196)
    c.box(dx0, 160, dw, 34, "Linear + Softmax", style="slate", font_size=12)
    c.arrow(dx, 160, dx, 148)
    c.box(dx0, 114, dw, 32, "Candidate SMILES", style="io", font_size=12)

    # ==========================================================================
    # CROSS-COLUMN CONNECTORS (Col 1 -> Col 2, ZERO crossings!)
    # ==========================================================================
    gx = 408
    c.path(
        f"M 313 222 L {gx - 8} 222 Q {gx} 222 {gx} 230 L {gx} 422 Q {gx} 430 {gx + 8} 430 L 501 430",
        color="#0D9488",
        width=1.7,
        marker="arrowTeal",
    )
    # Branch cleanly into left edge of Latent Reasoning container (stops cleanly at container border!)
    c.path(
        f"M {gx} 422 L {gx} 670 Q {gx} 678 {gx + 8} 678 L 453 678",
        color="#7C3AED",
        width=1.5,
        dashed=True,
        marker="arrowPurple",
    )
    c.pill_label(gx, 322, "K, V", color="#0F766E", bg="#F0FDFA", stroke="#99F6E4")

    # ==========================================================================
    # COLUMN 3: CONSENSUS & MULTI-JUDGE COURT (Top -> Bottom, center x = 992)
    # ==========================================================================
    vx = 992
    vw = 224
    vx0 = vx - vw / 2  # 880..1104

    # Clean arrow from Candidate SMILES -> 5-Backbone Ensemble
    c.path("M 708 130 L 806 130 Q 814 130 814 138 L 814 156 Q 814 164 822 164 L 877 164")

    c.box(vx0, 140, vw, 48, "5-Backbone Ensemble", style="latent", sublabel="Canonical · Latent · Discrete · Rand")
    c.arrow(vx, 188, vx, 214)

    c.box(vx0, 218, vw, 50, "Mass Repair & Edits", style="chem", sublabel="1-Step Edits · Regio · SMARTS")
    c.arrow(vx, 268, vx, 294)

    c.box(vx0, 298, vw, 48, "Embedding Consensus", style="chem", sublabel="5-Backbone Geometric Median")
    c.arrow(vx, 346, vx, 378)

    c.container(860, 382, 264, 200, title="Multi-Judge Physics Court", fill="#F8FAFC", stroke="#0D9488", title_color="#0F766E")
    c.box(vx0, 414, vw, 40, "Fragmentation Physics", style="attn", sublabel="Forward graph models", font_size=12)
    c.box(vx0, 466, vw, 40, "Adduct & Kinetics", style="attn", sublabel="Pos · Neg · Stepped CE", font_size=12)
    c.box(vx0, 518, vw, 40, "Spectral Similarity", style="attn", sublabel="Learned neural embeddings", font_size=12)

    c.arrow(vx, 582, vx, 616, color="#0D9488", marker="arrowTeal")
    c.box(vx0, 620, vw, 48, "Confidence-Gated Slot", style="slate", sublabel="Rank scales with DB failure")
    c.arrow(vx, 668, vx, 730)
    c.box(vx0, 734, vw, 52, "Final Top-25 List", style="io", sublabel="Database + Verified De Novo")

    # Legend
    legend = [
        ("io", "Input / Output"),
        ("norm", "RMSNorm"),
        ("attn", "Attention & Physics"),
        ("ffn", "SwiGLU FFN"),
        ("latent", "Latent Reasoning"),
        ("chem", "Chemical Refinement"),
    ]
    lx = 32
    for st, lbl in legend:
        fill, stroke, _ = PALETTE[st]
        c.add(f'<rect x="{lx}" y="820" width="12" height="12" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
        c.text(lx + 18, 826, lbl, size=10.5, weight=500, color="#64748B", anchor="start")
        lx += len(lbl) * 6.5 + 36

    return c.render()


def build_embedding_confidence_gate() -> str:
    """Confidence transfer via embedding-space spread in Morgan + MACCS fingerprint space."""
    W, H = 1120, 564
    c = SVGCanvas(W, H)

    # Header
    c.text(32, 34, "Confidence Transfer via Embedding-Space Spread", size=17.5, weight=700, color="#0F172A", anchor="start")
    c.text(
        32, 56,
        "Morgan + MACCS Fingerprint Geometry  ·  Geometric Medians  ·  Retrieval-to-Generative Handoff",
        size=11.5, weight=500, color="#64748B", anchor="start",
    )

    def _draw_scatter_panel(
        x_card: float,
        cx: float,
        cy: float,
        radius: float,
        circle_fill: str,
        accent: str,
        spectral_pt: tuple[float, float],
        physics_pts: list[tuple[float, float]],
        pill_text: str,
        pill_fg: str,
        pill_bg: str,
        pill_stroke: str,
    ) -> None:
        c.add(
            f'<rect x="{x_card:.1f}" y="122.0" width="264.0" height="232.0" '
            f'rx="10" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.3"/>'
        )
        # Subtle coordinate grid
        gx1, gx2 = x_card + 87.1, x_card + 176.9
        c.add(f'<line x1="{gx1:.1f}" y1="148.0" x2="{gx1:.1f}" y2="324.0" stroke="#F1F5F9" stroke-width="1.0"/>')
        c.add(f'<line x1="{x_card + 12:.1f}" y1="198.6" x2="{x_card + 252:.1f}" y2="198.6" stroke="#F1F5F9" stroke-width="1.0"/>')
        c.add(f'<line x1="{gx2:.1f}" y1="148.0" x2="{gx2:.1f}" y2="324.0" stroke="#F1F5F9" stroke-width="1.0"/>')
        c.add(f'<line x1="{x_card + 12:.1f}" y1="277.4" x2="{x_card + 252:.1f}" y2="277.4" stroke="#F1F5F9" stroke-width="1.0"/>')
        c.text(x_card + 12, 136, "Chemical Fingerprint Space", size=9.8, weight=600, color="#64748B", anchor="start")

        # Spread envelope circle
        c.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
            f'fill="{circle_fill}" fill-opacity="0.45" stroke="{accent}" stroke-width="1.3" stroke-dasharray="4,3"/>'
        )
        # Spokes from picks to geometric median
        for px, py in [spectral_pt] + physics_pts:
            c.add(
                f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" '
                f'stroke="{accent}" stroke-opacity="0.55" stroke-width="1.1" stroke-dasharray="3,2.5"/>'
            )
        # Forward-physics picks (teal dots) & spectral embedding pick (blue dot)
        for px, py in physics_pts:
            c.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#D9F5EE" stroke="#0D9488" stroke-width="1.7"/>')
        c.add(f'<circle cx="{spectral_pt[0]:.1f}" cy="{spectral_pt[1]:.1f}" r="6.0" fill="#E8F1FD" stroke="#2563EB" stroke-width="1.8"/>')
        # Geometric median diamond
        d = 7.5
        c.add(
            f'<polygon points="{cx:.1f},{cy - d:.1f} {cx + d:.1f},{cy:.1f} {cx:.1f},{cy + d:.1f} {cx - d:.1f},{cy:.1f}" '
            f'fill="#0F766E" stroke="#FFFFFF" stroke-width="1.5"/>'
        )
        c.pill_label(cx, 338, pill_text, color=pill_fg, bg=pill_bg, stroke=pill_stroke)

    # --- Regime A: Low Spread (Left Panel) ---
    c.container(
        32, 86, 516, 286,
        title="Regime A — Models Agree in Embedding Space",
        badge="Low Spread",
        fill="#F8FAFC",
        stroke="#16A34A",
        title_color="#15803D",
    )
    _draw_scatter_panel(
        x_card=50, cx=182, cy=232, radius=38,
        circle_fill="#DCFCE7", accent="#16A34A",
        spectral_pt=(165, 222),
        physics_pts=[(198, 220), (173, 248), (197, 246), (184, 211)],
        pill_text="Tight Cluster · Small Cosine Dist",
        pill_fg="#15803D", pill_bg="#F0FDF4", pill_stroke="#BBF7D0",
    )
    c.path(
        "M 314.0 232.0 L 325.0 232.0 Q 331.0 232.0 331.0 226.0 L 331.0 168.0 Q 331.0 162.0 337.0 162.0 L 345.0 162.0",
        color="#16A34A", marker="arrowGreen",
    )
    c.box(348, 138, 180, 48, "Tight Consensus", style="green", sublabel="Shared chemical scaffold", font_size=12)
    c.arrow(438, 186, 438, 210, color="#16A34A", marker="arrowGreen")
    c.box(348, 214, 180, 48, "DB Confident", style="slate", sublabel="Low failure probability", font_size=12)
    c.arrow(438, 262, 438, 286, color="#334155", marker="arrow")
    c.box(348, 290, 180, 48, "Protect DB Top-25", style="io", sublabel="Keep database ranking", font_size=12)

    # --- Regime B: High Spread (Right Panel) ---
    c.container(
        572, 86, 516, 286,
        title="Regime B — Models Scatter Across Space",
        badge="High Spread",
        fill="#FAF5FF",
        stroke="#7C3AED",
        title_color="#6D28D9",
    )
    _draw_scatter_panel(
        x_card=590, cx=722, cy=232, radius=76,
        circle_fill="#F1E8FF", accent="#7C3AED",
        spectral_pt=(664, 188),
        physics_pts=[(778, 186), (668, 274), (776, 272), (732, 166)],
        pill_text="Wide Scatter · Large Cosine Dist",
        pill_fg="#6D28D9", pill_bg="#F5F3FF", pill_stroke="#DDD6FE",
    )
    c.path(
        "M 854.0 232.0 L 865.0 232.0 Q 871.0 232.0 871.0 226.0 L 871.0 168.0 Q 871.0 162.0 877.0 162.0 L 885.0 162.0",
        color="#7C3AED", marker="arrowPurple",
    )
    c.box(888, 138, 180, 48, "Scaffold Collapse", style="chem", sublabel="Likely missing or novel", font_size=12)
    c.arrow(978, 186, 978, 210, color="#7C3AED", marker="arrowPurple")
    c.box(888, 214, 180, 48, "Generative Engine", style="latent", sublabel="5-backbone SMILES", font_size=12)
    c.arrow(978, 262, 978, 286, color="#0D9488", marker="arrowTeal")
    c.box(888, 290, 180, 48, "Multi-Judge Slot", style="attn", sublabel="Rank scales with spread", font_size=12)

    # --- Bottom Continuum Confidence Gate ---
    c.container(
        32, 396, 1056, 104,
        title="Calibrated Continuum Confidence Gate",
        badge="5-Family Ensemble · OOF AUROC 0.87",
        fill="#F8FAFC",
        stroke="#CBD5E1",
        title_color="#334155",
    )
    c.box(52, 434, 304, 48, "Low Disagreement", style="green", sublabel="Protect database Top-25 directly", font_size=12)
    c.arrow(356, 458, 396, 458, color="#64748B", marker="arrow")
    c.box(400, 434, 314, 48, "Medium Disagreement", style="chem", sublabel="Activate Outsider Rescue & cross-formula", font_size=12)
    c.arrow(714, 458, 754, 458, color="#7C3AED", marker="arrowPurple")
    c.box(758, 434, 310, 48, "High Disagreement (Top Percentile)", style="latent", sublabel="Inject verified purely generative SMILES", font_size=12)

    # Legend
    c.add('<circle cx="42.0" cy="532.0" r="5.5" fill="#E8F1FD" stroke="#2563EB" stroke-width="1.7"/>')
    c.text(54, 532, "Spectral Embedding Pick", size=10.5, weight=500, color="#64748B", anchor="start")
    c.add('<circle cx="234.0" cy="532.0" r="5.5" fill="#D9F5EE" stroke="#0D9488" stroke-width="1.7"/>')
    c.text(246, 532, "Forward-Physics Picks", size=10.5, weight=500, color="#64748B", anchor="start")
    c.add('<polygon points="414.0,525.5 420.5,532.0 414.0,538.5 407.5,532.0" fill="#0F766E" stroke="#FFFFFF" stroke-width="1.2"/>')
    c.text(426, 532, "Geometric Median", size=10.5, weight=500, color="#64748B", anchor="start")
    c.add('<rect x="572.0" y="526.0" width="12" height="12" rx="3" fill="#DCFCE7" stroke="#16A34A" stroke-width="1.3"/>')
    c.text(590, 532, "DB Confident", size=10.5, weight=500, color="#64748B", anchor="start")
    c.add('<rect x="714.0" y="526.0" width="12" height="12" rx="3" fill="#FFEDD5" stroke="#EA580C" stroke-width="1.3"/>')
    c.text(732, 532, "Rescue / Collapse", size=10.5, weight=500, color="#64748B", anchor="start")
    c.add('<rect x="878.0" y="526.0" width="12" height="12" rx="3" fill="#F1E8FF" stroke="#7C3AED" stroke-width="1.3"/>')
    c.text(896, 532, "Purely Generative", size=10.5, weight=500, color="#64748B", anchor="start")

    return c.render(extra_markers=True)


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / "pipeline_overview.svg"
    p1.write_text(build_pipeline_overview(), encoding="utf-8")
    print(f"Wrote {p1}")

    p2 = out_dir / "denovo_architecture.svg"
    p2.write_text(build_denovo_architecture(), encoding="utf-8")
    print(f"Wrote {p2}")

    p3 = out_dir / "embedding_confidence_gate.svg"
    p3.write_text(build_embedding_confidence_gate(), encoding="utf-8")
    print(f"Wrote {p3}")


if __name__ == "__main__":
    main()
