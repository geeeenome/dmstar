# -*- coding: utf-8 -*-
"""Quick AA-level comparison heatmap widget for the Task Manager GUI.

Provides:
- ``compute_aa_comparison()``: data pipeline that produces a comparison
  DataFrame (experiment / input) using the same logic as
  ``draw_new_workflow.py`` → ``prep_hmap_compare_samples_aa_simple_divide``.
- ``AAComparisonHeatmapWidget``: QPainter-based widget that draws a
  blue → white → red diverging heatmap with hover tooltips.

Color scheme matches ``downstream_draw_my_heatmap.py`` and other analysis
plots (``sns.diverging_palette(240, 10)``).
"""

import os
import numpy as np
import pandas as pd

from PySide6.QtWidgets import QWidget, QToolTip
from PySide6.QtCore import Qt, QRect
from PySide6.QtGui import QFont, QColor, QPainter

# ── Re-use project modules for data processing ──────────────────────

from draw_mut_data_io import CodonAnlResultRaw
from draw_heatmap_compare import (
    reindex_for_start,
    sum_codon_to_aa,
    normalize_frequencies_muts_aa,
    prep_hmap_compare_samples_aa_simple_divide,
    CODON_TO_AA,
)

# AA order (property grouping, same as draw_new_workflow uses)
AA_ORDER_PROPERTY = [
    '*', 'A', 'V', 'L', 'I', 'M', 'F', 'Y', 'W',
    'R', 'K', 'H', 'D', 'E', 'S', 'T', 'N', 'Q', 'G', 'C', 'P',
]


# ── Data computation ────────────────────────────────────────────────

def _process_to_aa_freq(csv_path: str,
                        start_codon_nt_1based: int,
                        wt_treatment: str | None) -> tuple:
    """Load mutation summary CSV and return (std_df, aa_freq_df).

    Parameters
    ----------
    csv_path : str
        Path to ``result_mutation_summary.csv``.
    start_codon_nt_1based : int
        1-based nucleotide position of the start codon.
    wt_treatment : str or None
        ``'exclude'``, ``'mask'``, or ``None``.

    Returns
    -------
    std_df : pd.DataFrame
        Reindexed raw counts (with ``aa_location``).
    aa_freq_df : pd.DataFrame
        Amino-acid frequencies normalised by total per location.
    """
    data = CodonAnlResultRaw(csv_path).raw_data
    std_df = reindex_for_start(data, start_codon_nt=start_codon_nt_1based - 1)
    aa_counts = sum_codon_to_aa(std_df, aa_order='aa_property',
                                wt_treatment=wt_treatment)
    aa_freq = normalize_frequencies_muts_aa(aa_counts,
                                           normalize_against="total_per_location")
    return std_df, aa_freq


def compute_aa_comparison(input_csv: str,
                          experiment_csv: str,
                          start_codon_nt_1based: int = 1,
                          wt_treatment: str | None = None,
                          normalize_by_position: str = 'none',
                          ) -> tuple:
    """Compute the AA-level comparison heatmap data.

    Mirrors the ``comp_lo_in`` pipeline in ``draw_new_workflow.py``:
    experiment / input → optional position normalisation → log10.

    Returns
    -------
    comp_df : pd.DataFrame
        Index = amino acids (21, property order),
        Columns = ``aa_location`` (int, 1-based),
        Values = log10(experiment_freq / input_freq).
    std_in : pd.DataFrame
        Reindexed raw input data (used for WT overlay info).
    """
    std_in, aa_in = _process_to_aa_freq(input_csv, start_codon_nt_1based,
                                        wt_treatment)
    _, aa_exp = _process_to_aa_freq(experiment_csv, start_codon_nt_1based,
                                    wt_treatment)

    comp_df = prep_hmap_compare_samples_aa_simple_divide(
        aa_in.copy(), aa_exp.copy(),
        logx='log10',
        wt_treatment=wt_treatment,
        normalize_by_position=normalize_by_position,
    )
    return comp_df, std_in


# ── QPainter heatmap widget ─────────────────────────────────────────

class AAComparisonHeatmapWidget(QWidget):
    """Interactive blue-white-red AA comparison heatmap drawn with QPainter.

    X-axis: aa_location (positions)
    Y-axis: 21 amino acids (property order)
    Values: log10(experiment / input), 0-centred
    """

    N_AAS = 21
    AA_LABELS = AA_ORDER_PROPERTY

    # Layout constants
    LEFT_MARGIN = 28
    TOP_MARGIN = 46       # extra room for TM brackets
    BOTTOM_MARGIN = 28    # room for x-axis tick labels
    RIGHT_MARGIN = 4

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._data = None          # 2-D numpy array (n_positions x 21)
        self._positions = []       # list of aa_location ints
        self._vmin = -2.0
        self._vmax = 2.0
        self._hover_pos = None     # (col_idx, row_idx)
        self._wt_sequence = ""     # 1-letter AA string for WT green dots
        self._brackets = []        # list of ints (TM bracket positions, AA-based 1-indexed)

    # ── public API ────────────────────────────────────────────────

    def set_data(self, comp_df: pd.DataFrame, vmin: float = -2.0,
                 vmax: float = 2.0):
        """Load comparison DataFrame (rows=AAs, cols=positions)."""
        if comp_df is None or comp_df.empty:
            self.clear_data()
            return
        self._positions = list(comp_df.columns)
        # Build matrix: (n_positions x n_aas) — each row is a position
        vals = comp_df.reindex(self.AA_LABELS).values.T  # (n_pos, 21)
        self._data = np.where(np.isfinite(vals), vals, np.nan)
        self._vmin = vmin
        self._vmax = vmax
        self.update()

    def clear_data(self):
        self._data = None
        self._positions = []
        self._hover_pos = None
        self.update()

    def set_wt_sequence(self, wt_aa: str):
        """Set the wild-type amino acid sequence for green-dot overlay."""
        self._wt_sequence = wt_aa
        self.update()

    def set_brackets(self, brackets: list):
        """Set TM bracket positions (AA 1-indexed, even count, pairs)."""
        self._brackets = brackets if brackets else []
        self.update()

    # ── color helpers ────────────────────────────────────────────

    @staticmethod
    def _value_to_color(val: float, vmin: float, vmax: float) -> QColor:
        """Map *val* in [vmin, vmax] to blue(neg)→white(0)→red(pos).

        Matches ``sns.diverging_palette(240, 10)`` approximately.
        """
        if np.isnan(val):
            return QColor(211, 211, 211)  # light-grey for NaN

        # Clamp to range
        clamped = max(vmin, min(val, vmax))

        if abs(vmax - vmin) < 1e-12:
            t = 0.0
        else:
            # t in [-1, 1]  where -1 = full blue, 0 = white, 1 = full red
            t = 2.0 * (clamped - vmin) / (vmax - vmin) - 1.0

        if t <= 0:
            # blue side:  white → blue as t goes from 0 → -1
            frac = -t  # 0..1
            r = int(255 * (1 - frac * 0.73))   # 255 → 69
            g = int(255 * (1 - frac * 0.73))   # 255 → 69
            b = 255
        else:
            # red side:  white → red as t goes from 0 → 1
            frac = t  # 0..1
            r = 255
            g = int(255 * (1 - frac * 0.78))   # 255 → 56
            b = int(255 * (1 - frac * 0.78))   # 255 → 56
        return QColor(r, g, b)

    # ── painting ──────────────────────────────────────────────────

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)

        w = self.width()
        h = self.height()

        if self._data is None or len(self._positions) == 0:
            p.setPen(QColor("#888"))
            p.drawText(QRect(0, 0, w, h), Qt.AlignCenter,
                       "No comparison data.\n"
                       "Set Input & Experiment tasks, then click 'Generate Quick Plot'.")
            p.end()
            return

        n_pos = len(self._positions)
        n_aa = self.N_AAS

        draw_w = w - self.LEFT_MARGIN - self.RIGHT_MARGIN
        draw_h = h - self.TOP_MARGIN - self.BOTTOM_MARGIN
        if draw_w <= 0 or draw_h <= 0:
            p.end()
            return

        cell_w = draw_w / n_pos
        cell_h = draw_h / n_aa

        # ── Scale bar (top, blue→white→red) ───────────────────
        bar_y = 2
        bar_h = 10
        bar_x0 = self.LEFT_MARGIN
        bar_w = min(250, draw_w)
        for bx in range(int(bar_w)):
            t_frac = bx / bar_w
            val = self._vmin + (self._vmax - self._vmin) * t_frac
            col = self._value_to_color(val, self._vmin, self._vmax)
            p.setPen(col)
            p.drawLine(int(bar_x0 + bx), bar_y,
                       int(bar_x0 + bx), bar_y + bar_h)

        small_font = QFont("Arial", 7)
        p.setFont(small_font)
        p.setPen(QColor("#000"))
        p.drawText(int(bar_x0 - 2), bar_y + bar_h + 10,
                   f"{self._vmin:.1f}")
        p.drawText(int(bar_x0 + bar_w / 2 - 6), bar_y + bar_h + 10, "0")
        p.drawText(int(bar_x0 + bar_w - 10), bar_y + bar_h + 10,
                   f"{self._vmax:.1f}")

        # ── Y-axis labels (amino acids) ──────────────────────────
        label_font = QFont("Courier New", max(6, int(cell_h * 0.8)))
        p.setFont(label_font)
        p.setPen(QColor("#000"))
        for j in range(n_aa):
            y = self.TOP_MARGIN + int(j * cell_h + cell_h * 0.85)
            p.drawText(2, y, self.AA_LABELS[j])

        # ── Heatmap cells ────────────────────────────────────────
        for ci in range(n_pos):
            x = self.LEFT_MARGIN + int(ci * cell_w)
            cw = max(1, int((ci + 1) * cell_w) - int(ci * cell_w))
            for cj in range(n_aa):
                y = self.TOP_MARGIN + int(cj * cell_h)
                ch_px = max(1, int((cj + 1) * cell_h) - int(cj * cell_h))
                val = self._data[ci, cj]
                col = self._value_to_color(val, self._vmin, self._vmax)
                p.fillRect(x, y, cw, ch_px, col)

        # ── WT green dots ────────────────────────────────────────
        if self._wt_sequence and len(self._positions) > 0:
            p.setRenderHint(QPainter.Antialiasing, True)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 160, 0))   # green
            for ci, pos in enumerate(self._positions):
                aa_idx_1based = pos  # aa_location is 1-based
                if 1 <= aa_idx_1based <= len(self._wt_sequence):
                    wt_aa = self._wt_sequence[aa_idx_1based - 1]
                    if wt_aa in self.AA_LABELS:
                        cj = self.AA_LABELS.index(wt_aa)
                        cx = self.LEFT_MARGIN + int((ci + 0.5) * cell_w)
                        cy = self.TOP_MARGIN + int((cj + 0.5) * cell_h)
                        radius = max(1, min(int(cell_w * 0.25), int(cell_h * 0.25)))
                        p.drawEllipse(cx - radius, cy - radius,
                                      radius * 2, radius * 2)
            p.setRenderHint(QPainter.Antialiasing, False)

        # ── X-axis tick labels ───────────────────────────────────
        if n_pos > 0:
            tick_font = QFont("Arial", 7)
            p.setFont(tick_font)
            p.setPen(QColor("#000"))
            # Choose tick step: prefer 10 but auto-widen if too dense
            min_px_per_tick = 25
            step = 10
            while step * cell_w < min_px_per_tick and step < n_pos:
                step *= 2
            bot_y = self.TOP_MARGIN + int(n_aa * cell_h)
            for ci, pos in enumerate(self._positions):
                if pos % step == 0:
                    x = self.LEFT_MARGIN + int((ci + 0.5) * cell_w)
                    p.drawText(x - 12, bot_y + 12, str(pos))

        # ── TM brackets at top ───────────────────────────────────
        if self._brackets and len(self._brackets) >= 2 and n_pos > 0:
            p.setPen(QColor(80, 80, 80))
            bracket_y = self.TOP_MARGIN - 6
            first_pos = self._positions[0]
            last_pos = self._positions[-1]
            for bi in range(0, len(self._brackets) - 1, 2):
                b_start = self._brackets[bi]
                b_end = self._brackets[bi + 1]
                if b_end < first_pos or b_start > last_pos:
                    continue
                ci_start = None
                ci_end = None
                for ci, pos in enumerate(self._positions):
                    if pos == b_start:
                        ci_start = ci
                    if pos == b_end:
                        ci_end = ci
                if ci_start is None or ci_end is None:
                    continue
                x1 = self.LEFT_MARGIN + int(ci_start * cell_w)
                x2 = self.LEFT_MARGIN + int((ci_end + 1) * cell_w)
                # Draw bracket: left-down, across, right-down
                tick_h = 4
                p.drawLine(x1, bracket_y, x1, bracket_y + tick_h)
                p.drawLine(x1, bracket_y, x2, bracket_y)
                p.drawLine(x2, bracket_y, x2, bracket_y + tick_h)

        # ── Highlight hovered cell ───────────────────────────────
        if self._hover_pos is not None:
            ci, cj = self._hover_pos
            x = self.LEFT_MARGIN + int(ci * cell_w)
            y = self.TOP_MARGIN + int(cj * cell_h)
            cw = max(1, int((ci + 1) * cell_w) - int(ci * cell_w))
            ch_px = max(1, int((cj + 1) * cell_h) - int(cj * cell_h))
            p.setBrush(Qt.NoBrush)
            p.setPen(QColor("#000"))
            p.drawRect(x, y, cw, ch_px)

        p.end()

    # ── hover / tooltip ───────────────────────────────────────────

    def mouseMoveEvent(self, event):
        if self._data is None:
            return
        pos = event.position() if hasattr(event, 'position') else event.pos()
        mx, my = pos.x(), pos.y()

        n_pos = len(self._positions)
        n_aa = self.N_AAS
        draw_w = self.width() - self.LEFT_MARGIN - self.RIGHT_MARGIN
        draw_h = self.height() - self.TOP_MARGIN - self.BOTTOM_MARGIN
        if draw_w <= 0 or draw_h <= 0:
            return

        cell_w = draw_w / n_pos
        cell_h = draw_h / n_aa

        ci = int((mx - self.LEFT_MARGIN) / cell_w) if cell_w > 0 else -1
        cj = int((my - self.TOP_MARGIN) / cell_h) if cell_h > 0 else -1

        if 0 <= ci < n_pos and 0 <= cj < n_aa:
            old = self._hover_pos
            self._hover_pos = (ci, cj)
            if old != self._hover_pos:
                self.update()

            aa = self.AA_LABELS[cj]
            loc = self._positions[ci]
            val = self._data[ci, cj]
            if np.isnan(val):
                val_str = "NaN"
            else:
                val_str = f"{val:.4f}"
            tip = (f"Position: {loc}\n"
                   f"Amino Acid: {aa}\n"
                   f"log10(exp/input): {val_str}")
            gpos = (event.globalPosition().toPoint()
                    if hasattr(event, 'globalPosition')
                    else event.globalPos())
            QToolTip.showText(gpos, tip, self)
        else:
            if self._hover_pos is not None:
                self._hover_pos = None
                self.update()
            QToolTip.hideText()

    def leaveEvent(self, event):
        if self._hover_pos is not None:
            self._hover_pos = None
            self.update()
        QToolTip.hideText()
