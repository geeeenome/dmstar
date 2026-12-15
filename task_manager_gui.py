# -*- coding: utf-8 -*-
"""PySide6 GUI for the DMS All-in-One task manager.

Launch with:
    python task_manager_gui.py

Requires: PySide6, psutil (optional but recommended)
    pip install PySide6 psutil
"""

__version__ = "0.19.1"

import re
import sys
import os
import csv
import math
import time
import threading
import subprocess as sp
from pathlib import Path
from collections import OrderedDict

import numpy as np
import yaml

from main_workflow import __version__ as __project_version__
from task_manager_core import __version__ as __tmanager_version__

# Composite version: project_version + task manager component version
__composite_version__ = f"{__project_version__}_tmanager_v{__tmanager_version__}"

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QTableWidget, QTableWidgetItem, QHeaderView,
    QTabWidget, QTextEdit, QFormLayout, QLabel, QPushButton,
    QToolBar, QFileDialog, QDialog, QDialogButtonBox,
    QLineEdit, QSpinBox, QGroupBox, QMenu, QGridLayout,
    QProgressBar, QStatusBar, QMessageBox, QStyle,
    QAbstractItemView, QStyledItemDelegate, QStyleOptionProgressBar,
    QScrollArea, QComboBox, QCheckBox, QToolTip, QSizePolicy,
    QListWidget, QListWidgetItem,
)
from PySide6.QtCore import Qt, QTimer, Signal, QObject, QPoint, QRect, QThread, QEvent
from PySide6.QtGui import QAction, QFont, QColor, QIcon, QPainter, QImage, QPixmap, QLinearGradient

from task_manager_core import (
    TaskQueue, TaskDefinition, TaskStatus,
    load_task_definitions_from_csv, save_task_definitions_to_csv,
    save_queue_results_to_csv, load_queue_results_from_csv,
    RESULT_CSV_FIELDS,
    HAS_PSUTIL,
    core_prerun_checks,
    PreRunCheckResult,
    _load_yaml_config,
    update_session_status,
    finalize_session_log,
)
from task_manager_downstream_generator import (
    generate_downstream_scripts, generate_hgvs_csv,
    SURF4_STORED_BRACKETS,
)
from task_manager_quick_heatmap import compute_aa_comparison, AAComparisonHeatmapWidget

# ── Codon-to-amino-acid table ─────────────────────────────────────────
from codon_analysis_util import CODON_TO_AA_3LETTER as CODON_TO_AA, AA_3TO1

# ── modes classification  ─────────────────────────
from config import STABLE_OV_MODES, STABLE_ALN_MODES, STABLE_CDN_MODES
from config import EXPERIMENTAL_ALN_MODES, EXPERIMENTAL_OV_MODES, EXPERIMENTAL_INPUT_MODES
from config import STABLE_INPUT_MODES
from config import Config, VALID_OV_MODES, VALID_ALN_MODES, VALID_CDN_MODES
from dataclasses import fields as dataclass_fields


# ── Color scheme ────────────────────────────────────────────────────

STATUS_COLORS = {
    TaskStatus.QUEUED:    QColor("#888888"),
    TaskStatus.RUNNING:   QColor("#2196F3"),
    TaskStatus.COMPLETED: QColor("#4CAF50"),
    TaskStatus.FAILED:    QColor("#F44336"),
    TaskStatus.STOPPED:   QColor("#FF9800"),
    TaskStatus.SKIPPED:   QColor("#9C27B0"),
    TaskStatus.IMPORTED:  QColor("#00897B"),
}

# ── Mode abbreviation maps ──────────────────────────────────────────
# One uppercase letter per mode value.  Used in the compact "Modes" column.

INPUT_MODE_ABBR = {
    'fastq':              'F',
    'fastq_merged':       'M',
    'fastq_paired_list':  'L',
    'sam':                'S',
    'fastq_file_block':   'B',
    'fastq_list_block':   'K',
    'fastq_pair_allgpu':  'G',
    'fastq_pair_list_allgpu': 'H',
}

OV_MODE_ABBR = {
    'numba_cpu':        'C',
    'numba_cpu_batch':  'B',
    'numba_gpu':        'G',
}

ALN_MODE_ABBR = {
    'mappy':         'M',
    'minimap':       'I',
    'gpu_minimap':   'U',
}

CDN_MODE_ABBR = {
    'numba_cpu':       'C',
    'numba_cpu_para':  'A',
    'numba_gpu':       'G',
}


# ── Progress-bar delegate for QTableWidget ───────────────────────────

class ProgressBarDelegate(QStyledItemDelegate):
    """Draws a native-looking progress bar inside a table cell."""

    def paint(self, painter, option, index):
        progress = index.data(Qt.UserRole)
        if progress is None:
            super().paint(painter, option, index)
            return

        current, total = progress
        opt = QStyleOptionProgressBar()
        opt.rect = option.rect.adjusted(2, 2, -2, -2)
        opt.minimum = 0
        opt.maximum = max(total, 1)
        opt.progress = current
        if total > 0:
            pct = min(current / total, 1.0)
            opt.text = f"{pct*100:.1f}%"
        else:
            opt.text = ""
        opt.textVisible = True

        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.CE_ProgressBar, opt, painter)



def _make_selectable_label(text: str = "-") -> QLabel:
    """Create a QLabel whose text can be selected and copied."""
    lbl = QLabel(text)
    lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
    lbl.setWordWrap(True)
    return lbl


class NoWheelComboBox(QComboBox):
    """QComboBox that ignores mouse wheel events unless its popup is open.

    Also uses ClickFocus so it doesn't receive focus from hover/scroll.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.ClickFocus)

    def wheelEvent(self, event):
        try:
            popup_open = self.view().isVisible()
        except Exception:
            popup_open = False
        # Only allow wheel to change selection when the popup is visible.
        if popup_open:
            super().wheelEvent(event)
        else:
            event.ignore()


class _PathEditorDialog(QDialog):
    """Modal dialog with a text field + Browse button for editing a file/folder path."""

    def __init__(self, parent, title: str, current_path: str,
                 mode: str = "file", file_filter: str = "",
                 start_dir: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(550)
        self.setModal(True)
        self._mode = mode
        self._file_filter = file_filter
        self._start_dir = start_dir

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Path:"))

        row = QHBoxLayout()
        self._path_edit = QLineEdit(current_path)
        row.addWidget(self._path_edit, 1)
        btn_browse = QPushButton("Browse...")
        btn_browse.setFixedWidth(90)
        btn_browse.clicked.connect(self._browse)
        row.addWidget(btn_browse)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse(self):
        start = self._start_dir or os.path.dirname(self._path_edit.text()) or "."
        if self._mode == "folder":
            result = QFileDialog.getExistingDirectory(self, "Select Folder", start)
        else:
            result, _ = QFileDialog.getOpenFileName(
                self, "Select File", start, self._file_filter)
        if result:
            self._path_edit.setText(result)

    def selected_path(self) -> str:
        return self._path_edit.text().strip()


class _ImportRunFolderDialog(QDialog):
    """Persistent modal dialog for importing tasks from run folders.

    Stays open so the user can import multiple folders in succession.
    Emits ``task_added(folder_path, task_name, config_yaml_path)`` for each
    successfully validated import.
    """

    task_added = Signal(str, str, str)  # folder, task_name, config_yaml

    def __init__(self, parent, start_dir: str = "."):
        super().__init__(parent)
        self.setWindowTitle("Import Task from Run Folder")
        self.setMinimumWidth(620)
        self.setModal(True)
        self._last_dir = start_dir

        layout = QVBoxLayout(self)

        # ── Folder path row ──────────────────────────────────────
        layout.addWidget(QLabel("Run Folder Path:"))
        folder_row = QHBoxLayout()
        self._folder_edit = QLineEdit()
        self._folder_edit.setPlaceholderText("Select or paste a completed run folder path...")
        folder_row.addWidget(self._folder_edit, 1)
        btn_browse = QPushButton("Browse...")
        btn_browse.setFixedWidth(90)
        btn_browse.clicked.connect(self._browse_folder)
        folder_row.addWidget(btn_browse)
        layout.addLayout(folder_row)

        # ── Task name row ────────────────────────────────────────
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Task Name:"))
        self._name_edit = QLineEdit()
        self._name_edit.setPlaceholderText("Auto-populated from folder; edit as desired")
        name_row.addWidget(self._name_edit, 1)
        layout.addLayout(name_row)

        # ── Status message ───────────────────────────────────────
        self._status_label = QLabel("")
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        # ── Buttons ──────────────────────────────────────────────
        btn_row = QHBoxLayout()
        self._btn_add = QPushButton("Add to List")
        self._btn_add.setStyleSheet("font-weight: bold; padding: 6px;")
        self._btn_add.clicked.connect(self._on_add)
        btn_row.addWidget(self._btn_add)
        btn_cancel = QPushButton("Close")
        btn_cancel.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        # Auto-populate task name when folder path changes
        self._folder_edit.textChanged.connect(self._on_folder_changed)

    def _browse_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Run Folder", self._last_dir or ".")
        if folder:
            self._folder_edit.setText(folder)
            self._last_dir = os.path.dirname(folder)

    def _on_folder_changed(self, text: str):
        folder = text.strip()
        if folder:
            self._name_edit.setText(os.path.basename(folder))
        self._status_label.setText("")

    def _on_add(self):
        folder = self._folder_edit.text().strip()
        task_name = self._name_edit.text().strip()

        if not folder:
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText("Please select a run folder.")
            return
        if not os.path.isdir(folder):
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText(f"Folder does not exist:\n{folder}")
            return
        if not task_name:
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText("Task name cannot be empty.")
            return

        # Check sentinel
        sentinel = os.path.join(folder, "program exit normally")
        if not os.path.isfile(sentinel):
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText(
                "Cannot import: 'program exit normally' not found.\n"
                "This run may not have completed successfully.")
            return

        # Find config_final_*.yaml
        config_yaml = ""
        try:
            for fn in os.listdir(folder):
                if fn.startswith("config_final_") and fn.endswith(".yaml"):
                    config_yaml = os.path.join(folder, fn)
                    break
        except OSError:
            pass
        if not config_yaml:
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText(f"No config_final_*.yaml found in:\n{folder}")
            return

        cfg = _load_yaml_config(config_yaml)
        if not cfg:
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText(f"Failed to parse YAML:\n{config_yaml}")
            return

        # Check benchmark_try_first_batches
        bench = cfg.get("benchmark_try_first_batches", 0)
        if bench and int(bench) != 0:
            self._status_label.setStyleSheet("color: red; font-weight: bold;")
            self._status_label.setText(
                f"benchmark_try_first_batches = {bench} (not 0).\n"
                f"This appears to be a benchmark/test run. Import aborted.")
            return

        # All checks passed — emit signal and show success
        self.task_added.emit(folder, task_name, config_yaml)
        self._status_label.setStyleSheet("color: green; font-weight: bold;")
        self._status_label.setText(
            f"Added successfully: {task_name}\n"
            f"({os.path.basename(folder)})")


# ── Table column indices ─────────────────────────────────────────────
# Editable columns (before queue starts): NAME, CONFIG, OUTDIR, R1, R2
# Non-editable / auto columns: INDEX, STATUS, PROGRESS, ELAPSED, RUNDIR

COL_INDEX    = 0
COL_NAME     = 1
COL_CONFIG   = 2
COL_INPUT    = 3
COL_MODES    = 4
COL_OUTDIR   = 5
COL_R1       = 6
COL_R2       = 7
COL_STATUS   = 8
COL_PROGRESS = 9
COL_ETA      = 10
COL_SPEED    = 11
COL_MEMORY   = 12
COL_RUNDIR   = 13
NUM_COLS     = 14

# Columns that are user-editable before queue starts
EDITABLE_COLS = {COL_NAME, COL_CONFIG, COL_OUTDIR, COL_R1, COL_R2}

# Valid input_mode choices for the per-task dropdown
INPUT_MODE_CHOICES = [
    "(follow yaml)",
    "fastq",
    "fastq_merged",
    "fastq_paired_list",
    "sam",
    "fastq_file_block",
    "fastq_list_block",
    "fastq_pair_allgpu",
    "fastq_pair_list_allgpu",
]

HEADER_LABELS = [
    "#", "Task Name", "Config YAML", "Input", "Modes", "Output Dir",
    "R1 File", "R2 File", "Status", "Progress", "ETA", "Speed", "Memory", "Run Folder",
]



# ── Codon Heatmap Widget ─────────────────────────────────────────────

class CodonHeatmapWidget(QWidget):
    """Custom-painted interactive heatmap of codon counts.

    X-axis: codon_location (from CSV rows)
    Y-axis: 64 codons (columns AAA..GGG)
    Color: log-scaled  white → yellow → red
    """

    CODON_COLS = [
        'AAA','AAT','AAC','AAG','ATA','ATT','ATC','ATG',
        'ACA','ACT','ACC','ACG','AGA','AGT','AGC','AGG',
        'TAA','TAT','TAC','TAG','TTA','TTT','TTC','TTG',
        'TCA','TCT','TCC','TCG','TGA','TGT','TGC','TGG',
        'CAA','CAT','CAC','CAG','CTA','CTT','CTC','CTG',
        'CCA','CCT','CCC','CCG','CGA','CGT','CGC','CGG',
        'GAA','GAT','GAC','GAG','GTA','GTT','GTC','GTG',
        'GCA','GCT','GCC','GCG','GGA','GGT','GGC','GGG',
    ]
    N_CODONS = 64

    # Layout constants
    LEFT_MARGIN = 42   # space for Y-axis codon labels
    TOP_MARGIN = 36    # space for scale bar + X-axis labels
    BOTTOM_MARGIN = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._data = None          # 2-D numpy array  (n_positions x 64)
        self._positions = []       # list of codon_location strings
        self._log_data = None      # log1p transformed
        self._vmax = 1.0
        self._hover_pos = None     # (col_idx, row_idx) under cursor

    # ── data loading ──────────────────────────────────────────────
    def load_csv(self, csv_path: str):
        """Read result_mutation_summary.csv and set data."""
        try:
            with open(csv_path, newline='') as f:
                reader = csv.DictReader(f)
                positions = []
                rows = []
                for rec in reader:
                    positions.append(rec.get('codon_location', ''))
                    row = []
                    for c in self.CODON_COLS:
                        try:
                            row.append(int(rec.get(c, 0)))
                        except (ValueError, TypeError):
                            row.append(0)
                    rows.append(row)
            if not rows:
                return
            self._positions = positions
            self._data = np.array(rows, dtype=np.float64)    # (n_pos, 64)
            self._log_data = np.log1p(self._data)
            self._vmax = float(self._log_data.max()) if self._log_data.max() > 0 else 1.0
            self.update()
        except Exception:
            pass  # file not ready yet — ignore

    def clear_data(self):
        self._data = None
        self._log_data = None
        self._positions = []
        self._vmax = 1.0
        self.update()

    # ── color helpers ────────────────────────────────────────────
    @staticmethod
    def _value_to_color(t: float) -> QColor:
        """Map t in [0,1] to white(0)→yellow(0.5)→red(1)."""
        if t <= 0:
            return QColor(255, 255, 255)
        if t <= 0.5:
            s = t / 0.5
            r = 255
            g = 255
            b = int(255 * (1 - s))
            return QColor(r, g, b)
        s = (t - 0.5) / 0.5
        r = 255
        g = int(255 * (1 - s))
        b = 0
        return QColor(r, g, b)

    # ── painting ──────────────────────────────────────────────────
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)

        w = self.width()
        h = self.height()

        if self._log_data is None or len(self._positions) == 0:
            p.setPen(QColor("#888"))
            p.drawText(QRect(0, 0, w, h), Qt.AlignCenter, "No data loaded")
            p.end()
            return

        n_pos = len(self._positions)
        n_cod = self.N_CODONS

        draw_w = w - self.LEFT_MARGIN
        draw_h = h - self.TOP_MARGIN - self.BOTTOM_MARGIN
        if draw_w <= 0 or draw_h <= 0:
            p.end()
            return

        cell_w = draw_w / n_pos
        cell_h = draw_h / n_cod

        # ── Scale bar (top, aligned with heatmap) ─────────────
        bar_y = 2
        bar_h = 10
        bar_x0 = self.LEFT_MARGIN
        bar_w = min(200, draw_w)
        for bx in range(int(bar_w)):
            t = bx / bar_w
            col = self._value_to_color(t)
            p.setPen(col)
            p.drawLine(int(bar_x0 + bx), bar_y, int(bar_x0 + bx), bar_y + bar_h)
        # Labels
        small_font = QFont("Arial", 7)
        p.setFont(small_font)
        p.setPen(QColor("#000"))
        p.drawText(int(bar_x0 - 2), bar_y + bar_h + 10, "0")
        if self._data is not None:
            max_raw = int(self._data.max())
            # Median value (non-zero entries)
            nz = self._data[self._data > 0]
            if nz.size > 0:
                med_raw = int(np.median(nz))
                p.drawText(int(bar_x0 + bar_w / 2 - 8), bar_y + bar_h + 10, str(med_raw))
            p.drawText(int(bar_x0 + bar_w - 10), bar_y + bar_h + 10, str(max_raw))

        # ── Y-axis labels (codons) ───────────────────────────
        label_font = QFont("Courier New", max(6, int(cell_h * 0.8)))
        p.setFont(label_font)
        p.setPen(QColor("#000"))
        # Draw every codon if space allows, else every 4th
        step = 1 if cell_h >= 8 else (4 if cell_h >= 2 else 8)
        for j in range(0, n_cod, step):
            y = self.TOP_MARGIN + int(j * cell_h + cell_h * 0.8)
            p.drawText(2, y, self.CODON_COLS[j])

        # ── Heatmap cells ────────────────────────────────────
        for ci in range(n_pos):
            x = self.LEFT_MARGIN + int(ci * cell_w)
            cw = max(1, int((ci + 1) * cell_w) - int(ci * cell_w))
            for cj in range(n_cod):
                y = self.TOP_MARGIN + int(cj * cell_h)
                ch_px = max(1, int((cj + 1) * cell_h) - int(cj * cell_h))
                t = self._log_data[ci, cj] / self._vmax if self._vmax > 0 else 0
                col = self._value_to_color(t)
                p.fillRect(x, y, cw, ch_px, col)

        # Highlight hovered cell
        if self._hover_pos is not None:
            ci, cj = self._hover_pos
            x = self.LEFT_MARGIN + int(ci * cell_w)
            y = self.TOP_MARGIN + int(cj * cell_h)
            cw = max(1, int((ci + 1) * cell_w) - int(ci * cell_w))
            ch_px = max(1, int((cj + 1) * cell_h) - int(cj * cell_h))
            p.setPen(QColor("#000"))
            p.drawRect(x, y, cw, ch_px)

        p.end()

    # ── hover / tooltip ───────────────────────────────────────
    def mouseMoveEvent(self, event):
        if self._log_data is None:
            return
        pos = event.position() if hasattr(event, 'position') else event.pos()
        mx, my = pos.x(), pos.y()

        n_pos = len(self._positions)
        n_cod = self.N_CODONS
        draw_w = self.width() - self.LEFT_MARGIN
        draw_h = self.height() - self.TOP_MARGIN - self.BOTTOM_MARGIN
        if draw_w <= 0 or draw_h <= 0:
            return

        cell_w = draw_w / n_pos
        cell_h = draw_h / n_cod

        ci = int((mx - self.LEFT_MARGIN) / cell_w) if cell_w > 0 else -1
        cj = int((my - self.TOP_MARGIN) / cell_h) if cell_h > 0 else -1

        if 0 <= ci < n_pos and 0 <= cj < n_cod:
            old = self._hover_pos
            self._hover_pos = (ci, cj)
            if old != self._hover_pos:
                self.update()

            codon = self.CODON_COLS[cj]
            aa = CODON_TO_AA.get(codon, '?')
            loc = self._positions[ci]
            raw_val = int(self._data[ci, cj]) if self._data is not None else 0
            tip = f"Position: {loc}\nCodon: {codon} ({aa})\nCount: {raw_val:,}"
            QToolTip.showText(event.globalPosition().toPoint()
                              if hasattr(event, 'globalPosition')
                              else event.globalPos(), tip, self)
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


class CodonDepthBarWidget(QWidget):
    """Bar chart showing per-position total depth (sum of all 64 codons).

    X-axis aligned with the heatmap above (same LEFT_MARGIN, same column widths).
    Y-axis: 0 → max depth, with a few tick labels.
    """

    LEFT_MARGIN = CodonHeatmapWidget.LEFT_MARGIN  # keep aligned
    RIGHT_MARGIN = 4
    TOP_MARGIN = 4
    BOTTOM_MARGIN = 2
    MIN_DRAW_HEIGHT = 20  # below this, show "no space" message

    BAR_COLOR = QColor("#4682B4")  # steel-blue bars

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self._depths = None       # 1-D numpy array (n_positions,)
        self._positions = []      # list of codon_location strings
        self._max_depth = 1
        self._hover_idx = -1      # position index under cursor

    def set_data(self, data_2d, positions):
        """Set bar data from the heatmap's 2-D array (n_pos x 64)."""
        if data_2d is None or len(positions) == 0:
            self._depths = None
            self._positions = []
            self._max_depth = 1
            self.update()
            return
        self._depths = data_2d.sum(axis=1)  # sum across 64 codons
        self._positions = positions
        self._max_depth = max(float(self._depths.max()), 1)
        self.update()

    def clear_data(self):
        self._depths = None
        self._positions = []
        self._max_depth = 1
        self._hover_idx = -1
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)

        w = self.width()
        h = self.height()

        if self._depths is None or len(self._positions) == 0:
            p.setPen(QColor("#888"))
            p.drawText(QRect(0, 0, w, h), Qt.AlignCenter, "No depth data")
            p.end()
            return

        n_pos = len(self._positions)
        draw_w = w - self.LEFT_MARGIN - self.RIGHT_MARGIN
        draw_h = h - self.TOP_MARGIN - self.BOTTOM_MARGIN
        if draw_w <= 0 or draw_h < self.MIN_DRAW_HEIGHT:
            p.setPen(QColor("#888"))
            p.drawText(QRect(0, 0, w, h), Qt.AlignCenter,
                       "No space for depth bar graph")
            p.end()
            return

        cell_w = draw_w / n_pos

        # Y-axis ticks (0, mid, max)
        small_font = QFont("Arial", 7)
        p.setFont(small_font)
        p.setPen(QColor("#000"))
        max_d = int(self._max_depth)
        p.drawText(2, self.TOP_MARGIN + 8, f"{max_d:,}")
        mid_d = max_d // 2
        if draw_h >= 40 and mid_d > 0:
            mid_y = self.TOP_MARGIN + int(draw_h * 0.5)
            p.drawText(2, mid_y + 4, f"{mid_d:,}")
        p.drawText(2, self.TOP_MARGIN + draw_h, "0")

        # Y-axis line
        p.setPen(QColor("#ccc"))
        p.drawLine(self.LEFT_MARGIN, self.TOP_MARGIN,
                   self.LEFT_MARGIN, self.TOP_MARGIN + draw_h)

        # Bars
        for ci in range(n_pos):
            x = self.LEFT_MARGIN + int(ci * cell_w)
            bw = max(1, int((ci + 1) * cell_w) - int(ci * cell_w))
            frac = self._depths[ci] / self._max_depth if self._max_depth > 0 else 0
            bar_h = int(draw_h * frac)
            bar_y = self.TOP_MARGIN + draw_h - bar_h

            color = QColor("#FF8C00") if ci == self._hover_idx else self.BAR_COLOR
            p.fillRect(x, bar_y, bw, bar_h, color)

        p.end()

    def mouseMoveEvent(self, event):
        if self._depths is None:
            return
        pos = event.position() if hasattr(event, 'position') else event.pos()
        mx = pos.x()

        n_pos = len(self._positions)
        draw_w = self.width() - self.LEFT_MARGIN - self.RIGHT_MARGIN
        if draw_w <= 0 or n_pos == 0:
            return
        cell_w = draw_w / n_pos
        ci = int((mx - self.LEFT_MARGIN) / cell_w) if cell_w > 0 else -1

        if 0 <= ci < n_pos:
            old = self._hover_idx
            self._hover_idx = ci
            if old != ci:
                self.update()
            depth = int(self._depths[ci])
            loc = self._positions[ci]
            tip = f"Position: {loc}\nDepth: {depth:,}"
            QToolTip.showText(event.globalPosition().toPoint()
                              if hasattr(event, 'globalPosition')
                              else event.globalPos(), tip, self)
        else:
            if self._hover_idx >= 0:
                self._hover_idx = -1
                self.update()
            QToolTip.hideText()

    def leaveEvent(self, event):
        if self._hover_idx >= 0:
            self._hover_idx = -1
            self.update()
        QToolTip.hideText()


# ── GZ Unzip Worker Thread ──────────────────────────────────────────

class _GzUnzipWorker(QThread):
    """Background thread that decompresses .gz files using pigz or gzip."""

    progress = Signal(str, int, int)  # (message, files_done, files_total)
    finished_ok = Signal(list, list)  # (generated file paths, failed src paths)
    error = Signal(str)               # error message (only for cancellation)

    def __init__(self, gz_files: list, dest_paths: list):
        super().__init__()
        self._gz_files = gz_files      # source .gz paths
        self._dest_paths = dest_paths  # corresponding output paths
        self._cancel = threading.Event()

    def request_cancel(self):
        self._cancel.set()

    def run(self):
        import gzip as _gzip
        import shutil
        total = len(self._gz_files)
        generated = []
        failed = []
        for idx, (src, dst) in enumerate(zip(self._gz_files, self._dest_paths)):
            if self._cancel.is_set():
                self.error.emit("Unzip cancelled by user.")
                return
            self.progress.emit(
                f"  [{idx+1}/{total}] {os.path.basename(src)} -> {os.path.basename(dst)}",
                idx, total)
            try:
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with _gzip.open(src, 'rb') as f_in, open(dst, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
                generated.append(dst)
            except Exception as e:
                self.progress.emit(
                    f"  ✗ FAILED: {os.path.basename(src)}: {e}", idx, total)
                failed.append(src)
                # Remove partially written file
                try:
                    if os.path.exists(dst):
                        os.remove(dst)
                except OSError:
                    pass
        self.progress.emit(
            f"  Done: {len(generated)} succeeded, {len(failed)} failed out of {total}.",
            total, total)
        self.finished_ok.emit(generated, failed)



# ── Dry-Run Worker Thread ────────────────────────────────────────────

class _DryRunWorker(QThread):
    """Background thread that runs --dry_run for each task sequentially."""

    output_line = Signal(str)          # one line of output text
    finished = Signal()                # all tasks done (or stopped)

    def __init__(self, commands: list, python_exec: str, working_dir: str):
        """
        Args:
            commands: list of (task_name, cmd_list) tuples
            python_exec: path to python executable
            working_dir: cwd for subprocesses
        """
        super().__init__()
        self._commands = commands
        self._python_exec = python_exec
        self._working_dir = working_dir
        self._stop = threading.Event()

    def request_stop(self):
        self._stop.set()

    def run(self):
        total = len(self._commands)
        for idx, (task_name, cmd) in enumerate(self._commands):
            if self._stop.is_set():
                self.output_line.emit(f"\n--- Dry run stopped by user after {idx} of {total} tasks ---\n")
                break
            self.output_line.emit(f"\n  ({idx+1} of {total}) Task: {task_name}")
            self.output_line.emit("-" * 70)
            try:
                result = sp.run(
                    cmd, capture_output=True, text=True,
                    cwd=self._working_dir, timeout=30,
                )
                if result.stdout:
                    for line in result.stdout.rstrip('\n').split('\n'):
                        self.output_line.emit(line)
                if result.stderr:
                    for line in result.stderr.rstrip('\n').split('\n'):
                        self.output_line.emit(line)
            except Exception as e:
                self.output_line.emit(f"  ERROR running dry-run: {e}")
        else:
            self.output_line.emit(f"\n{'='*70}")
            self.output_line.emit(f"  Dry run complete for all {total} task(s). No files were created.")
            self.output_line.emit(f"{'='*70}")
        self.finished.emit()


# ── Config Editor Dialog ─────────────────────────────────────────────

# Fields that should use dropdown menus for mode selection
_MODE_FIELD_OPTIONS = {
    'input_mode': ['fastq', 'fastq_merged', 'fastq_paired_list', 'sam',
                   'fastq_file_block', 'fastq_list_block',
                   'fastq_pair_allgpu', 'fastq_pair_list_allgpu'],
    'ov_mode': sorted(VALID_OV_MODES),
    'aln_mode': sorted(VALID_ALN_MODES),
    'codon_anl_mode': sorted(VALID_CDN_MODES),
}

# Sentinel for "(Empty)" — means the key should be omitted from YAML
_EMPTY_SENTINEL = "(Empty)"


class ConfigEditorDialog(QDialog):
    """Modal dialog for interactive YAML config editing.

    Three-column layout:
      Left:   Config key names (from Config dataclass)
      Middle: Editable values (loaded from YAML)
      Right:  Default values from config.py
    """

    def __init__(self, parent, yaml_path: str):
        super().__init__(parent)
        self.setWindowTitle("Edit config.yaml")
        self.setMinimumSize(900, 600)
        self.setModal(True)

        self._yaml_path = yaml_path
        self._widgets: dict[str, QWidget] = {}  # field_name -> editor widget
        self._default_labels: dict[str, QLabel] = {}  # field_name -> default label

        # Get Config dataclass field info with custom ordering:
        # 1. Input paths, 2. Template, 3. Output, 4. Modes, 5. Rest, 6. unstable_exp_mode last
        _PRIORITY_ORDER = [
            'r1_file_path', 'r2_file_path', 'r1_list_path', 'r2_list_path', 'sam_file_path',
            'template_file_path',
            'base_output_dir',
            'input_mode', 'ov_mode', 'aln_mode', 'codon_anl_mode',
        ]
        _LAST_FIELDS = ['unstable_exp_mode']

        _cfg_defaults = Config()
        _all_fields = []
        for f in dataclass_fields(Config):
            default_val = getattr(_cfg_defaults, f.name)
            _all_fields.append((f.name, f.type, default_val))

        # Build ordered list
        _priority_set = set(_PRIORITY_ORDER)
        _last_set = set(_LAST_FIELDS)
        self._field_info = []
        # First: priority fields in specified order
        for name in _PRIORITY_ORDER:
            for item in _all_fields:
                if item[0] == name:
                    self._field_info.append(item)
                    break
        # Middle: everything else except priority and last
        for item in _all_fields:
            if item[0] not in _priority_set and item[0] not in _last_set:
                self._field_info.append(item)
        # Last: unstable_exp_mode
        for name in _LAST_FIELDS:
            for item in _all_fields:
                if item[0] == name:
                    self._field_info.append(item)
                    break

        self._build_ui()
        self._load_from_yaml(yaml_path)

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        # ── Top: current yaml path ──
        path_row = QHBoxLayout()
        path_row.addWidget(QLabel("Config YAML:"))
        self._lbl_yaml_path = QLabel(self._yaml_path or "(none)")
        self._lbl_yaml_path.setStyleSheet("font-weight: bold;")
        self._lbl_yaml_path.setTextInteractionFlags(Qt.TextSelectableByMouse)
        path_row.addWidget(self._lbl_yaml_path, 1)
        main_layout.addLayout(path_row)

        # ── Button row ──
        btn_row = QHBoxLayout()
        btn_load = QPushButton("Load from YAML")
        btn_load.clicked.connect(self._on_load_yaml)
        btn_row.addWidget(btn_load)
        btn_save = QPushButton("Save to YAML")
        btn_save.clicked.connect(self._on_save_yaml)
        btn_row.addWidget(btn_save)
        btn_row.addStretch()
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.reject)
        btn_row.addWidget(btn_close)
        main_layout.addLayout(btn_row)

        # ── Three-column area (scrollable) ──
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_widget = QWidget()
        grid = QGridLayout(scroll_widget)
        grid.setColumnStretch(0, 2)  # key names
        grid.setColumnStretch(1, 3)  # editable values
        grid.setColumnStretch(2, 2)  # defaults

        # Header row
        hdr_key = QLabel("Config Key")
        hdr_key.setStyleSheet("font-weight: bold;")
        hdr_val = QLabel("Value")
        hdr_val.setStyleSheet("font-weight: bold;")
        hdr_def = QLabel("Default")
        hdr_def.setStyleSheet("font-weight: bold;")
        grid.addWidget(hdr_key, 0, 0)
        grid.addWidget(hdr_val, 0, 1)
        grid.addWidget(hdr_def, 0, 2)

        for row_idx, (name, ftype, default_val) in enumerate(self._field_info, start=1):
            # Left column: key name
            key_lbl = QLabel(name)
            grid.addWidget(key_lbl, row_idx, 0)

            # Middle column: editable widget
            widget = self._create_editor_widget(name, ftype, default_val)
            self._widgets[name] = widget
            grid.addWidget(widget, row_idx, 1)

            # Right column: default value
            if default_val is None:
                def_text = "(None)"
            else:
                def_text = str(default_val)
            def_lbl = QLabel(def_text)
            def_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self._default_labels[name] = def_lbl
            grid.addWidget(def_lbl, row_idx, 2)

        scroll.setWidget(scroll_widget)
        main_layout.addWidget(scroll, 1)

    def _create_editor_widget(self, name: str, ftype, default_val) -> QWidget:
        """Create the appropriate editor widget for a config field."""
        # Mode fields -> dropdown
        if name in _MODE_FIELD_OPTIONS:
            combo = QComboBox()
            combo.addItem(_EMPTY_SENTINEL)
            for opt in _MODE_FIELD_OPTIONS[name]:
                combo.addItem(opt)
            combo.currentIndexChanged.connect(lambda _, n=name: self._on_value_changed(n))
            return combo

        # Bool fields -> dropdown with (Empty), True, False
        if ftype == 'bool' or ftype is bool or 'bool' in str(ftype):
            combo = QComboBox()
            combo.addItem(_EMPTY_SENTINEL)
            combo.addItem("True")
            combo.addItem("False")
            combo.currentIndexChanged.connect(lambda _, n=name: self._on_value_changed(n))
            return combo

        # All other fields -> text edit
        line_edit = QLineEdit()
        # Custom placeholder for path fields that task_manager overrides
        _OVERRIDE_PLACEHOLDER_FIELDS = {
            'r1_file_path', 'r2_file_path', 'r1_list_path', 'r2_list_path', 'base_output_dir',
        }
        if name in _OVERRIDE_PLACEHOLDER_FIELDS:
            line_edit.setPlaceholderText("(Empty, but task_manager will override)")
        else:
            line_edit.setPlaceholderText("(Empty)")
        line_edit.textChanged.connect(lambda _, n=name: self._on_value_changed(n))
        return line_edit

    def _on_value_changed(self, field_name: str):
        """Update the default column styling when a value is set.

        Bold the default label when the middle column is EMPTY (meaning
        the default value is what will actually be used at runtime).
        """
        widget = self._widgets[field_name]
        def_lbl = self._default_labels[field_name]

        # Determine whether the middle column is empty (no user override)
        is_empty = False
        if isinstance(widget, QComboBox):
            is_empty = (widget.currentText() == _EMPTY_SENTINEL)
        elif isinstance(widget, QLineEdit):
            is_empty = (widget.text().strip() == "")

        # Bold the default when middle column is empty (default is in effect)
        if is_empty:
            def_lbl.setStyleSheet("font-weight: bold;")
        else:
            def_lbl.setStyleSheet("")

        # Update input path red highlighting
        self._update_input_path_highlight()

        # When unstable_exp_mode changes, refresh mode dropdown options
        if field_name == 'unstable_exp_mode':
            self._refresh_mode_options()

    def _refresh_mode_options(self):
        """Restrict mode dropdowns to stable modes when unstable_exp_mode is False/Empty."""
        # Determine if unstable_exp_mode is enabled
        exp_widget = self._widgets.get('unstable_exp_mode')
        exp_enabled = False
        if exp_widget and isinstance(exp_widget, QComboBox):
            exp_enabled = (exp_widget.currentText() == "True")

        # Define what each mode dropdown should show
        mode_options = {
            'input_mode': sorted(STABLE_INPUT_MODES | EXPERIMENTAL_INPUT_MODES) if exp_enabled else sorted(STABLE_INPUT_MODES),
            'ov_mode': sorted(VALID_OV_MODES) if exp_enabled else sorted(STABLE_OV_MODES),
            'aln_mode': sorted(VALID_ALN_MODES) if exp_enabled else sorted(STABLE_ALN_MODES),
            'codon_anl_mode': sorted(VALID_CDN_MODES) if exp_enabled else sorted(STABLE_CDN_MODES),
        }

        for field_name, options in mode_options.items():
            widget = self._widgets.get(field_name)
            if widget is None or not isinstance(widget, QComboBox):
                continue
            current_text = widget.currentText()
            widget.blockSignals(True)
            widget.clear()
            widget.addItem(_EMPTY_SENTINEL)
            for opt in options:
                widget.addItem(opt)
            # Restore selection if still valid
            idx = widget.findText(current_text, Qt.MatchFixedString)
            if idx >= 0:
                widget.setCurrentIndex(idx)
            else:
                widget.setCurrentIndex(0)  # Reset to Empty
            widget.blockSignals(False)

    # ── Input path fields required/forbidden per input_mode ──
    # Maps input_mode -> (required_fields, forbidden_fields)
    _INPUT_MODE_PATH_RULES = {
        'fastq':                    ({'r1_file_path', 'r2_file_path'}, {'sam_file_path', 'r1_list_path', 'r2_list_path'}),
        'fastq_merged':             ({'r1_file_path'}, {'r2_file_path', 'sam_file_path', 'r1_list_path', 'r2_list_path'}),
        'fastq_paired_list':        ({'r1_list_path', 'r2_list_path'}, {'r1_file_path', 'r2_file_path', 'sam_file_path'}),
        'sam':                      ({'sam_file_path'}, {'r1_file_path', 'r2_file_path', 'r1_list_path', 'r2_list_path'}),
        'fastq_file_block':         ({'r1_file_path', 'r2_file_path'}, {'sam_file_path', 'r1_list_path', 'r2_list_path'}),
        'fastq_list_block':         ({'r1_list_path', 'r2_list_path'}, {'r1_file_path', 'r2_file_path', 'sam_file_path'}),
        'fastq_pair_allgpu':        ({'r1_file_path', 'r2_file_path'}, {'sam_file_path', 'r1_list_path', 'r2_list_path'}),
        'fastq_pair_list_allgpu':   ({'r1_list_path', 'r2_list_path'}, {'r1_file_path', 'r2_file_path', 'sam_file_path'}),
    }
    _INPUT_PATH_FIELDS = {'r1_file_path', 'r2_file_path', 'sam_file_path', 'r1_list_path', 'r2_list_path'}
    # Fields that should always be filled (red when empty regardless of input_mode)
    _ALWAYS_REQUIRED_FIELDS = {'base_output_dir', 'template_file_path'}

    def _update_input_path_highlight(self):
        """Highlight input path fields red when required-but-empty or filled-but-forbidden.
        Also highlights base_output_dir and template_file_path red when empty."""
        # Determine current input_mode
        input_widget = self._widgets.get('input_mode')
        if input_widget is None:
            return
        input_mode = input_widget.currentText()
        if input_mode == _EMPTY_SENTINEL:
            input_mode = 'fastq'  # default

        rules = self._INPUT_MODE_PATH_RULES.get(input_mode)
        required_fields = rules[0] if rules else set()
        forbidden_fields = rules[1] if rules else set()

        for field_name in self._INPUT_PATH_FIELDS:
            widget = self._widgets.get(field_name)
            if widget is None:
                continue
            # Check if field has value
            has_value = False
            if isinstance(widget, QLineEdit):
                has_value = widget.text().strip() != ""
            elif isinstance(widget, QComboBox):
                has_value = widget.currentText() != _EMPTY_SENTINEL

            # Red if required but empty, or forbidden but filled
            should_red = False
            if field_name in required_fields and not has_value:
                should_red = True
            elif field_name in forbidden_fields and has_value:
                should_red = True

            if should_red:
                widget.setStyleSheet("border: 2px solid red;")
            else:
                widget.setStyleSheet("")

        # Always-required fields: red when empty
        for field_name in self._ALWAYS_REQUIRED_FIELDS:
            widget = self._widgets.get(field_name)
            if widget is None:
                continue
            has_value = False
            if isinstance(widget, QLineEdit):
                has_value = widget.text().strip() != ""
            elif isinstance(widget, QComboBox):
                has_value = widget.currentText() != _EMPTY_SENTINEL
            if not has_value:
                widget.setStyleSheet("border: 2px solid red;")
            else:
                widget.setStyleSheet("")

    def _load_from_yaml(self, yaml_path: str):
        """Load values from a YAML file into the editor widgets."""
        data = {}
        if yaml_path and os.path.isfile(yaml_path):
            try:
                with open(yaml_path, 'r') as f:
                    loaded = yaml.safe_load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass

        self._lbl_yaml_path.setText(yaml_path or "(none)")

        for name, ftype, default_val in self._field_info:
            widget = self._widgets[name]
            value = data.get(name)  # None if key absent

            if isinstance(widget, QComboBox):
                if value is None:
                    widget.setCurrentIndex(0)  # (Empty)
                else:
                    text = str(value)
                    idx = widget.findText(text, Qt.MatchFixedString)
                    if idx >= 0:
                        widget.setCurrentIndex(idx)
                    else:
                        # For bool combos, try matching True/False
                        if text.lower() == 'true':
                            idx = widget.findText("True")
                        elif text.lower() == 'false':
                            idx = widget.findText("False")
                        if idx >= 0:
                            widget.setCurrentIndex(idx)
                        else:
                            widget.setCurrentIndex(0)
            elif isinstance(widget, QLineEdit):
                if value is None:
                    widget.setText("")
                else:
                    widget.setText(str(value))

        # Trigger styling update
        for name in self._widgets:
            self._on_value_changed(name)
        # Ensure mode dropdowns reflect unstable_exp_mode after full load
        self._refresh_mode_options()

    def _collect_values(self) -> dict:
        """Collect current values from all editor widgets into a dict.

        Keys set to (Empty) are omitted from the result.
        """
        result = {}
        for name, ftype, default_val in self._field_info:
            widget = self._widgets[name]

            if isinstance(widget, QComboBox):
                text = widget.currentText()
                if text == _EMPTY_SENTINEL:
                    continue  # omit from yaml
                # Convert to proper type
                if 'bool' in str(ftype):
                    result[name] = (text == "True")
                else:
                    result[name] = text
            elif isinstance(widget, QLineEdit):
                text = widget.text().strip()
                if not text:
                    continue  # omit from yaml
                # Attempt type coercion
                if ftype == 'int' or ftype is int:
                    try:
                        result[name] = int(text)
                    except ValueError:
                        result[name] = text
                elif 'int' in str(ftype) and 'Optional' in str(ftype):
                    try:
                        result[name] = int(text)
                    except ValueError:
                        if text.lower() == 'none':
                            continue
                        result[name] = text
                elif 'bool' in str(ftype):
                    result[name] = text.lower() in ('true', '1', 'yes')
                else:
                    result[name] = text
        return result

    def _on_load_yaml(self):
        """Open file dialog to load a different YAML file."""
        start_dir = os.path.dirname(self._yaml_path) if self._yaml_path else "."
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Config YAML", start_dir,
            "YAML Files (*.yaml *.yml);;All Files (*)")
        if path:
            self._yaml_path = path
            self._load_from_yaml(path)

    def _on_save_yaml(self):
        """Save current values to a YAML file."""
        start_dir = os.path.dirname(self._yaml_path) if self._yaml_path else "."
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Config YAML", start_dir,
            "YAML Files (*.yaml *.yml);;All Files (*)")
        if not path:
            return

        # Warn if overwriting an existing file
        if os.path.isfile(path):
            reply = QMessageBox.warning(
                self, "Overwrite Warning",
                f"The file already exists:\n{path}\n\n"
                "Overwriting may affect other tasks that use this YAML file.\n"
                "Are you sure you want to overwrite?",
                QMessageBox.Ok | QMessageBox.Cancel,
                QMessageBox.Cancel)
            if reply != QMessageBox.Ok:
                return

        data = self._collect_values()
        try:
            with open(path, 'w') as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=True)
            self._yaml_path = path
            self._lbl_yaml_path.setText(path)
            QMessageBox.information(self, "Saved", f"Config saved to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Failed to save:\n{e}")


# ── Main Window ──────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("DMS All-in-One Task Manager")
        self.resize(1300, 750)

        self._default_config = ""
        self._queue: TaskQueue | None = None
        self._queue_running = False  # True while queue is active
        self._results_saved = False
        self._selected_task_index = -1
        self._last_browse_dir = ""  # remember last folder across all browse dialogs
        self._console_frozen_key = None  # (task_idx, status) — skip console update when set
        self._session_log_path = ""  # .tmlog file path for current queue
        self._session_status_path = ""  # .tmsession file path
        self._session_ts = ""  # unified timestamp for all session files
        self._session_log_tick = 0  # counter to throttle session writes
        self._retried_rows: set = set()  # track rows already retried (by index)
        self._rolling_snapshot_path = ""  # path of last rolling snapshot .csv.rslt
        self._rolling_snapshot_time = 0.0  # time.time() of last rolling snapshot
        self._cfg_current_yaml_path = ""  # current config yaml path for edit button

        self._build_toolbar()
        self._build_ui()
        self._build_statusbar()

        # Refresh timer
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(1500)

    # ── Toolbar ──────────────────────────────────────────────────────

    def _build_toolbar(self):
        # ── Row 1: Queue-level actions ───────────────────────────
        tb1 = QToolBar("Queue Toolbar")
        tb1.setMovable(False)
        self.addToolBar(tb1)

        self._act_import = QAction("[^] Import CSV", self)
        self._act_import.triggered.connect(self._on_import_csv)
        tb1.addAction(self._act_import)

        self._act_import_result = QAction("[<] Import Queue Result", self)
        self._act_import_result.triggered.connect(self._on_import_result)
        tb1.addAction(self._act_import_result)

        self._act_export = QAction("[v] Export CSV", self)
        self._act_export.triggered.connect(self._on_export_csv)
        tb1.addAction(self._act_export)

        self._act_save_snapshot = QAction("[V] Export Queue Snapshot", self)
        self._act_save_snapshot.triggered.connect(self._on_save_snapshot)
        tb1.addAction(self._act_save_snapshot)

        tb1.addSeparator()

        self._act_start = QAction("> Start Queue", self)
        self._act_start.triggered.connect(self._on_start_queue)
        tb1.addAction(self._act_start)

        self._act_pause = QAction("|| Pause Queue", self)
        self._act_pause.triggered.connect(self._on_pause_queue)
        self._act_pause.setEnabled(False)
        tb1.addAction(self._act_pause)

        self._act_stop_all = QAction("[x] Stop All", self)
        self._act_stop_all.triggered.connect(self._on_stop_all)
        self._act_stop_all.setEnabled(False)
        tb1.addAction(self._act_stop_all)

        self._act_reset_all = QAction("[~] Reset All", self)
        self._act_reset_all.triggered.connect(self._on_reset_all)
        tb1.addAction(self._act_reset_all)

        # ── Row 2: Task-level actions ────────────────────────────
        self.addToolBarBreak()
        tb2 = QToolBar("Task Toolbar")
        tb2.setMovable(False)
        self.addToolBar(tb2)

        self._act_add = QAction("[+] New Task", self)
        self._act_add.triggered.connect(self._on_add_task)
        tb2.addAction(self._act_add)

        self._act_import_runfolder = QAction("[D] Import task from Run Folder", self)
        self._act_import_runfolder.triggered.connect(self._on_import_run_folder)
        tb2.addAction(self._act_import_runfolder)
        
        tb2.addSeparator()

        self._act_remove = QAction("[-] Remove Selected", self)
        self._act_remove.triggered.connect(self._on_remove_task)
        tb2.addAction(self._act_remove)

        tb2.addSeparator()

        self._act_stop_one = QAction("[x] Stop Selected", self)
        self._act_stop_one.triggered.connect(self._on_stop_selected)
        tb2.addAction(self._act_stop_one)

        self._act_reset = QAction("[~] Reset Selected", self)
        self._act_reset.triggered.connect(self._on_reset_selected)
        tb2.addAction(self._act_reset)

        self._act_skip = QAction("[>>] Skip Selected", self)
        self._act_skip.triggered.connect(self._on_skip_selected)
        tb2.addAction(self._act_skip)

        # ── Font size selector ───────────────────────────────────
        tb2.addSeparator()
        tb2.addWidget(QLabel("  Font:"))
        self._combo_font_size = QComboBox()
        self._combo_font_size.setToolTip("Adjust application font size for different screen resolutions")
        default_pt = QApplication.font().pointSize()
        if default_pt < 1:
            default_pt = 10
        for size in (8, 9, 10, 11, 12, 14, 16):
            self._combo_font_size.addItem(f"{size} pt", size)
        # Select the current default
        idx = self._combo_font_size.findData(default_pt)
        if idx >= 0:
            self._combo_font_size.setCurrentIndex(idx)
        else:
            self._combo_font_size.addItem(f"{default_pt} pt", default_pt)
            self._combo_font_size.setCurrentIndex(self._combo_font_size.count() - 1)
        self._combo_font_size.currentIndexChanged.connect(self._on_font_size_changed)
        tb2.addWidget(self._combo_font_size)

    # ── UI Layout ────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # ── Settings bar ─────────────────────────────────────────────
        settings_box = QGroupBox("Queue Settings")
        settings_outer = QVBoxLayout(settings_box)

        # Row 1: Config, concurrency, resource limits
        settings_layout = QHBoxLayout()
        settings_outer.addLayout(settings_layout)

        settings_layout.addWidget(QLabel("Default Config YAML:"))
        self._config_edit = QLineEdit()
        self._config_edit.setPlaceholderText("Auto-filled in new task rows")
        self._config_edit.textChanged.connect(lambda t: setattr(self, '_default_config', t))
        settings_layout.addWidget(self._config_edit, 1)
        btn_browse_cfg = QPushButton("Browse…")
        btn_browse_cfg.clicked.connect(self._browse_default_config)
        settings_layout.addWidget(btn_browse_cfg)

        settings_layout.addWidget(QLabel("Max Concurrent:"))
        self._spin_concurrent = QSpinBox()
        self._spin_concurrent.setRange(1, 32)
        self._spin_concurrent.setValue(1)
        self._spin_concurrent.setToolTip("Can be changed while queue is running")
        self._spin_concurrent.valueChanged.connect(self._on_concurrent_changed)
        settings_layout.addWidget(self._spin_concurrent)

        settings_layout.addWidget(QLabel("Mem Limit MB:"))
        self._spin_mem = QSpinBox()
        self._spin_mem.setRange(0, 999999)
        self._spin_mem.setValue(3000)
        self._spin_mem.setToolTip("Max total task memory in MB. 0 = no limit. "
                                  "When exceeded, concurrent task count is auto-reduced. "
                                  "Can be changed while queue is running.")
        self._spin_mem.valueChanged.connect(self._on_mem_limit_changed)
        settings_layout.addWidget(self._spin_mem)

        settings_layout.addWidget(QLabel("Retries:"))
        self._combo_retries = QComboBox()
        self._combo_retries.addItems(["0", "1", "2", "3"])
        self._combo_retries.setToolTip(
            "Max automatic retries for failed tasks. "
            "A retry duplicates the failed task at the bottom with '-RetryN' suffix.")
        settings_layout.addWidget(self._combo_retries)

        # Row 2: Mode overrides
        mode_layout = QHBoxLayout()
        settings_outer.addLayout(mode_layout)

        FOLLOW_YAML = "(follow yaml)"

        mode_layout.addWidget(QLabel("ov_mode:"))
        self._combo_ov_mode = QComboBox()
        self._combo_ov_mode.addItems([FOLLOW_YAML] + sorted(STABLE_OV_MODES))
        self._combo_ov_mode.setToolTip("Overall processing mode override (stable modes only)")
        mode_layout.addWidget(self._combo_ov_mode)

        mode_layout.addWidget(QLabel("aln_mode:"))
        self._combo_aln_mode = QComboBox()
        self._combo_aln_mode.addItems([FOLLOW_YAML] + sorted(STABLE_ALN_MODES))
        self._combo_aln_mode.setToolTip("Alignment mode override (stable modes only)")
        mode_layout.addWidget(self._combo_aln_mode)

        mode_layout.addWidget(QLabel("codon_anl_mode:"))
        self._combo_codon_anl_mode = QComboBox()
        self._combo_codon_anl_mode.addItems([FOLLOW_YAML] + sorted(STABLE_CDN_MODES))
        self._combo_codon_anl_mode.setToolTip("Codon analysis mode override (stable modes only)")
        mode_layout.addWidget(self._combo_codon_anl_mode)

        # Connect overrides to refresh Modes column for queued tasks
        self._combo_ov_mode.currentTextChanged.connect(self._refresh_modes_column)
        self._combo_aln_mode.currentTextChanged.connect(self._refresh_modes_column)
        self._combo_codon_anl_mode.currentTextChanged.connect(self._refresh_modes_column)

        btn_no_gpu = QPushButton("[!] No GPU Mode")
        btn_no_gpu.setToolTip("Set modes to CPU-only: numba_cpu_batch / mappy / numba_cpu_para")
        btn_no_gpu.clicked.connect(self._set_no_gpu_mode)
        mode_layout.addWidget(btn_no_gpu)

        mode_layout.addWidget(QLabel("Temp Folder:"))
        self._edit_temp_folder = QLineEdit(os.path.join(".", "dmstar_temp"))
        self._edit_temp_folder.setToolTip(
            "Folder for session snapshots, queue CSVs, and result files.\n"
            "Default: dmstar_temp/ under the current working directory.")
        self._edit_temp_folder.setMinimumWidth(140)
        mode_layout.addWidget(self._edit_temp_folder, 1)
        btn_browse_temp = QPushButton("Browse…")
        btn_browse_temp.setFixedWidth(70)
        btn_browse_temp.clicked.connect(self._browse_temp_folder)
        mode_layout.addWidget(btn_browse_temp)

        mode_layout.addStretch()

        main_layout.addWidget(settings_box)

        # ── Splitter: task table + detail pane ───────────────────────
        splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(splitter, 1)

        # ── Task table (spreadsheet-like editable) ───────────────────
        self._table = QTableWidget(0, NUM_COLS)
        self._table.setHorizontalHeaderLabels(HEADER_LABELS)
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SingleSelection)
        # Allow double-click editing — we control per-cell via item flags
        self._table.setEditTriggers(
            QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
        )
        self._table.verticalHeader().setVisible(False)

        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(COL_INDEX,    QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_NAME,     QHeaderView.Interactive)
        hdr.setSectionResizeMode(COL_CONFIG,   QHeaderView.Interactive)
        hdr.setSectionResizeMode(COL_INPUT,    QHeaderView.Interactive)
        self._table.setColumnWidth(COL_INPUT, int(6 * 9 + 12)) # set width.
        hdr.setSectionResizeMode(COL_MODES,    QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_OUTDIR,   QHeaderView.Interactive)
        hdr.setSectionResizeMode(COL_R1,       QHeaderView.Interactive)
        hdr.setSectionResizeMode(COL_R2,       QHeaderView.Interactive)
        hdr.setSectionResizeMode(COL_STATUS,   QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_PROGRESS, QHeaderView.Stretch)
        hdr.setSectionResizeMode(COL_ETA,      QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_SPEED,    QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_MEMORY,   QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_RUNDIR,   QHeaderView.Interactive)
        self._table.setColumnWidth(COL_NAME, 70)
        self._table.setColumnWidth(COL_CONFIG, 180)
        self._table.setColumnWidth(COL_OUTDIR, 200)
        self._table.setColumnWidth(COL_R1, 200)
        self._table.setColumnWidth(COL_R2, 200)
        self._table.setColumnWidth(COL_RUNDIR, 200)

        # Progress bar delegate
        self._progress_delegate = ProgressBarDelegate(self._table)
        self._table.setItemDelegateForColumn(COL_PROGRESS, self._progress_delegate)

        self._table.currentCellChanged.connect(self._on_row_selected)
        self._table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._table.customContextMenuRequested.connect(self._on_table_context_menu)
        splitter.addWidget(self._table)

        # ── Detail pane (tabs) ───────────────────────────────────────
        self._detail_tabs = QTabWidget()
        self._detail_tabs.setMinimumHeight(120)
        splitter.addWidget(self._detail_tabs)
        splitter.setSizes([420, 280])

        # ── Tab 0: Help (first tab) ─────────────────────────────────
        self._build_help_tab()

        # --- Properties tab ---
        prop_scroll = QScrollArea()
        prop_scroll.setWidgetResizable(True)
        prop_widget = QWidget()
        self._prop_layout = QFormLayout(prop_widget)

        self._lbl_name       = _make_selectable_label()
        self._lbl_status     = _make_selectable_label()
        self._lbl_config     = _make_selectable_label()
        self._lbl_outdir     = _make_selectable_label()
        self._lbl_r1         = _make_selectable_label()
        self._lbl_r2         = _make_selectable_label()
        self._lbl_pid        = _make_selectable_label()
        self._lbl_elapsed    = _make_selectable_label()
        self._lbl_progress   = _make_selectable_label()
        self._lbl_eta        = _make_selectable_label()
        self._lbl_speed      = _make_selectable_label()
        self._lbl_batch_size = _make_selectable_label()
        self._lbl_benchmark  = _make_selectable_label()
        self._lbl_error      = _make_selectable_label()
        self._lbl_error.setStyleSheet("color: red;")
        self._lbl_logfile    = _make_selectable_label()

        self._prop_layout.addRow("Task Name:",       self._lbl_name)
        self._prop_layout.addRow("Status:",          self._lbl_status)
        self._prop_layout.addRow("Config YAML:",     self._lbl_config)
        self._prop_layout.addRow("Output Dir:",      self._lbl_outdir)
        self._prop_layout.addRow("R1 File:",         self._lbl_r1)
        self._prop_layout.addRow("R2 File:",         self._lbl_r2)
        self._prop_layout.addRow("PID:",             self._lbl_pid)
        self._prop_layout.addRow("Elapsed:",         self._lbl_elapsed)
        self._prop_layout.addRow("Progress:",        self._lbl_progress)
        self._prop_layout.addRow("ETA:",             self._lbl_eta)
        self._prop_layout.addRow("Speed:",           self._lbl_speed)
        self._prop_layout.addRow("batch_size:",      self._lbl_batch_size)
        self._prop_layout.addRow("benchmark_try_first_batches:", self._lbl_benchmark)
        self._prop_layout.addRow("Error:",           self._lbl_error)
        self._prop_layout.addRow("Log File:",        self._lbl_logfile)

        prop_scroll.setWidget(prop_widget)
        self._detail_tabs.addTab(prop_scroll, "Properties")

        # --- Configuration tab (left: YAML config, right: actual/override) ---
        config_outer = QWidget()
        config_outer_layout = QHBoxLayout(config_outer)
        config_outer_layout.setContentsMargins(0, 0, 0, 0)

        # Left half — config from YAML file
        left_group = QGroupBox("Config from YAML")
        left_group_layout = QVBoxLayout(left_group)

        # Config path label (above scroll area)
        self._cfg_path_label = QLabel("(no task selected)")
        self._cfg_path_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._cfg_path_label.setWordWrap(True)
        self._cfg_path_label.setStyleSheet("color: #444; padding: 2px;")
        left_group_layout.addWidget(self._cfg_path_label)

        # "Edit config.yaml" button
        self._btn_edit_config = QPushButton("Edit config.yaml")
        self._btn_edit_config.setToolTip("Open interactive config editor for the selected task's YAML")
        self._btn_edit_config.clicked.connect(self._on_edit_config_yaml)
        left_group_layout.addWidget(self._btn_edit_config)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        self._cfg_left_widget = QWidget()
        self._cfg_left_layout = QFormLayout(self._cfg_left_widget)
        self._cfg_left_labels: dict[str, QLabel] = {}
        left_scroll.setWidget(self._cfg_left_widget)
        left_group_layout.addWidget(left_scroll)
        config_outer_layout.addWidget(left_group, 1)

        # Right half — actual run config / overrides
        right_group = QGroupBox("Actual / Override")
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        self._cfg_right_widget = QWidget()
        self._cfg_right_layout = QFormLayout(self._cfg_right_widget)
        self._cfg_right_labels: dict[str, QLabel] = {}
        right_scroll.setWidget(self._cfg_right_widget)
        right_group_layout = QVBoxLayout(right_group)
        right_group_layout.addWidget(right_scroll)
        config_outer_layout.addWidget(right_group, 1)

        self._detail_tabs.addTab(config_outer, "Configuration")

        # --- Console output tab ---
        self._console_text = QTextEdit()
        self._console_text.setReadOnly(True)
        self._console_text.setFont(QFont("Courier New", 9))
        self._detail_tabs.addTab(self._console_text, "Console Output")

    # ── Script Generator tab (REMOVED — functionality merged into Multi Exp Script) ──

        # ── Tab 5: Pre-Run Check ─────────────────────────────────────
        self._build_prerun_check_tab()

        # ── Tab 6: Codon Heatmap ─────────────────────────────────────
        self._build_codon_heatmap_tab()

        # ── Tab 7: Downstream Script ──────────────────────────────────
        self._build_multi_exp_tab()

        # ── Tab 8: GZ Unzip ──────────────────────────────────────────
        self._build_gz_unzip_tab()

        # ── Tab 9: Out DB Reader ─────────────────────────────────────
        self._build_csvgz_reader_tab()

        # ── Tab 10: Add Task to Queue ────────────────────────────────
        self._build_add_task_tab()

        # (About content moved to root ABOUT.md + ABOUT_GUI.md)

    def _build_add_task_tab(self):
        """Build the 'Add Task to Queue' tab for adding tasks while the queue is running."""
        atq_inner = QWidget()
        atq_layout = QVBoxLayout(atq_inner)

        atq_layout.addWidget(QLabel(
            "Add a new task to the running queue. "
            "Button is active only while the queue is running."))

        form = QFormLayout()

        self._atq_name = QLineEdit()
        self._atq_name.setPlaceholderText("Task name (alphanumeric, dash, underscore)")
        form.addRow("Task Name:", self._atq_name)

        h_config = QHBoxLayout()
        self._atq_config = QLineEdit()
        self._atq_config.setPlaceholderText("Path to config YAML")
        h_config.addWidget(self._atq_config, 1)
        btn_cfg = QPushButton("Browse…")
        btn_cfg.clicked.connect(lambda: self._atq_browse("file", self._atq_config,
                                "YAML files (*.yaml *.yml);;All files (*)"))
        h_config.addWidget(btn_cfg)
        form.addRow("Config YAML:", h_config)

        h_outdir = QHBoxLayout()
        self._atq_outdir = QLineEdit()
        self._atq_outdir.setPlaceholderText("Base output directory")
        h_outdir.addWidget(self._atq_outdir, 1)
        btn_out = QPushButton("Browse…")
        btn_out.clicked.connect(lambda: self._atq_browse("folder", self._atq_outdir))
        h_outdir.addWidget(btn_out)
        form.addRow("Output Dir:", h_outdir)

        h_r1 = QHBoxLayout()
        self._atq_r1 = QLineEdit()
        self._atq_r1.setPlaceholderText("R1 FASTQ file path")
        h_r1.addWidget(self._atq_r1, 1)
        btn_r1 = QPushButton("Browse…")
        btn_r1.clicked.connect(lambda: self._atq_browse("file", self._atq_r1,
                               "FASTQ files (*.fastq *.fastq.gz *.fq *.fq.gz *.txt *.fqlist);;All files (*)"))
        h_r1.addWidget(btn_r1)
        form.addRow("R1 File:", h_r1)

        h_r2 = QHBoxLayout()
        self._atq_r2 = QLineEdit()
        self._atq_r2.setPlaceholderText("R2 FASTQ file path")
        h_r2.addWidget(self._atq_r2, 1)
        btn_r2 = QPushButton("Browse…")
        btn_r2.clicked.connect(lambda: self._atq_browse("file", self._atq_r2,
                               "FASTQ files (*.fastq *.fastq.gz *.fq *.fq.gz *.txt *.fqlist);;All files (*)"))
        h_r2.addWidget(btn_r2)
        form.addRow("R2 File:", h_r2)

        atq_layout.addLayout(form)

        # Modes preview (read-only)
        self._atq_modes_label = QLabel("Modes: (set config YAML to see modes)")
        self._atq_config.textChanged.connect(self._atq_update_modes)
        atq_layout.addWidget(self._atq_modes_label)

        # Add button
        btn_row = QHBoxLayout()
        self._atq_btn_add = QPushButton("Add to Queue")
        self._atq_btn_add.setEnabled(False)
        self._atq_btn_add.clicked.connect(self._atq_add_to_queue)
        btn_row.addWidget(self._atq_btn_add)
        btn_row.addStretch()
        atq_layout.addLayout(btn_row)

        # Status output
        self._atq_output = QTextEdit()
        self._atq_output.setReadOnly(True)
        self._atq_output.setFont(QFont("Courier New", 9))
        atq_layout.addWidget(self._atq_output, 1)

        # Wrap in scroll area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(atq_inner)

        self._detail_tabs.addTab(scroll, "Add Task to Queue")

    # ── CSV.GZ Reader tab ──────────────────────────────────────────

    def _build_csvgz_reader_tab(self):
        """Build the 'Out DB Reader' tab for extracting output files from a results.csv.gz or results.parquet."""
        cg_scroll = QScrollArea()
        cg_scroll.setWidgetResizable(True)
        cg_widget = QWidget()
        cg_layout = QVBoxLayout(cg_widget)

        # ── File selection ───────────────────────────────────────
        file_group = QGroupBox("Output DB File")
        file_layout = QHBoxLayout(file_group)
        self._cg_file_edit = QLineEdit()
        self._cg_file_edit.setPlaceholderText("Path to results.csv.gz or results.parquet")
        self._cg_file_edit.setReadOnly(True)
        file_layout.addWidget(self._cg_file_edit, 1)
        btn_cg_browse = QPushButton("Browse…")
        btn_cg_browse.setFixedWidth(80)
        btn_cg_browse.clicked.connect(self._cg_browse_file)
        file_layout.addWidget(btn_cg_browse)
        btn_cg_from_task = QPushButton("Load from Selected Task")
        btn_cg_from_task.clicked.connect(self._cg_load_from_task)
        file_layout.addWidget(btn_cg_from_task)
        cg_layout.addWidget(file_group)

        # ── Stats display ────────────────────────────────────────
        self._cg_stats_label = QLabel("No file loaded.")
        self._cg_stats_label.setWordWrap(True)
        cg_layout.addWidget(self._cg_stats_label)

        # ── Output folder ────────────────────────────────────────
        out_row = QHBoxLayout()
        out_row.addWidget(QLabel("Output Folder:"))
        self._cg_out_edit = QLineEdit()
        self._cg_out_edit.setPlaceholderText("Same folder as output DB file (default)")
        out_row.addWidget(self._cg_out_edit, 1)
        btn_cg_out = QPushButton("Browse…")
        btn_cg_out.setFixedWidth(80)
        btn_cg_out.clicked.connect(self._cg_browse_output)
        out_row.addWidget(btn_cg_out)
        cg_layout.addLayout(out_row)

        # ── Template info for SAM export ─────────────────────────
        tmpl_row = QHBoxLayout()
        tmpl_row.addWidget(QLabel("Template Name:"))
        self._cg_tmpl_name = QLineEdit("template")
        self._cg_tmpl_name.setFixedWidth(180)
        tmpl_row.addWidget(self._cg_tmpl_name)
        tmpl_row.addWidget(QLabel("Template Length:"))
        self._cg_tmpl_len = QSpinBox()
        self._cg_tmpl_len.setRange(0, 999999999)
        self._cg_tmpl_len.setValue(0)
        self._cg_tmpl_len.setToolTip(
            "Set to template sequence length for proper SAM header. "
            "0 will still work but some downstream tools may warn.")
        tmpl_row.addWidget(self._cg_tmpl_len)
        tmpl_row.addStretch()
        cg_layout.addLayout(tmpl_row)

        # ── Export checkboxes ────────────────────────────────────
        cb_group = QGroupBox("Select Outputs to Generate")
        cb_layout = QVBoxLayout(cb_group)
        self._cg_cb_fastq = QCheckBox("Merged FASTQ (ov_success_sequences.fastq)")
        self._cg_cb_fastq.setChecked(True)
        cb_layout.addWidget(self._cg_cb_fastq)
        self._cg_cb_failed = QCheckBox("Failed FASTQ (ov_failed_R1.fastq + ov_failed_R2.fastq)")
        self._cg_cb_failed.setChecked(True)
        cb_layout.addWidget(self._cg_cb_failed)
        self._cg_cb_sam = QCheckBox("SAM (aln_generated_alignments.sam)")
        self._cg_cb_sam.setChecked(True)
        cb_layout.addWidget(self._cg_cb_sam)
        self._cg_cb_blast = QCheckBox("BLAST-like text (aln_generated_alignments_blast.txt)")
        self._cg_cb_blast.setChecked(False)
        cb_layout.addWidget(self._cg_cb_blast)
        cg_layout.addWidget(cb_group)

        # ── Run / Log ────────────────────────────────────────────
        run_row = QHBoxLayout()
        self._cg_btn_run = QPushButton("Export Selected Files")
        self._cg_btn_run.setStyleSheet("font-weight: bold; padding: 6px;")
        self._cg_btn_run.setEnabled(False)
        self._cg_btn_run.clicked.connect(self._cg_run_export)
        run_row.addWidget(self._cg_btn_run)
        run_row.addStretch()
        cg_layout.addLayout(run_row)

        self._cg_log = QTextEdit()
        self._cg_log.setReadOnly(True)
        self._cg_log.setFont(QFont("Courier New", 9))
        self._cg_log.setMinimumHeight(120)
        cg_layout.addWidget(self._cg_log)

        cg_layout.addStretch()
        cg_scroll.setWidget(cg_widget)
        self._detail_tabs.addTab(cg_scroll, "Out DB Reader")

        # Internal state
        self._cg_file_path = ""
        self._cg_file_format = ""  # "csvgz" or "parquet"

    # ── Out DB Reader helpers ─────────────────────────────────────────

    def _cg_browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select results database file",
            self._last_browse_dir or ".",
            "Output DB (*.csv.gz *.parquet);;Gzipped CSV (*.csv.gz);;Parquet (*.parquet);;All Files (*)")
        if path:
            self._last_browse_dir = os.path.dirname(path)
            self._cg_load_file(path)

    def _cg_browse_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Folder",
            self._last_browse_dir or ".")
        if folder:
            self._last_browse_dir = folder
            self._cg_out_edit.setText(folder)

    def _cg_load_from_task(self):
        """Load results.csv.gz from the selected task's run directory."""
        row = self._table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No Selection", "Select a task row first.")
            return

        rundir_item = self._table.item(row, COL_RUNDIR)
        run_dir = ""
        if rundir_item:
            tt = rundir_item.toolTip()
            if tt:
                run_dir = tt
            elif rundir_item.text():
                run_dir = rundir_item.text()

        if not run_dir or not os.path.isdir(run_dir):
            QMessageBox.warning(
                self, "No Run Directory",
                "Selected task does not have a valid run directory.")
            return

        # Look for results db file (parquet preferred, then csv.gz) in the run directory
        candidate_pq = os.path.join(run_dir, "results.parquet")
        candidate_gz = os.path.join(run_dir, "results.csv.gz")
        if os.path.isfile(candidate_pq):
            db_path = candidate_pq
        elif os.path.isfile(candidate_gz):
            db_path = candidate_gz
        else:
            db_path = candidate_gz  # will fail the check below

        if not os.path.isfile(db_path):
            QMessageBox.warning(
                self, "No Output DB File",
                f"results.csv.gz / results.parquet not found in:\n{run_dir}\n\n"
                "This task may not have been run with output DB enabled.")
            return

        self._cg_load_file(db_path)
        self._cg_out_edit.setText(os.path.dirname(db_path))
        config_path = self._cell_text(row, COL_CONFIG)
        if config_path:
            cfg = _load_yaml_config(config_path)
            tmpl = cfg.get("template_file_path", "")
            if tmpl:
                self._cg_tmpl_name.setText(os.path.splitext(os.path.basename(tmpl))[0])
                try:
                    from pe_io import load_template
                    tmpl_rec = load_template(tmpl)
                    self._cg_tmpl_len.setValue(len(tmpl_rec.seq))
                except Exception:
                    pass

    def _cg_load_file(self, path: str):
        """Load a CSV.GZ or Parquet file and display summary stats."""
        self._cg_file_path = path
        self._cg_file_edit.setText(path)
        self._cg_log.clear()

        # Detect format
        if path.endswith(".parquet"):
            self._cg_file_format = "parquet"
        else:
            self._cg_file_format = "csvgz"

        try:
            if self._cg_file_format == "parquet":
                from pe_aln_allout_parquet import read_parquet_summary
                stats = read_parquet_summary(path)
                total = stats["total"]
                merged = stats["merged"]
                failed_merge = stats["failed_merge"]
                has_alignment = stats["has_alignment"]
                perfect = stats["perfect"]
                fmt_label = "Parquet"
            else:
                import gzip
                import csv
                total = 0
                merged = 0
                failed_merge = 0
                has_alignment = 0
                perfect = 0

                with gzip.open(path, "rt", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        total += 1
                        if row.get("is_merged") == "1":
                            merged += 1
                        if row.get("is_tried_to_merge_but_failed") == "1":
                            failed_merge += 1
                        ar_status = row.get("ar_alignment_status", "")
                        if ar_status and ar_status not in ("", "0"):
                            try:
                                if int(ar_status) > 80:
                                    has_alignment += 1
                            except ValueError:
                                pass
                        if row.get("ar_is_perfect_match") == "1":
                            perfect += 1
                fmt_label = "CSV.GZ"

            lines = [
                f"[{fmt_label}] Total read pairs: {total:,}",
                f"Merged: {merged:,}  |  Failed merge: {failed_merge:,}",
                f"Successful alignments: {has_alignment:,}",
                f"Perfect matches: {perfect:,}",
            ]
            self._cg_stats_label.setText("  ·  ".join(lines))
            self._cg_stats_label.setStyleSheet("color: green;")
            self._cg_btn_run.setEnabled(True)
            self._cg_log.append(f"Loaded ({fmt_label}): {path}")
            self._cg_log.append(f"File size: {os.path.getsize(path) / 1024 / 1024:.1f} MB")
        except Exception as e:
            self._cg_stats_label.setText(f"Error loading file: {e}")
            self._cg_stats_label.setStyleSheet("color: red;")
            self._cg_btn_run.setEnabled(False)

    def _cg_run_export(self):
        """Run the selected exports from the loaded output DB file (CSV.GZ or Parquet)."""
        import gzip
        import csv

        if not self._cg_file_path or not os.path.isfile(self._cg_file_path):
            QMessageBox.warning(self, "No File", "Load an output DB file first.")
            return

        out_dir = self._cg_out_edit.text().strip()
        if not out_dir:
            out_dir = os.path.dirname(self._cg_file_path)
        os.makedirs(out_dir, exist_ok=True)

        want_fastq = self._cg_cb_fastq.isChecked()
        want_failed = self._cg_cb_failed.isChecked()
        want_sam = self._cg_cb_sam.isChecked()
        want_blast = self._cg_cb_blast.isChecked()

        self._cg_log.append(f"\n--- Export started ---")
        self._cg_log.append(f"Output folder: {out_dir}")

        try:
            # Open output files as needed
            f_fastq = f_r1 = f_r2 = f_sam = f_blast = None
            n_fastq = n_failed = n_sam = n_blast = 0

            if want_fastq:
                p_fastq = os.path.join(out_dir, "ov_success_sequences.fastq")
                f_fastq = open(p_fastq, "w")
                f_fastq.write("# Merged overlap sequences from paired-end reads\n")

            if want_failed:
                p_r1 = os.path.join(out_dir, "ov_failed_R1.fastq")
                p_r2 = os.path.join(out_dir, "ov_failed_R2.fastq")
                f_r1 = open(p_r1, "w")
                f_r2 = open(p_r2, "w")
                f_r1.write("# Failed merge R1 reads\n")
                f_r2.write("# Failed merge R2 reads\n")

            if want_sam:
                p_sam = os.path.join(out_dir, "aln_generated_alignments.sam")
                tmpl_name = self._cg_tmpl_name.text().strip() or "template"
                tmpl_len = self._cg_tmpl_len.value()
                f_sam = open(p_sam, "w")
                f_sam.write(f"@HD\tVN:1.6\tSO:unsorted\n")
                f_sam.write(f"@SQ\tSN:{tmpl_name}\tLN:{tmpl_len}\n")
                f_sam.write(
                    f"@PG\tID:dms-all-in-one\tPN:dms-all-in-one"
                    f"\tVN:1.0.0\tCL:\"-\"\n")

            if want_blast:
                p_blast = os.path.join(out_dir, "aln_generated_alignments_blast.txt")
                f_blast = open(p_blast, "w")
                f_blast.write("# BLAST-like alignment output\n")

            # Single pass through the output DB
            if self._cg_file_format == "parquet":
                from pe_aln_allout_parquet import read_parquet_as_csv_rows
                row_iter = read_parquet_as_csv_rows(self._cg_file_path)
            else:
                _gz_fh = gzip.open(self._cg_file_path, "rt", encoding="utf-8")
                row_iter = csv.DictReader(_gz_fh)

            try:
                for row in row_iter:
                    pair_id = row.get("pair_id", "")
                    header = pair_id
                    if header.endswith(":rp"):
                        header = header[:-3]

                    # Merged FASTQ
                    if want_fastq and row.get("is_merged") == "1":
                        seq = row.get("overlap_sequence", "")
                        qual = row.get("overlap_seq_quality", "")
                        if seq:
                            if not qual:
                                qual = "I" * len(seq)
                            f_fastq.write(f"@{header}\n{seq}\n+\n{qual}\n")
                            n_fastq += 1

                    # Failed FASTQ
                    if want_failed and row.get("is_merged") != "1" and row.get("direct_read_from_pair") == "0":
                        r1_seq = row.get("read1_seq", "")
                        r1_qual = row.get("read1_qual", "")
                        r2_seq = row.get("read2_seq", "")
                        r2_qual = row.get("read2_qual", "")
                        if r1_seq and r2_seq:
                            if not r1_qual:
                                r1_qual = "I" * len(r1_seq)
                            if not r2_qual:
                                r2_qual = "I" * len(r2_seq)
                            f_r1.write(f"@{header}\n{r1_seq}\n+\n{r1_qual}\n")
                            f_r2.write(f"@{header}\n{r2_seq}\n+\n{r2_qual}\n")
                            n_failed += 1

                    # SAM and BLAST: alignment_status > 80
                    ar_status_str = row.get("ar_alignment_status", "")
                    ar_ok = False
                    if ar_status_str and ar_status_str not in ("", "0"):
                        try:
                            ar_ok = int(ar_status_str) > 80
                        except ValueError:
                            pass

                    if ar_ok:
                        if want_sam:
                            seq = row.get("ar_merged_sequence", "")
                            ts = row.get("ar_target_start", "")
                            if seq and ts:
                                flag = 0
                                if row.get("ar_alignment_direction") == "-1":
                                    flag |= 0x10
                                pos = int(ts) + 1
                                cigar = row.get("ar_cigar", "") or "*"
                                if cigar == "*" and row.get("ar_is_perfect_match") == "1":
                                    ml = row.get("ar_merged_len", "")
                                    if ml:
                                        cigar = f"{ml}M"
                                parts = [pair_id, str(flag), tmpl_name, str(pos),
                                         "60", cigar, "*", "0", "0", seq, "*"]
                                line = "\t".join(parts)
                                score = row.get("ar_alignment_score", "")
                                if score:
                                    line += f"\tAS:i:{score}"
                                f_sam.write(line + "\n")
                                n_sam += 1

                        if want_blast:
                            aligned_q = row.get("ar_aligned_query", "")
                            aligned_t = row.get("ar_aligned_target", "")
                            if aligned_q and aligned_t:
                                f_blast.write(f"> Read Pair ID: {pair_id}\n")
                                score = row.get("ar_alignment_score", "")
                                f_blast.write(
                                    f"Alignment: Score = {score}, "
                                    f"Status = {ar_status_str}\n")
                                cdn = row.get("ar_codon_anl_status", "")
                                if cdn:
                                    f_blast.write(f"Codon Analysis Status = {cdn}\n")
                                else:
                                    f_blast.write("Codon Analysis Status = NOT_ANALYZED\n")
                                f_blast.write("\n")
                                match_line = ""
                                for qc, tc in zip(aligned_q, aligned_t):
                                    if qc == tc:
                                        match_line += "|"
                                    elif qc == "-" or tc == "-":
                                        match_line += " "
                                    else:
                                        match_line += "."
                                qs = row.get("ar_query_start", "0") or "0"
                                qe = row.get("ar_query_end", "0") or "0"
                                ts_v = row.get("ar_target_start", "0") or "0"
                                te = row.get("ar_target_end", "0") or "0"
                                f_blast.write(f"Query: {qs:<4} {aligned_q} {qe}\n")
                                f_blast.write(f"      {'':5} {match_line}\n")
                                f_blast.write(f"Sbjct: {ts_v:<4} {aligned_t} {te}\n")
                                f_blast.write("\n" + "-" * 60 + "\n\n")
                                n_blast += 1
            finally:
                # Close the gz file handle if we opened one
                if self._cg_file_format == "csvgz":
                    try:
                        _gz_fh.close()
                    except Exception:
                        pass

            # Close output files and log results
            if f_fastq:
                f_fastq.close()
                self._cg_log.append(f"  Merged FASTQ: {n_fastq:,} records → {p_fastq}")
            if f_r1:
                f_r1.close()
                f_r2.close()
                self._cg_log.append(f"  Failed FASTQ: {n_failed:,} pairs → {p_r1} / {p_r2}")
            if f_sam:
                f_sam.close()
                self._cg_log.append(f"  SAM: {n_sam:,} alignments → {p_sam}")
            if f_blast:
                f_blast.close()
                self._cg_log.append(f"  BLAST: {n_blast:,} alignments → {p_blast}")

            self._cg_log.append("--- Export complete ---")
        except Exception as e:
            self._cg_log.append(f"ERROR: {e}")
            # Clean up on error
            for fh in (f_fastq, f_r1, f_r2, f_sam, f_blast):
                if fh:
                    try:
                        fh.close()
                    except Exception:
                        pass

    # ── Multi Exp Script tab ─────────────────────────────────────────

    def _build_multi_exp_tab(self):
        """Build the 'Multi Exp Script' tab for multi-experiment analysis."""
        me_widget = QWidget()
        me_layout = QVBoxLayout(me_widget)

        # ── Output Folder + Project Name ─────────────────────────
        form_top = QFormLayout()

        h_out = QHBoxLayout()
        self._sgm_output_folder = QLineEdit("d_LoF")
        h_out.addWidget(self._sgm_output_folder, 1)
        btn_out = QPushButton("Browse…")
        btn_out.clicked.connect(lambda: self._sgm_browse_to(self._sgm_output_folder, "folder"))
        h_out.addWidget(btn_out)
        form_top.addRow("Output Folder:", h_out)

        h_proj = QHBoxLayout()
        self._sgm_project = QLineEdit()
        self._sgm_project.setPlaceholderText("Project name (e.g. Group123_LoF)")
        h_proj.addWidget(self._sgm_project, 1)
        self._sgm_proj_warn = QLabel("")
        self._sgm_proj_warn.setFixedWidth(250)
        h_proj.addWidget(self._sgm_proj_warn)
        form_top.addRow("Project Name:", h_proj)

        self._sgm_combined_path = QLineEdit()
        self._sgm_combined_path.setReadOnly(True)
        self._sgm_combined_path.setStyleSheet("background: #f0f0f0;")
        form_top.addRow("Combined Path:", self._sgm_combined_path)
        self._sgm_output_folder.textChanged.connect(self._sgm_update_combined_path)
        self._sgm_project.textChanged.connect(self._sgm_update_combined_path)

        me_layout.addLayout(form_top)

        # ── Experiment List ──────────────────────────────────────
        h_exp_title = QHBoxLayout()
        h_exp_title.addWidget(QLabel("── Experiment Pairs ──"))
        self._sgm_exp_name_error = QLabel("")
        self._sgm_exp_name_error.setStyleSheet("color: red; font-weight: bold;")
        h_exp_title.addWidget(self._sgm_exp_name_error)
        h_exp_title.addStretch()
        me_layout.addLayout(h_exp_title)

        self._sgm_exp_table = QTableWidget(0, 5)
        self._sgm_exp_table.setHorizontalHeaderLabels(
            ["Exp Name", "Input Sample", "Input Run Dir", "Exp Sample", "Exp Run Dir"])
        self._sgm_exp_table.horizontalHeader().setStretchLastSection(True)
        self._sgm_exp_table.setSelectionBehavior(QTableWidget.SelectRows)
        self._sgm_exp_table.setSelectionMode(QTableWidget.SingleSelection)
        self._sgm_exp_table.setMinimumHeight(120)
        self._sgm_exp_table.setMaximumHeight(200)
        # Column widths
        for col, w in enumerate([100, 100, 250, 100, 250]):
            self._sgm_exp_table.setColumnWidth(col, w)
        self._sgm_exp_table.cellChanged.connect(self._sgm_on_cell_changed)
        me_layout.addWidget(self._sgm_exp_table)

        # ── Buttons below exp list ───────────────────────────────
        btn_row1 = QHBoxLayout()
        btn_add_exp = QPushButton("[+] Add Experiment")
        btn_add_exp.clicked.connect(self._sgm_add_experiment)
        btn_row1.addWidget(btn_add_exp)
        btn_del_exp = QPushButton("[-] Delete Selected")
        btn_del_exp.clicked.connect(self._sgm_delete_experiment)
        btn_row1.addWidget(btn_del_exp)
        btn_row1.addWidget(QLabel("  "))
        btn_save_exp = QPushButton("Save List…")
        btn_save_exp.setToolTip("Save experiment list to a .csv.exppair file")
        btn_save_exp.clicked.connect(self._sgm_save_exp_list)
        btn_row1.addWidget(btn_save_exp)
        btn_load_exp = QPushButton("Load List…")
        btn_load_exp.setToolTip("Load experiments from a .csv.exppair file (appends to current list)")
        btn_load_exp.clicked.connect(self._sgm_load_exp_list)
        btn_row1.addWidget(btn_load_exp)
        btn_row1.addStretch()
        me_layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        btn_row2.addWidget(QLabel("Fill selected row:"))
        btn_inp_task = QPushButton("<- Input: Use Selected Task")
        btn_inp_task.clicked.connect(lambda: self._sgm_use_selected_task("input"))
        btn_row2.addWidget(btn_inp_task)
        btn_inp_manual = QPushButton("Input: Manual Dir")
        btn_inp_manual.clicked.connect(lambda: self._sgm_manual_select("input"))
        btn_row2.addWidget(btn_inp_manual)
        btn_row2.addWidget(QLabel("  |  "))
        btn_exp_task = QPushButton("<- Exp: Use Selected Task")
        btn_exp_task.clicked.connect(lambda: self._sgm_use_selected_task("exp"))
        btn_row2.addWidget(btn_exp_task)
        btn_exp_manual = QPushButton("Exp: Manual Dir")
        btn_exp_manual.clicked.connect(lambda: self._sgm_manual_select("exp"))
        btn_row2.addWidget(btn_exp_manual)
        btn_row2.addStretch()
        me_layout.addLayout(btn_row2)

        # ── Sequence Settings (shared) ───────────────────────────
        me_layout.addWidget(QLabel("── Sequence Settings ──"))

        seq_form = QFormLayout()

        h_cds = QHBoxLayout()
        self._sgm_cds_start = QSpinBox()
        self._sgm_cds_start.setRange(0, 100000)
        self._sgm_cds_start.setValue(0)
        self._sgm_cds_start.setToolTip("cdn_template_cds_start from config YAML (0-based nt offset)")
        self._sgm_cds_start.setFocusPolicy(Qt.StrongFocus)
        self._sgm_cds_start.installEventFilter(self)
        h_cds.addWidget(QLabel("CDS Start:"))
        h_cds.addWidget(self._sgm_cds_start)
        self._sgm_cds_end = QSpinBox()
        self._sgm_cds_end.setRange(0, 100000)
        self._sgm_cds_end.setValue(0)
        self._sgm_cds_end.setToolTip("cdn_template_cds_end from config YAML (0-based, exclusive). 0 = not set (use 'Fill from Config YAML' or 'Load SURF4 Settings')")
        self._sgm_cds_end.setFocusPolicy(Qt.StrongFocus)
        self._sgm_cds_end.installEventFilter(self)
        h_cds.addWidget(QLabel("CDS End:"))
        h_cds.addWidget(self._sgm_cds_end)
        btn_fill_cds = QPushButton("Fill from Config YAML")
        btn_fill_cds.clicked.connect(self._sgm_fill_cds_from_config)
        h_cds.addWidget(btn_fill_cds)
        btn_load_surf4 = QPushButton("Load SURF4 Settings")
        btn_load_surf4.setToolTip("Load built-in SURF4 example: CDS 110-920, WT DNA/AA, TM brackets")
        btn_load_surf4.clicked.connect(self._sgm_load_surf4_settings)
        h_cds.addWidget(btn_load_surf4)
        h_cds.addStretch()
        seq_form.addRow("CDS Range:", h_cds)

        # WT DNA (full)
        h_dna_full_btns = QHBoxLayout()
        btn_fill_dna = QPushButton("Fill from Config FASTA")
        btn_fill_dna.clicked.connect(self._sgm_fill_dna_from_fasta)
        h_dna_full_btns.addWidget(btn_fill_dna)
        h_dna_full_btns.addStretch()
        seq_form.addRow("", h_dna_full_btns)

        self._sgm_wt_dna_full = QTextEdit()
        self._sgm_wt_dna_full.setFont(QFont("Courier New", 9))
        self._sgm_wt_dna_full.setMaximumHeight(50)
        self._sgm_wt_dna_full.setPlainText("")
        self._sgm_wt_dna_full.setToolTip("Full-length WT DNA from template FASTA (for QC)")
        seq_form.addRow("WT DNA:", self._sgm_wt_dna_full)

        # WT DNA (sliced)
        h_slice_btns = QHBoxLayout()
        btn_slice = QPushButton("Slice")
        btn_slice.setToolTip("Slice full WT DNA with CDS Start / End")
        btn_slice.clicked.connect(self._sgm_slice_dna)
        h_slice_btns.addWidget(btn_slice)
        btn_translate = QPushButton("Translate DNA → AA")
        btn_translate.clicked.connect(self._sgm_translate_dna)
        h_slice_btns.addWidget(btn_translate)
        h_slice_btns.addStretch()
        seq_form.addRow("", h_slice_btns)

        self._sgm_wt_dna_sliced = QTextEdit()
        self._sgm_wt_dna_sliced.setFont(QFont("Courier New", 9))
        self._sgm_wt_dna_sliced.setMaximumHeight(50)
        self._sgm_wt_dna_sliced.setPlainText("")
        self._sgm_wt_dna_sliced.setPlaceholderText("CDS-sliced WT DNA sequence (use 'Fill from Config FASTA' + 'Slice', or 'Load SURF4 Settings')")
        self._sgm_wt_dna_sliced.setToolTip("CDS-sliced WT DNA — used for script generation")
        seq_form.addRow("WT DNA (sliced):", self._sgm_wt_dna_sliced)

        self._sgm_wt_aa = QTextEdit()
        self._sgm_wt_aa.setFont(QFont("Courier New", 9))
        self._sgm_wt_aa.setMaximumHeight(50)
        self._sgm_wt_aa.setPlainText("")
        self._sgm_wt_aa.setPlaceholderText("WT amino acid sequence (use 'Translate DNA → AA' or 'Load SURF4 Settings')")
        seq_form.addRow("WT AA:", self._sgm_wt_aa)

        h_brackets = QHBoxLayout()
        self._sgm_brackets = QLineEdit("")
        self._sgm_brackets.setPlaceholderText("pairs of numbers. e.g., 24 47 63 85 90 111 114 134")
        self._sgm_brackets.setToolTip("Space-separated TM bracket positions (AA, 1-indexed, even count)")
        h_brackets.addWidget(self._sgm_brackets, 1)
        seq_form.addRow("TM Brackets:", h_brackets)

        me_layout.addLayout(seq_form)

        # Validation status
        self._sgm_seq_status = QLabel("")
        self._sgm_seq_status.setWordWrap(True)
        me_layout.addWidget(self._sgm_seq_status)

        # ── Validate + Generate + Log ────────────────────────────
        h_validate = QHBoxLayout()
        btn_validate_seq = QPushButton("Validate Sequences")
        btn_validate_seq.clicked.connect(self._sgm_validate_sequences)
        h_validate.addWidget(btn_validate_seq)
        btn_validate_exp = QPushButton("Validate Sequences from Exp")
        btn_validate_exp.setToolTip("Check all run dirs for consistent template, CDS start/end")
        btn_validate_exp.clicked.connect(self._sgm_validate_sequences_from_exp)
        h_validate.addWidget(btn_validate_exp)
        h_validate.addStretch()
        me_layout.addLayout(h_validate)
        h_gen = QHBoxLayout()
        btn_gen = QPushButton("Generate Analysis Script")
        btn_gen.setStyleSheet("font-weight: bold; padding: 6px;")
        btn_gen.clicked.connect(self._sgm_generate_script)
        h_gen.addWidget(btn_gen)
        h_gen.addWidget(QLabel("  Generate:"))
        self._sgm_chk_enrich2 = QCheckBox("Enrich2")
        self._sgm_chk_enrich2.setChecked(True)
        h_gen.addWidget(self._sgm_chk_enrich2)
        self._sgm_chk_dimsum = QCheckBox("DimSum")
        self._sgm_chk_dimsum.setChecked(True)
        h_gen.addWidget(self._sgm_chk_dimsum)
        self._sgm_chk_rosace = QCheckBox("Rosace AA")
        self._sgm_chk_rosace.setChecked(True)
        h_gen.addWidget(self._sgm_chk_rosace)
        h_gen.addWidget(QLabel("  |"))
        self._sgm_chk_hgvs = QCheckBox("HGVS CSV")
        self._sgm_chk_hgvs.setChecked(False)
        self._sgm_chk_hgvs.setToolTip(
            "Export an HGVS-compatible CSV with flattened AA mutations as rows "
            "and samples as columns (counts summed from codon level)")
        h_gen.addWidget(self._sgm_chk_hgvs)
        self._sgm_hgvs_letter = QComboBox()
        self._sgm_hgvs_letter.addItems(["1-letter", "3-letter"])
        self._sgm_hgvs_letter.setToolTip("AA code format: 1-letter (A1S, stop=X) or 3-letter (Ala1Ser, stop=Ter)")
        self._sgm_hgvs_letter.setFixedWidth(100)
        h_gen.addWidget(self._sgm_hgvs_letter)
        h_gen.addStretch()
        me_layout.addLayout(h_gen)

        self._sgm_log = QTextEdit()
        self._sgm_log.setReadOnly(True)
        self._sgm_log.setFont(QFont("Courier New", 9))
        self._sgm_log.setMaximumHeight(80)
        me_layout.addWidget(self._sgm_log)

        # ── Quick Comparison Heatmap ─────────────────────────────
        me_layout.addWidget(QLabel("── Quick Comparison Heatmap (select pair from list) ──"))

        qh_row = QHBoxLayout()
        qh_row.addWidget(QLabel("WT Treatment:"))
        self._sgm_qh_wt = QComboBox()
        self._sgm_qh_wt.addItems(["none", "exclude", "mask"])
        qh_row.addWidget(self._sgm_qh_wt)
        qh_row.addWidget(QLabel("Normalize:"))
        self._sgm_qh_norm = QComboBox()
        self._sgm_qh_norm.addItems(["none", "median", "wildtype"])
        qh_row.addWidget(self._sgm_qh_norm)
        btn_qh = QPushButton("Generate Quick Plot")
        btn_qh.setStyleSheet("font-weight: bold;")
        btn_qh.clicked.connect(self._sgm_generate_quick_heatmap)
        qh_row.addWidget(btn_qh)
        qh_row.addStretch()
        me_layout.addLayout(qh_row)

        me_layout.addWidget(QLabel(
            "  Option 1: none + none;  Option 3: exclude + wildtype"))

        self._sgm_qh_status = QLabel("")
        self._sgm_qh_status.setWordWrap(True)
        me_layout.addWidget(self._sgm_qh_status)

        self._sgm_qh_canvas = AAComparisonHeatmapWidget()
        self._sgm_qh_canvas.setMinimumHeight(200)
        me_layout.addWidget(self._sgm_qh_canvas, 1)

        # Wrap in scroll area
        me_scroll = QScrollArea()
        me_scroll.setWidgetResizable(True)
        me_scroll.setWidget(me_widget)
        self._detail_tabs.addTab(me_scroll, "Downstream Script")

    # ── Multi Exp helpers ────────────────────────────────────────────

    def _sgm_browse_to(self, line_edit, mode):
        if mode == "folder":
            result = QFileDialog.getExistingDirectory(
                self, "Select Folder",
                self._last_browse_dir or line_edit.text() or ".")
        else:
            result, _ = QFileDialog.getOpenFileName(
                self, "Select File",
                self._last_browse_dir or ".", "All files (*)")
        if result:
            self._last_browse_dir = os.path.dirname(result) if mode != "folder" else result
            line_edit.setText(result)

    def _sgm_update_combined_path(self):
        out = self._sgm_output_folder.text().strip().rstrip("/")
        proj = self._sgm_project.text().strip()
        self._sgm_combined_path.setText(f"{out}/{proj}" if out and proj else "")
        # Validate: allow [A-Za-z0-9_] only (Rosace uses as R key + dir name)
        if proj and not re.fullmatch(r'[A-Za-z0-9_]+', proj):
            self._sgm_proj_warn.setStyleSheet("color: #E67E00; font-weight: bold;")
            self._sgm_proj_warn.setText("Aa1_ only")
            self._sgm_project.setStyleSheet("border: 2px solid orange;")
        else:
            self._sgm_proj_warn.setText("")
            self._sgm_proj_warn.setStyleSheet("")
            self._sgm_project.setStyleSheet("")

    def _sgm_get_selected_run_dir(self) -> tuple:
        """Return (task_name, run_dir, error_msg) from the currently selected task row."""
        row = self._table.currentRow()
        if row < 0:
            return "", "", "No task selected in the task queue."
        name = self._cell_text(row, COL_NAME)
        status_text = self._cell_text(row, COL_STATUS)
        allowed = (TaskStatus.COMPLETED.value, TaskStatus.IMPORTED.value)
        if status_text not in allowed:
            return name, "", (
                f"Task '{name}' has status '{status_text}'. "
                "Only Completed or Imported tasks can be used.")
        # Full run dir path is stored in the tooltip of the RUNDIR cell
        run_dir = ""
        rundir_item = self._table.item(row, COL_RUNDIR)
        if rundir_item:
            run_dir = rundir_item.toolTip()
        if not run_dir and self._queue and row < len(self._queue.runners):
            run_dir = self._queue.runners[row].state.output_dir or ""
        if not run_dir:
            return name, "", (
                f"Task '{name}' has no valid run directory. "
                "Cannot use it in Multi Exp Script.")
        return name, run_dir, ""

    def _sgm_manual_select_rundir(self) -> str:
        """Open a directory dialog and return the selected path, or empty string."""
        result = QFileDialog.getExistingDirectory(
            self, "Select Run Directory",
            self._last_browse_dir or ".")
        if result:
            self._last_browse_dir = result
            # Verify it looks like a run directory
            csv_path = os.path.join(result, "result_mutation_summary.csv")
            if not os.path.isfile(csv_path):
                reply = QMessageBox.warning(
                    self, "No result_mutation_summary.csv",
                    f"'{result}' does not contain result_mutation_summary.csv.\n"
                    "Are you sure this is a valid run directory?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if reply == QMessageBox.No:
                    return ""
            return result
        return ""

    def _sgm_add_experiment(self):
        row = self._sgm_exp_table.rowCount()
        self._sgm_exp_table.insertRow(row)
        for col in range(5):
            item = QTableWidgetItem("")
            self._sgm_exp_table.setItem(row, col, item)
        self._sgm_exp_table.selectRow(row)

    def _sgm_delete_experiment(self):
        rows = self._sgm_exp_table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "No Selection", "Select an experiment row to delete.")
            return
        self._sgm_exp_table.removeRow(rows[0].row())

    def _sgm_get_selected_exp_row(self):
        rows = self._sgm_exp_table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "No Selection",
                                   "Select an experiment row in the list first.")
            return -1
        return rows[0].row()

    def _sgm_use_selected_task(self, role: str):
        """Fill the selected experiment row's input or exp fields from the task table."""
        exp_row = self._sgm_get_selected_exp_row()
        if exp_row < 0:
            return
        name, run_dir, error = self._sgm_get_selected_run_dir()
        if error:
            QMessageBox.warning(self, "Cannot Use Task", error)
            return
        if role == "input":
            self._sgm_exp_table.item(exp_row, 1).setText(name)
            self._sgm_exp_table.item(exp_row, 2).setText(run_dir)
            self._sgm_exp_table.item(exp_row, 2).setToolTip(run_dir)
        else:
            self._sgm_exp_table.item(exp_row, 3).setText(name)
            self._sgm_exp_table.item(exp_row, 4).setText(run_dir)
            self._sgm_exp_table.item(exp_row, 4).setToolTip(run_dir)
        self._sgm_validate_exp_row(exp_row)

    def _sgm_manual_select(self, role: str):
        """Manually select a run directory for input/exp."""
        exp_row = self._sgm_get_selected_exp_row()
        if exp_row < 0:
            return
        run_dir = self._sgm_manual_select_rundir()
        if not run_dir:
            return
        if role == "input":
            self._sgm_exp_table.item(exp_row, 2).setText(run_dir)
            self._sgm_exp_table.item(exp_row, 2).setToolTip(run_dir)
        else:
            self._sgm_exp_table.item(exp_row, 4).setText(run_dir)
            self._sgm_exp_table.item(exp_row, 4).setToolTip(run_dir)
        self._sgm_validate_exp_row(exp_row)

    def _sgm_validate_exp_row(self, row):
        """Validate a single experiment row and color cells orange/red on issues."""
        # New col order: 0=ExpName, 1=InputSample, 2=InputDir, 3=ExpSample, 4=ExpDir
        _sample_re = re.compile(r'^[A-Za-z0-9_]+$')
        for col in range(5):
            item = self._sgm_exp_table.item(row, col)
            if not item:
                continue
            text = item.text().strip()
            if col in (0, 1, 3):
                # Name fields: empty = red, invalid chars (for samples) = orange
                if not text:
                    item.setBackground(QColor(255, 200, 200))
                    item.setToolTip("This field is required.")
                elif col in (1, 3) and not _sample_re.match(text):
                    item.setBackground(QColor(255, 230, 180))
                    item.setToolTip("Sample name must contain only letters, digits, and underscores.")
                else:
                    item.setBackground(QColor(255, 255, 255))
                    item.setToolTip("")
            elif col in (2, 4):
                # Dir fields
                if not text:
                    item.setBackground(QColor(255, 200, 200))
                    item.setToolTip("Run directory is required.")
                elif not os.path.isdir(text):
                    item.setBackground(QColor(255, 200, 200))
                    item.setToolTip(f"Directory not found: {text}")
                elif not os.path.isfile(os.path.join(text, "result_mutation_summary.csv")):
                    item.setBackground(QColor(255, 230, 180))
                    item.setToolTip("result_mutation_summary.csv not found in this directory.")
                elif not os.path.isfile(os.path.join(text, "program exit normally")):
                    item.setBackground(QColor(255, 230, 180))
                    item.setToolTip("'program exit normally' not found — run may be incomplete.")
                else:
                    item.setBackground(QColor(255, 255, 255))
                    item.setToolTip(text)
        self._sgm_update_exp_name_error()

    def _sgm_update_exp_name_error(self):
        """Show/hide a red error message next to the Experiment Pairs title."""
        _sample_re = re.compile(r'^[A-Za-z0-9_]+$')
        bad_names = []
        for row in range(self._sgm_exp_table.rowCount()):
            for col in (1, 3):
                item = self._sgm_exp_table.item(row, col)
                if item:
                    text = item.text().strip()
                    if text and not _sample_re.match(text):
                        bad_names.append(text)
        if bad_names:
            self._sgm_exp_name_error.setText(
                f"⚠ Invalid sample name(s): only letters, digits, _ allowed")
        else:
            self._sgm_exp_name_error.setText("")

    def _sgm_on_cell_changed(self, row, col):
        """Re-validate a row when any cell is edited by the user."""
        self._sgm_validate_exp_row(row)

    def _sgm_save_exp_list(self):
        """Save the current experiment list to a .csv.exppair file."""
        if self._sgm_exp_table.rowCount() == 0:
            QMessageBox.information(self, "Empty", "No experiments to save.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Experiment List",
            self._last_browse_dir or ".",
            "Experiment Pair Files (*.csv.exppair);;All files (*)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)
        import csv
        try:
            with open(path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["exp_name", "input_sample", "input_run_dir",
                                 "exp_sample", "exp_run_dir"])
                for row in range(self._sgm_exp_table.rowCount()):
                    vals = []
                    for col in range(5):
                        item = self._sgm_exp_table.item(row, col)
                        vals.append(item.text().strip() if item else "")
                    writer.writerow(vals)
            QMessageBox.information(
                self, "Saved",
                f"Saved {self._sgm_exp_table.rowCount()} experiment(s) to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", str(e))

    def _sgm_load_exp_list(self):
        """Load experiments from a .csv.exppair file, appending to the current list."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Experiment List",
            self._last_browse_dir or ".",
            "Experiment Pair Files (*.csv.exppair);;CSV files (*.csv);;All files (*)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)
        import csv
        try:
            with open(path, 'r', newline='') as f:
                reader = csv.reader(f)
                header = next(reader, None)
                if not header:
                    QMessageBox.warning(self, "Empty File", "No data in file.")
                    return
                count = 0
                self._sgm_exp_table.blockSignals(True)
                for csv_row in reader:
                    if len(csv_row) < 5:
                        continue
                    row = self._sgm_exp_table.rowCount()
                    self._sgm_exp_table.insertRow(row)
                    for col in range(5):
                        self._sgm_exp_table.setItem(row, col, QTableWidgetItem(csv_row[col].strip()))
                    self._sgm_validate_exp_row(row)
                    count += 1
                self._sgm_exp_table.blockSignals(False)
            QMessageBox.information(
                self, "Loaded",
                f"Loaded {count} experiment(s) from:\n{os.path.basename(path)}")
        except Exception as e:
            self._sgm_exp_table.blockSignals(False)
            QMessageBox.critical(self, "Load Error", str(e))

    def _sgm_get_input_run_dir_from_exp_row(self):
        """Get the input run dir from the currently selected experiment row.
        Returns (run_dir, error_msg). error_msg is empty on success."""
        exp_row = self._sgm_get_selected_exp_row()
        if exp_row < 0:
            return ("", "No experiment row selected.")
        item = self._sgm_exp_table.item(exp_row, 2)  # Input Run Dir column
        run_dir = item.text().strip() if item else ""
        if not run_dir:
            return ("", f"Row {exp_row+1}: Input Run Dir is empty.")
        if not os.path.isdir(run_dir):
            return ("", f"Row {exp_row+1}: Input dir not found: {run_dir}")
        return (run_dir, "")

    @staticmethod
    def _find_config_yaml_in_run_dir(run_dir: str):
        """Find config_final_*.yaml in a run directory. Returns (cfg_path, cfg_dict) or (None, None)."""
        cfg_path = None
        try:
            for fn in os.listdir(run_dir):
                if fn.startswith("config_final_") and fn.endswith(".yaml"):
                    cfg_path = os.path.join(run_dir, fn)
                    break
        except OSError:
            pass
        if not cfg_path:
            return (None, None)
        cfg = _load_yaml_config(cfg_path)
        return (cfg_path, cfg)

    @staticmethod
    def _resolve_template_path(cfg, cfg_path):
        """Resolve template_file_path from config, handling relative paths."""
        tpl = cfg.get('template_file_path', '')
        if not tpl:
            return ''
        if not os.path.isabs(tpl):
            # Relative paths in config are relative to the working directory
            # (workspace root), not the config file location.
            # Try the original path first (in case cwd is workspace root),
            # then try resolving relative to the run dir's grandparent
            # (common pattern: workspace/project/sample/run_dir/config.yaml).
            if os.path.isfile(tpl):
                return os.path.abspath(tpl)
            # Walk up from config dir to find the file
            search_dir = os.path.dirname(cfg_path)
            for _ in range(6):
                candidate = os.path.join(search_dir, tpl)
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)
                parent = os.path.dirname(search_dir)
                if parent == search_dir:
                    break
                search_dir = parent
        return tpl

    def _sgm_load_surf4_settings(self):
        """Load SURF4 example settings from tests/config_test_SURF4_cpu.yaml."""
        surf4_config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "tests", "config_test_SURF4_cpu.yaml"
        )
        if not os.path.isfile(surf4_config_path):
            QMessageBox.warning(
                self, "File Not Found",
                f"SURF4 config not found:\n{surf4_config_path}")
            return
        # Read config YAML
        with open(surf4_config_path, 'r') as f:
            cfg = yaml.safe_load(f)
        cds_start = cfg.get('cdn_template_cds_start', 0)
        cds_end = cfg.get('cdn_template_cds_end', 0)
        tpl_rel = cfg.get('template_file_path', '')
        if not tpl_rel:
            QMessageBox.warning(
                self, "No Template",
                "SURF4 config does not contain template_file_path.")
            return
        # Resolve template path relative to workspace root (where this script lives)
        workspace_root = os.path.dirname(os.path.abspath(__file__))
        tpl_path = os.path.join(workspace_root, tpl_rel) if not os.path.isabs(tpl_rel) else tpl_rel
        if not os.path.isfile(tpl_path):
            QMessageBox.warning(
                self, "File Not Found",
                f"Template FASTA not found:\n{tpl_path}")
            return
        # Read template FASTA
        seq_lines = []
        with open(tpl_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('>'):
                    continue
                seq_lines.append(line)
        full_seq = ''.join(seq_lines).upper()
        if not full_seq:
            QMessageBox.warning(self, "Empty", f"No sequence in:\n{tpl_path}")
            return
        if cds_end == 0 or cds_end is None:
            cds_end = len(full_seq)
        # Set CDS
        self._sgm_cds_start.setValue(cds_start)
        self._sgm_cds_end.setValue(cds_end)
        # Set full DNA and slice
        self._sgm_wt_dna_full.setPlainText(full_seq)
        cds_seq = full_seq[cds_start:cds_end]
        self._sgm_wt_dna_sliced.setPlainText(cds_seq)
        # Translate to AA
        aa_list = []
        for i in range(0, len(cds_seq) - 2, 3):
            codon = cds_seq[i:i+3]
            aa3 = CODON_TO_AA.get(codon, 'Xaa')
            aa_list.append(AA_3TO1.get(aa3, 'X'))
        aa_seq = ''.join(aa_list)
        self._sgm_wt_aa.setPlainText(aa_seq)
        # TM brackets (SURF4-specific, not in config YAML)
        self._sgm_brackets.setText(SURF4_STORED_BRACKETS)
        # Status
        self._sgm_seq_status.setText(
            f"Loaded SURF4 from config: CDS [{cds_start}:{cds_end}], "
            f"DNA {len(cds_seq)} nt, AA {len(aa_seq)} aa, "
            f"{len(SURF4_STORED_BRACKETS.split())} bracket positions")
        self._sgm_seq_status.setStyleSheet("color: green;")

    def _sgm_fill_cds_from_config(self):
        """Fill CDS start/end from the selected experiment row's input run dir config."""
        run_dir, error = self._sgm_get_input_run_dir_from_exp_row()
        if error:
            QMessageBox.warning(self, "Cannot Read Config", error)
            return
        cfg_path, cfg = self._find_config_yaml_in_run_dir(run_dir)
        if not cfg_path or not cfg:
            QMessageBox.warning(self, "Config Not Found",
                                "No config_final_*.yaml found in run dir.")
            return
        self._sgm_cds_start.setValue(cfg.get("cdn_template_cds_start", 0))
        self._sgm_cds_end.setValue(cfg.get("cdn_template_cds_end", 0))

    def _sgm_fill_dna_from_fasta(self):
        """Fill full WT DNA from the selected experiment row's input run dir config."""
        run_dir, error = self._sgm_get_input_run_dir_from_exp_row()
        if error:
            QMessageBox.warning(self, "Cannot Read Config", error)
            return
        cfg_path, cfg = self._find_config_yaml_in_run_dir(run_dir)
        if not cfg_path or not cfg:
            QMessageBox.warning(self, "Config Not Found",
                                "No config_final_*.yaml found in run dir.")
            return
        tpl = self._resolve_template_path(cfg, cfg_path)
        if not tpl:
            QMessageBox.warning(
                self, "No Template",
                f"Config does not contain 'template_file_path':\n{cfg_path}")
            return
        if not os.path.isfile(tpl):
            QMessageBox.warning(self, "File Not Found",
                                f"Template FASTA not found:\n{tpl}")
            return
        # Read FASTA — concatenate all non-header lines
        seq_lines = []
        with open(tpl, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('>'):
                    continue
                seq_lines.append(line)
        full_seq = ''.join(seq_lines).upper()
        if not full_seq:
            QMessageBox.warning(self, "Empty", f"No sequence found in:\n{tpl}")
            return
        # Fill full DNA and CDS range from config
        self._sgm_wt_dna_full.setPlainText(full_seq)
        cds_start = cfg.get('cdn_template_cds_start', 0)
        cds_end = cfg.get('cdn_template_cds_end', len(full_seq))
        self._sgm_cds_start.setValue(cds_start)
        self._sgm_cds_end.setValue(cds_end)
        # Auto-slice
        cds = full_seq[cds_start:cds_end]
        self._sgm_wt_dna_sliced.setPlainText(cds)
        self._sgm_seq_status.setText(
            f"Loaded from {os.path.basename(tpl)}: full={len(full_seq)} nt, "
            f"sliced [{cds_start}:{cds_end}]={len(cds)} nt")
        self._sgm_seq_status.setStyleSheet("color: green;")

    def _sgm_slice_dna(self):
        """Slice the full WT DNA with current CDS Start / End."""
        full = self._sgm_wt_dna_full.toPlainText().replace('\n', '').replace(' ', '')
        if not full:
            QMessageBox.warning(self, "Empty",
                                "WT DNA (full) is empty. Use 'Fill from Config FASTA' first.")
            return
        cds_start = self._sgm_cds_start.value()
        cds_end = self._sgm_cds_end.value()
        if cds_end <= cds_start:
            QMessageBox.warning(self, "Invalid Range",
                                "CDS End must be greater than CDS Start.")
            return
        if cds_end > len(full):
            QMessageBox.warning(self, "Out of Range",
                                f"CDS End ({cds_end}) exceeds full DNA length ({len(full)}).")
            return
        cds = full[cds_start:cds_end]
        self._sgm_wt_dna_sliced.setPlainText(cds)
        self._sgm_seq_status.setText(
            f"Sliced [{cds_start}:{cds_end}] = {len(cds)} nt from full ({len(full)} nt)")
        self._sgm_seq_status.setStyleSheet("color: green;")

    @staticmethod
    def _translate_dna(dna: str) -> str:
        """Translate a DNA string to a 1-letter amino acid sequence."""
        aa = []
        seq = dna.upper().strip()
        for i in range(0, len(seq) - len(seq) % 3, 3):
            codon = seq[i:i + 3]
            aa3 = CODON_TO_AA.get(codon)
            if aa3:
                aa.append(AA_3TO1.get(aa3, '?'))
            else:
                aa.append('?')
        return ''.join(aa)

    def _sgm_translate_dna(self):
        """Translate the WT DNA (sliced) field to WT AA."""
        dna = self._sgm_wt_dna_sliced.toPlainText().replace('\n', '').replace(' ', '')
        if not dna:
            QMessageBox.warning(self, "Empty", "WT DNA (sliced) field is empty.")
            return
        aa = self._translate_dna(dna)
        self._sgm_wt_aa.setPlainText(aa)

    def _sgm_validate_sequences(self):
        """Validate WT DNA (sliced), WT AA, and brackets consistency."""
        dna = self._sgm_wt_dna_sliced.toPlainText().replace('\n', '').replace(' ', '').upper()
        aa = self._sgm_wt_aa.toPlainText().replace('\n', '').replace(' ', '')
        brackets_text = self._sgm_brackets.text().strip()

        issues = []

        cds_start = self._sgm_cds_start.value()
        cds_end = self._sgm_cds_end.value()
        expected_dna_len = cds_end - cds_start

        if not dna:
            issues.append("WT DNA (sliced) is empty.")
        else:
            bad_chars = set(dna) - set('ATCG')
            if bad_chars:
                issues.append(f"WT DNA contains non-ATCG characters: {bad_chars}")
            if len(dna) % 3 != 0:
                issues.append(f"WT DNA length ({len(dna)}) is not divisible by 3.")
            if expected_dna_len > 0 and len(dna) != expected_dna_len:
                msg = (f"WT DNA length ({len(dna)}) does not match CDS range "
                       f"{cds_start}–{cds_end} (expected {expected_dna_len} nt).")
                self._sgm_seq_status.setText(f"❌ {msg}")
                self._sgm_seq_status.setStyleSheet("color: red; font-weight: bold;")
                return False

        if not aa:
            issues.append("WT AA is empty.")

        if dna and aa:
            expected_aa_len = len(dna) // 3
            if expected_aa_len != len(aa):
                issues.append(
                    f"Length mismatch: DNA {len(dna)} nt / 3 = {expected_aa_len} codons, "
                    f"but AA has {len(aa)} residues.")
            if len(dna) % 3 == 0:
                translated = self._translate_dna(dna)
                if translated != aa:
                    for pos, (t, a) in enumerate(zip(translated, aa)):
                        if t != a:
                            issues.append(
                                f"Translation mismatch at position {pos+1}: "
                                f"DNA translates to '{t}' but AA has '{a}'.")
                            break

        if brackets_text:
            parts = brackets_text.split()
            try:
                nums = [int(x) for x in parts]
            except ValueError:
                issues.append("Brackets contain non-integer values.")
                nums = []
            if nums:
                if len(nums) % 2 != 0:
                    issues.append(f"Brackets must come in pairs (got {len(nums)} values).")
                if nums != sorted(nums):
                    issues.append("Bracket values must be in increasing order.")
                if aa and nums:
                    max_pos = len(aa)
                    out_of_range = [n for n in nums if n < 1 or n > max_pos]
                    if out_of_range:
                        issues.append(
                            f"Bracket positions out of range (1..{max_pos}): {out_of_range}")

        if issues:
            self._sgm_seq_status.setText("⚠ " + " | ".join(issues))
            self._sgm_seq_status.setStyleSheet("color: #E67E00; font-weight: bold;")
        else:
            self._sgm_seq_status.setText(
                f"✓ All valid: {len(dna)} nt → {len(aa)} aa, "
                f"{len(brackets_text.split()) // 2} bracket pair(s)")
            self._sgm_seq_status.setStyleSheet("color: green; font-weight: bold;")
        return len(issues) == 0

    def _sgm_validate_sequences_from_exp(self):
        """Check all run dirs in the experiment list for consistent template/CDS and row counts."""
        if self._sgm_exp_table.rowCount() == 0:
            QMessageBox.information(self, "No Experiments", "Add experiment rows first.")
            return
        warnings = []
        first_template = None
        first_cds_start = None
        first_cds_end = None
        row_counts = {}  # label -> row_count

        for row in range(self._sgm_exp_table.rowCount()):
            for col, role in [(2, "Input"), (4, "Exp")]:
                item = self._sgm_exp_table.item(row, col)
                run_dir = item.text().strip() if item else ""
                if not run_dir or not os.path.isdir(run_dir):
                    continue

                label = f"Row {row+1} {role}"

                # Check config consistency
                cfg_path, cfg = self._find_config_yaml_in_run_dir(run_dir)
                if not cfg_path:
                    warnings.append(f"{label}: no config_final_*.yaml found.")
                elif not cfg:
                    warnings.append(f"{label}: cannot load config YAML.")
                else:
                    tpl = cfg.get("template_file_path", "")
                    cds_s = cfg.get("cdn_template_cds_start", None)
                    cds_e = cfg.get("cdn_template_cds_end", None)

                    if first_template is None:
                        first_template = tpl
                        first_cds_start = cds_s
                        first_cds_end = cds_e
                    else:
                        if tpl != first_template:
                            warnings.append(
                                f"{label}: template_file_path differs "
                                f"('{tpl}' vs '{first_template}').")
                        if cds_s != first_cds_start:
                            warnings.append(
                                f"{label}: cdn_template_cds_start={cds_s} "
                                f"differs from first ({first_cds_start}).")
                        if cds_e != first_cds_end:
                            warnings.append(
                                f"{label}: cdn_template_cds_end={cds_e} "
                                f"differs from first ({first_cds_end}).")

                # Check result_mutation_summary.csv row count
                csv_path = os.path.join(run_dir, "result_mutation_summary.csv")
                if os.path.isfile(csv_path):
                    try:
                        with open(csv_path, 'r') as f:
                            n_lines = sum(1 for _ in f)
                        row_counts[label] = n_lines
                    except OSError:
                        warnings.append(f"{label}: cannot read result_mutation_summary.csv.")

        # Check row count consistency
        if row_counts:
            counts = set(row_counts.values())
            if len(counts) > 1:
                detail = ", ".join(f"{k}: {v}" for k, v in row_counts.items())
                warnings.append(
                    f"result_mutation_summary.csv row counts differ: {detail}")

        # Build summary
        n_checked = len(row_counts)
        count_summary = ""
        if row_counts:
            counts = set(row_counts.values())
            if len(counts) == 1:
                count_summary = f", result CSV rows={counts.pop()}"
            else:
                count_summary = f", result CSV rows DIFFER (see warnings)"

        if warnings:
            QMessageBox.warning(
                self, "Consistency Warnings",
                "The following differences were found across run dirs:\n\n"
                + "\n".join(f"  • {w}" for w in warnings))
        else:
            QMessageBox.information(
                self, "Consistency OK",
                f"All {n_checked} run dirs have consistent template_file_path, "
                f"cds_start={first_cds_start}, cds_end={first_cds_end}"
                f"{count_summary}.")

    def _sgm_collect_experiments(self):
        """Collect experiment list from the table, returning (list, errors, warnings)."""
        experiments = []
        errors = []
        warnings = []
        seen_names = set()
        seen_dirs = set()

        for row in range(self._sgm_exp_table.rowCount()):
            exp_name = (self._sgm_exp_table.item(row, 0) or QTableWidgetItem("")).text().strip()
            inp_sample = (self._sgm_exp_table.item(row, 1) or QTableWidgetItem("")).text().strip()
            inp_dir = (self._sgm_exp_table.item(row, 2) or QTableWidgetItem("")).text().strip()
            exp_sample = (self._sgm_exp_table.item(row, 3) or QTableWidgetItem("")).text().strip()
            exp_dir = (self._sgm_exp_table.item(row, 4) or QTableWidgetItem("")).text().strip()

            if not exp_name:
                errors.append(f"Row {row+1}: Exp Name is empty.")
            if not inp_sample:
                errors.append(f"Row {row+1}: Input Sample name is empty.")
            elif not re.match(r'^[A-Za-z0-9_]+$', inp_sample):
                errors.append(f"Row {row+1}: Input Sample '{inp_sample}' must contain only letters, digits, and underscores.")
            if not exp_sample:
                errors.append(f"Row {row+1}: Exp Sample name is empty.")
            elif not re.match(r'^[A-Za-z0-9_]+$', exp_sample):
                errors.append(f"Row {row+1}: Exp Sample '{exp_sample}' must contain only letters, digits, and underscores.")
            if not inp_dir:
                errors.append(f"Row {row+1}: Input Run Dir is empty.")
            elif not os.path.isdir(inp_dir):
                errors.append(f"Row {row+1}: Input dir not found: {inp_dir}")
            elif not os.path.isfile(os.path.join(inp_dir, "result_mutation_summary.csv")):
                errors.append(f"Row {row+1}: result_mutation_summary.csv missing in input dir.")
            if not exp_dir:
                errors.append(f"Row {row+1}: Exp Run Dir is empty.")
            elif not os.path.isdir(exp_dir):
                errors.append(f"Row {row+1}: Exp dir not found: {exp_dir}")
            elif not os.path.isfile(os.path.join(exp_dir, "result_mutation_summary.csv")):
                errors.append(f"Row {row+1}: result_mutation_summary.csv missing in exp dir.")

            # Sentinel check
            for label, d in [("Input", inp_dir), ("Exp", exp_dir)]:
                if d and os.path.isdir(d) and not os.path.isfile(os.path.join(d, "program exit normally")):
                    warnings.append(f"Row {row+1} {label}: 'program exit normally' not found.")

            # Duplicates (soft warnings)
            if exp_name and exp_name in seen_names:
                warnings.append(f"Row {row+1}: Duplicate Exp Name '{exp_name}'.")
            seen_names.add(exp_name)
            for d in [inp_dir, exp_dir]:
                if d and d in seen_dirs:
                    warnings.append(f"Row {row+1}: Duplicate run dir: {d}")
                seen_dirs.add(d)
            if inp_sample and exp_sample and inp_sample == exp_sample:
                warnings.append(f"Row {row+1}: Input and Exp sample names are identical.")

            experiments.append({
                "exp_name": exp_name,
                "input_sample": inp_sample,
                "exp_sample": exp_sample,
                "input_dir": inp_dir,
                "exp_dir": exp_dir,
            })

        return experiments, errors, warnings

    def _sgm_generate_script(self):
        """Generate multi-experiment downstream analysis files."""
        project = self._sgm_project.text().strip()
        output_folder = self._sgm_output_folder.text().strip()
        wt_dna = self._sgm_wt_dna_sliced.toPlainText().replace('\n', '').replace(' ', '')
        wt_aa = self._sgm_wt_aa.toPlainText().replace('\n', '').replace(' ', '')
        brackets = self._sgm_brackets.text().strip()
        cds_start = self._sgm_cds_start.value()
        cds_end = self._sgm_cds_end.value()

        # Top-level validation
        top_errors = []
        if not project:
            top_errors.append("Project Name is empty.")
        if not output_folder:
            top_errors.append("Output Folder is empty.")
        if not wt_dna:
            top_errors.append("WT DNA is empty.")
        elif cds_end > cds_start and len(wt_dna) != (cds_end - cds_start):
            top_errors.append(
                f"WT DNA length ({len(wt_dna)}) does not match CDS range "
                f"{cds_start}–{cds_end} (expected {cds_end - cds_start} nt).")
        if not wt_aa:
            top_errors.append("WT AA is empty.")

        if self._sgm_exp_table.rowCount() == 0:
            top_errors.append("No experiments in the list. Click [+] Add Experiment.")

        experiments, exp_errors, exp_warnings = self._sgm_collect_experiments()
        all_errors = top_errors + exp_errors

        if all_errors:
            QMessageBox.critical(self, "Validation Errors",
                                 "Cannot generate:\n\n" + "\n".join(all_errors[:20]))
            return

        if exp_warnings:
            reply = QMessageBox.warning(
                self, "Warnings",
                "The following issues were detected:\n\n"
                + "\n".join(f"  • {w}" for w in exp_warnings[:15])
                + "\n\nProceed anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No:
                return

        gen_enrich2 = self._sgm_chk_enrich2.isChecked()
        gen_dimsum = self._sgm_chk_dimsum.isChecked()
        gen_rosace = self._sgm_chk_rosace.isChecked()
        gen_hgvs = self._sgm_chk_hgvs.isChecked()

        if not gen_enrich2 and not gen_dimsum and not gen_rosace and not gen_hgvs:
            QMessageBox.warning(self, "Nothing Selected",
                                "At least one output format must be checked.")
            return

        generated = []
        try:
            if gen_enrich2 or gen_dimsum or gen_rosace:
                generated.extend(generate_downstream_scripts(
                    project=project,
                    output_folder=output_folder,
                    experiments=experiments,
                    dimsum=gen_dimsum,
                    enrich2=gen_enrich2,
                    rosace_aa=gen_rosace,
                    wt_dna=wt_dna,
                    wt_aa=wt_aa,
                    brackets=brackets,
                    cds_start=cds_start,
                    cds_end=cds_end,
                ))
            if gen_hgvs:
                use_three = self._sgm_hgvs_letter.currentIndex() == 1
                hgvs_path = generate_hgvs_csv(
                    project=project,
                    output_folder=output_folder,
                    experiments=experiments,
                    use_three_letter=use_three,
                    cds_start=cds_start,
                    cds_end=cds_end,
                )
                generated.append(hgvs_path)
        except Exception as e:
            QMessageBox.critical(self, "Generation Error", str(e))
            return

        log_lines = [f"Generated {len(generated)} file(s) for project '{project}':"]
        for p in generated:
            log_lines.append(f"  {p}")
        log_lines.append("")
        log_lines.append(f"Experiment pairs ({len(experiments)}):")
        for i, exp in enumerate(experiments, 1):
            log_lines.append(f"  {i}. {exp['exp_name']}: "
                             f"{exp['input_sample']} vs {exp['exp_sample']}")
        self._sgm_log.setPlainText("\n".join(log_lines))

    def _sgm_generate_quick_heatmap(self):
        """Generate quick heatmap for the selected experiment pair."""
        exp_row = self._sgm_get_selected_exp_row()
        if exp_row < 0:
            self._sgm_qh_status.setStyleSheet("color: red;")
            self._sgm_qh_status.setText("Select an experiment row first.")
            return

        inp_dir = (self._sgm_exp_table.item(exp_row, 2) or QTableWidgetItem("")).text().strip()
        exp_dir = (self._sgm_exp_table.item(exp_row, 4) or QTableWidgetItem("")).text().strip()

        errors = []
        if not inp_dir:
            errors.append("Input run dir not set.")
        if not exp_dir:
            errors.append("Exp run dir not set.")
        if errors:
            self._sgm_qh_status.setStyleSheet("color: red;")
            self._sgm_qh_status.setText(" | ".join(errors))
            return

        input_csv = os.path.join(inp_dir, "result_mutation_summary.csv")
        exp_csv = os.path.join(exp_dir, "result_mutation_summary.csv")
        for label, p in [("Input", input_csv), ("Exp", exp_csv)]:
            if not os.path.isfile(p):
                self._sgm_qh_status.setStyleSheet("color: red;")
                self._sgm_qh_status.setText(f"{label}: result_mutation_summary.csv not found.")
                return

        start_codon_nt = self._sgm_cds_start.value() + 1
        wt_sel = self._sgm_qh_wt.currentText()
        wt_treatment = None if wt_sel == "none" else wt_sel
        norm_sel = self._sgm_qh_norm.currentText()

        self._sgm_qh_status.setStyleSheet("color: #888;")
        self._sgm_qh_status.setText("Computing comparison heatmap...")
        QApplication.processEvents()

        try:
            comp_df, _ = compute_aa_comparison(
                input_csv, exp_csv,
                start_codon_nt_1based=start_codon_nt,
                wt_treatment=wt_treatment,
                normalize_by_position=norm_sel,
            )
        except Exception as e:
            self._sgm_qh_status.setStyleSheet("color: red;")
            self._sgm_qh_status.setText(f"Error: {e}")
            return

        self._sgm_qh_canvas.set_data(comp_df, vmin=-2.0, vmax=2.0)

        wt_aa = self._sgm_wt_aa.toPlainText().replace('\n', '').replace(' ', '')
        self._sgm_qh_canvas.set_wt_sequence(wt_aa)

        brackets_text = self._sgm_brackets.text().strip()
        if brackets_text:
            try:
                brackets_list = [int(x) for x in brackets_text.split()]
                if len(brackets_list) >= 2 and len(brackets_list) % 2 == 0:
                    self._sgm_qh_canvas.set_brackets(brackets_list)
                else:
                    self._sgm_qh_canvas.set_brackets([])
            except ValueError:
                self._sgm_qh_canvas.set_brackets([])
        else:
            self._sgm_qh_canvas.set_brackets([])

        exp_name = (self._sgm_exp_table.item(exp_row, 0) or QTableWidgetItem("")).text().strip()
        self._sgm_qh_status.setStyleSheet("color: green;")
        n_pos = len(comp_df.columns)
        self._sgm_qh_status.setText(
            f"Heatmap for '{exp_name}': {n_pos} positions, "
            f"WT={wt_sel}, norm={norm_sel}")

    # ── Help tab helpers ────────────────────────────────────────────

    _HELP_DIR = Path(__file__).parent / "agent-skills-for-this-program" / "run-gui-instructions"
    _ROOT_DIR = Path(__file__).parent

    _HELP_BUTTONS: list[tuple[str, str]] = [
        ("Quick Start",       "help_quick_start.md"),
        ("About",             "__about__"),
        ("README",            "__readme__"),
        ("Codon Heatmap",     "help_codon_heatmap.md"),
        ("Downstream Script", "help_downstream_script.md"),
    ]

    def _load_help_text(self, filename: str) -> str:
        """Load a help markdown file. About is loaded from root ABOUT.md + ABOUT_GUI.md."""
        if filename == "__about__":
            parts = []
            for name in ("ABOUT.md", "ABOUT_GUI.md"):
                path = self._ROOT_DIR / name
                try:
                    parts.append(path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    parts.append(f"(File not found: {path})")
            return "\n\n---\n\n".join(parts)
        if filename == "__readme__":
            path = self._ROOT_DIR / "README.md"
            try:
                return path.read_text(encoding="utf-8")
            except FileNotFoundError:
                return "(File not found: README.md)"
        path = self._HELP_DIR / filename
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return f"(Help file not found: {path})"

    def _build_help_tab(self):
        """Build the Help tab with topic buttons and a content area."""
        help_widget = QWidget()
        help_layout = QVBoxLayout(help_widget)

        # Version label only
        header_layout = QHBoxLayout()
        ver_label = QLabel(f"v{__composite_version__}")
        ver_label.setStyleSheet("color: #666;")
        header_layout.addWidget(ver_label)
        header_layout.addStretch()
        help_layout.addLayout(header_layout)

        # Row of topic buttons
        btn_layout = QHBoxLayout()
        self._help_buttons: list[QPushButton] = []
        for label, filename in self._HELP_BUTTONS:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.clicked.connect(lambda checked, fn=filename, b=btn: self._on_help_button(fn, b))
            btn_layout.addWidget(btn)
            self._help_buttons.append(btn)
        btn_layout.addStretch()
        help_layout.addLayout(btn_layout)

        # Content display area (read-only, renders markdown)
        self._help_content = QTextEdit()
        self._help_content.setReadOnly(True)
        help_layout.addWidget(self._help_content, 1)

        self._detail_tabs.addTab(help_widget, "Help")

        # Show Quick Start by default
        if self._help_buttons:
            self._help_buttons[0].setChecked(True)
            self._on_help_button(self._HELP_BUTTONS[0][1], self._help_buttons[0])

    def _on_help_button(self, filename: str, active_btn: QPushButton):
        """Handle help topic button click — show content, toggle button states."""
        for btn in self._help_buttons:
            btn.setChecked(btn is active_btn)
        text = self._load_help_text(filename)
        try:
            self._help_content.setMarkdown(text)
        except AttributeError:
            # Fallback for older Qt without setMarkdown
            self._help_content.setPlainText(text)

    def _atq_browse(self, mode: str, line_edit: QLineEdit, file_filter: str = ""):
        """Browse for a file or folder and fill the given QLineEdit."""
        if mode == "folder":
            result = QFileDialog.getExistingDirectory(
                self, "Select Folder",
                self._last_browse_dir or line_edit.text() or ".")
        else:
            result, _ = QFileDialog.getOpenFileName(
                self, "Select File",
                self._last_browse_dir or os.path.dirname(line_edit.text()) or ".",
                file_filter)
        if result:
            line_edit.setText(result)
            self._last_browse_dir = (os.path.dirname(result)
                                     if mode == "file" else result)

    def _atq_update_modes(self):
        """Update the modes preview when config YAML changes."""
        cfg_path = self._atq_config.text().strip()
        if cfg_path and os.path.isfile(cfg_path):
            abbr = self._compute_modes_abbr(cfg_path)
            modes = self._get_modes_full(cfg_path)
            self._atq_modes_label.setText(
                f"Modes: {abbr}  "
                f"(Input: {modes['input_mode']}, OV: {modes['ov_mode']}, "
                f"Aln: {modes['aln_mode']}, Codon: {modes['codon_anl_mode']})")
        else:
            self._atq_modes_label.setText("Modes: (set config YAML to see modes)")

    def _atq_add_to_queue(self):
        """Validate and add a task to the running queue."""
        self._atq_output.clear()
        lines = []

        name = self._atq_name.text().strip()
        config = self._atq_config.text().strip()
        outdir = self._atq_outdir.text().strip()
        r1 = self._atq_r1.text().strip()
        r2 = self._atq_r2.text().strip()

        # Basic validation
        errors = []
        if not name:
            errors.append("Task name is empty.")
        if not config:
            errors.append("Config YAML is empty.")
        elif not os.path.isfile(config):
            errors.append(f"Config YAML not found: {config}")
        if not outdir:
            errors.append("Output Dir is empty.")
        if not r1:
            errors.append("R1 file is empty.")
        elif not os.path.isfile(r1):
            errors.append(f"R1 file not found: {r1}")
        if not r2:
            errors.append("R2 file is empty.")
        elif not os.path.isfile(r2):
            errors.append(f"R2 file not found: {r2}")

        if errors:
            for e in errors:
                lines.append(f"❌ {e}")
            self._atq_output.setPlainText("\n".join(lines))
            return

        # Duplicate check against existing tasks
        existing_names = set()
        existing_dirs = set()
        for row in range(self._table.rowCount()):
            existing_names.add(self._cell_text(row, COL_NAME))
            existing_dirs.add(self._cell_text(row, COL_OUTDIR))
        dup_warnings = []
        if name in existing_names:
            dup_warnings.append(f"Task name '{name}' already exists in the queue.")
        if outdir in existing_dirs:
            dup_warnings.append(f"Output dir '{outdir}' already exists in the queue.")

        # GPU check
        gpu_warning = ""
        if config and os.path.isfile(config):
            cfg = _load_yaml_config(config)
            modes = {
                'ov_mode': cfg.get('ov_mode', ''),
                'aln_mode': cfg.get('aln_mode', ''),
                'codon_anl_mode': cfg.get('codon_anl_mode', ''),
            }
            GPU_MODES = {'numba_gpu', 'gpu_minimap'}
            if any(v in GPU_MODES for v in modes.values()):
                if hasattr(self, '_prerun_gpu_ok') and not self._prerun_gpu_ok:
                    gpu_warning = "GPU modes are selected but GPU validation previously failed."

        # RetryX suffix warning
        import re as _re
        if _re.search(r'-Retry\d+$', name):
            dup_warnings.append(
                f"Task name '{name}' has a -RetryX suffix. "
                f"Auto-retry will not create retries with this exact name.")

        if dup_warnings or gpu_warning:
            warn_msg = "\n".join(dup_warnings)
            if gpu_warning:
                warn_msg += ("\n" if warn_msg else "") + gpu_warning
            reply = QMessageBox.warning(
                self, "Pre-Run Warnings",
                warn_msg + "\n\nDo you want to add this task anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No:
                lines.append("⚠ Task not added (user cancelled).")
                self._atq_output.setPlainText("\n".join(lines))
                return

        td = TaskDefinition(
            task_name=name,
            config_path=config,
            base_output_dir=outdir,
            r1_file_path=r1,
            r2_file_path=r2,
        )

        # Add to the queue engine
        if self._queue:
            self._queue.add_task(td)

        # Add row to the table (locked since queue is running)
        self._add_task_row(td, editable=False)
        self._lock_table()

        lines.append(f"✅ Task '{name}' added to queue successfully.")
        lines.append(f"   Config: {config}")
        lines.append(f"   Output: {outdir}")
        lines.append(f"   R1: {r1}")
        lines.append(f"   R2: {r2}")
        self._atq_output.setPlainText("\n".join(lines))
        self.statusBar().showMessage(f"Task '{name}' added to running queue", 5000)

    def _build_gpu_validation_tab(self):
        """REMOVED — GPU validation is now a button in the Pre-Run Check tab."""
        pass

    def _run_gpu_validation_prerun(self):
        """Run GPU validation and display results in the Pre-Run Check output."""
        self._prc_output.clear()
        import subprocess as sp
        lines = []
        gpu_ok = True

        # 1. nvidia-smi
        lines.append("=" * 60)
        lines.append("  nvidia-smi")
        lines.append("=" * 60)
        try:
            result = sp.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
            lines.append(result.stdout)
            if result.returncode != 0:
                lines.append(f"[stderr] {result.stderr}")
                gpu_ok = False
        except FileNotFoundError:
            lines.append("ERROR: nvidia-smi not found. NVIDIA drivers may not be installed.")
            gpu_ok = False
        except sp.TimeoutExpired:
            lines.append("ERROR: nvidia-smi timed out.")
            gpu_ok = False

        # 2. Numba CUDA test
        lines.append("")
        lines.append("=" * 60)
        lines.append("  Numba CUDA Validation")
        lines.append("=" * 60)
        test_script = (
            "import sys\n"
            "try:\n"
            "    from numba import cuda\n"
            "    if not cuda.is_available():\n"
            "        print('Numba CUDA: NOT AVAILABLE')\n"
            "        sys.exit(1)\n"
            "    device = cuda.get_current_device()\n"
            "    print(f'Numba CUDA: AVAILABLE')\n"
            "    print(f'  Device: {device.name}')\n"
            "    cc = device.compute_capability\n"
            "    print(f'  Compute Capability: {cc[0]}.{cc[1]}')\n"
            "    import numpy as np\n"
            "    a = cuda.to_device(np.ones(16, dtype=np.float32))\n"
            "    print(f'  Memory transfer test: OK ({a.size} elements)')\n"
            "except Exception as e:\n"
            "    print(f'Numba CUDA ERROR: {e}')\n"
            "    sys.exit(1)\n"
        )
        try:
            result = sp.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=30,
            )
            lines.append(result.stdout)
            if result.stderr:
                lines.append(f"[stderr] {result.stderr.strip()}")
            if result.returncode != 0:
                gpu_ok = False
        except sp.TimeoutExpired:
            lines.append("ERROR: Numba CUDA test timed out.")
            gpu_ok = False
        except Exception as e:
            lines.append(f"ERROR: Could not run Numba test: {e}")
            gpu_ok = False

        # Summary
        lines.append("")
        if gpu_ok:
            summary = "✅ GPU available and functional"
        else:
            summary = "❌ GPU not found or not functional"
        lines.append(summary)

        self._prc_status_label.setText(f"Status: {summary}")
        self._prc_output.setPlainText("\n".join(lines))

    # ── Pre-Run Check tab ──────────────────────────────────────

    def _build_prerun_check_tab(self):
        prc_widget = QWidget()
        prc_outer_layout = QHBoxLayout(prc_widget)

        # ── Left side: Pre-Run Check (original) ──────────────────────
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self._prc_status_label = QLabel("Status: Not checked")
        self._prc_status_label.setFont(QFont("Courier New", 11))
        left_layout.addWidget(self._prc_status_label)

        btn_layout = QHBoxLayout()
        btn_run = QPushButton("Run Pre-Run Check")
        btn_run.clicked.connect(lambda: self._run_prerun_check(interactive=True))
        btn_layout.addWidget(btn_run)
        btn_gpu = QPushButton("Run GPU Validation")
        btn_gpu.clicked.connect(self._run_gpu_validation_prerun)
        btn_layout.addWidget(btn_gpu)
        btn_layout.addStretch()
        left_layout.addLayout(btn_layout)

        self._prc_output = QTextEdit()
        self._prc_output.setReadOnly(True)
        self._prc_output.setFont(QFont("Courier New", 9))
        left_layout.addWidget(self._prc_output, 1)

        # ── Right side: Dry Run ──────────────────────────────────────
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(0, 0, 0, 0)

        dry_label = QLabel("Dry Run")
        dry_label.setFont(QFont("Courier New", 11))
        right_layout.addWidget(dry_label)

        dry_btn_layout = QHBoxLayout()
        self._dry_run_btn = QPushButton("Dry Run the List")
        self._dry_run_btn.clicked.connect(self._start_dry_run)
        dry_btn_layout.addWidget(self._dry_run_btn)

        self._dry_run_stop_btn = QPushButton("Stop")
        self._dry_run_stop_btn.setEnabled(False)
        self._dry_run_stop_btn.clicked.connect(self._stop_dry_run)
        dry_btn_layout.addWidget(self._dry_run_stop_btn)

        self._dry_run_clear_btn = QPushButton("Clear")
        self._dry_run_clear_btn.clicked.connect(self._clear_dry_run_output)
        dry_btn_layout.addWidget(self._dry_run_clear_btn)

        dry_btn_layout.addStretch()
        right_layout.addLayout(dry_btn_layout)

        self._dry_run_output = QTextEdit()
        self._dry_run_output.setReadOnly(True)
        self._dry_run_output.setFont(QFont("Courier New", 9))
        right_layout.addWidget(self._dry_run_output, 1)

        # ── Splitter ─────────────────────────────────────────────────
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        prc_outer_layout.addWidget(splitter)

        self._dry_run_worker = None
        self._detail_tabs.addTab(prc_widget, "Pre-Run Check")

    def _run_prerun_check(self, interactive: bool = False) -> bool:
        """Run pre-run checks. Returns True if all mandatory checks pass.

        Delegates to task_manager_core.run_prerun_checks() for the actual logic,
        then formats output with GUI-appropriate icons and runs GPU validation.

        If interactive=True, results are shown in the Pre-Run Check tab.
        Returns False if mandatory checks fail.
        """
        defs = self._collect_definitions()
        lines = []
        gpu_ok = True

        # Determine effective modes per task (GUI combo boxes)
        FOLLOW_YAML = "(follow yaml)"
        ov_override = self._combo_ov_mode.currentText()
        aln_override = self._combo_aln_mode.currentText()
        cdn_override = self._combo_codon_anl_mode.currentText()

        # Build mode_overrides dict for core function
        mode_overrides = {}
        if ov_override != FOLLOW_YAML:
            mode_overrides['ov_mode'] = ov_override
        if aln_override != FOLLOW_YAML:
            mode_overrides['aln_mode'] = aln_override
        if cdn_override != FOLLOW_YAML:
            mode_overrides['codon_anl_mode'] = cdn_override

        # Build skip set from imported/skipped rows
        skip_indices = set()
        for i in range(len(defs)):
            row_status = self._cell_text(i, COL_STATUS)
            if row_status in (TaskStatus.IMPORTED.value, TaskStatus.SKIPPED.value):
                skip_indices.add(i)

        # Run core checks
        result = core_prerun_checks(defs, mode_overrides=mode_overrides,
                                    skip_task_indices=skip_indices)

        # ── Format output lines ──────────────────────────────────────
        lines.append("=" * 60)
        lines.append("  FILE EXISTENCE CHECK")
        lines.append("=" * 60)
        non_template_errors = [e for e in result.file_errors if e not in result.template_errors]
        if non_template_errors:
            for err in non_template_errors:
                lines.append(f"  ❌ {err}")
        else:
            lines.append(f"  ✅ All input files exist for {len(defs)} task(s)")

        # Template file check
        lines.append("")
        lines.append("=" * 60)
        lines.append("  TEMPLATE FILE CHECK")
        lines.append("=" * 60)
        if result.template_errors:
            for err in result.template_errors:
                lines.append(f"  ❌ {err}")
        else:
            templates_str = ', '.join(result.checked_templates) if result.checked_templates else '(none specified)'
            lines.append(f"  ✅ Template file(s) exist: {templates_str}")

        # Input mode / file compatibility
        lines.append("")
        lines.append("=" * 60)
        lines.append("  INPUT MODE / FILE COMPATIBILITY CHECK")
        lines.append("=" * 60)
        if result.compat_warnings:
            for w in result.compat_warnings:
                lines.append(f"  ⚠ {w}")
        else:
            lines.append(f"  ✅ Input mode and file types compatible for {len(defs)} task(s)")

        # Duplicate check
        lines.append("")
        lines.append("=" * 60)
        lines.append("  DUPLICATE CHECK")
        lines.append("=" * 60)
        if result.dup_warnings:
            for w in result.dup_warnings:
                lines.append(f"  ⚠ {w}")
        else:
            lines.append(f"  ✅ No duplicate task names or output dirs")
        self._prerun_dup_warnings = result.dup_warnings

        # GPU check
        if result.gpu_needed:
            lines.append("")
            lines.append("=" * 60)
            lines.append("  GPU VALIDATION (required by selected modes)")
            lines.append("=" * 60)
            gpu_ok = self._run_gpu_check_inline(lines)
        else:
            lines.append("")
            lines.append("  ℹ No GPU modes detected — GPU check skipped.")

        # Experimental mode check
        self._prerun_exp_task_indices = result.exp_task_indices
        if result.exp_infos or result.exp_warnings:
            lines.append("")
            lines.append("=" * 60)
            lines.append("  EXPERIMENTAL MODE CHECK")
            lines.append("=" * 60)
            for info in result.exp_infos:
                lines.append(f"  ℹ {info}")
            for w in result.exp_warnings:
                lines.append(f"  ⚠ {w}")

        # Summary
        lines.append("")
        lines.append("=" * 60)
        mandatory_pass = result.file_ok
        if mandatory_pass and gpu_ok:
            summary = "✅ All checks passed"
        elif mandatory_pass and not gpu_ok:
            summary = "⚠ Files OK, but GPU check FAILED"
        else:
            summary = "❌ File check FAILED"
        lines.append(f"  {summary}")

        if interactive:
            self._prc_status_label.setText(f"Status: {summary}")
            self._prc_output.setPlainText("\n".join(lines))

        # Store results for _on_start_queue to use
        self._prerun_file_ok = mandatory_pass
        self._prerun_gpu_ok = gpu_ok
        self._prerun_gpu_needed = result.gpu_needed

        return mandatory_pass

    def _run_gpu_check_inline(self, lines: list) -> bool:
        """Run GPU validation and append results to lines. Returns True if GPU works."""
        import subprocess as sp
        gpu_ok = True

        try:
            result = sp.run(["nvidia-smi"], capture_output=True, text=True, timeout=15)
            if result.returncode != 0:
                lines.append("  ❌ nvidia-smi failed")
                gpu_ok = False
            else:
                lines.append("  ✅ nvidia-smi OK")
        except FileNotFoundError:
            lines.append("  ❌ nvidia-smi not found")
            gpu_ok = False
        except sp.TimeoutExpired:
            lines.append("  ❌ nvidia-smi timed out")
            gpu_ok = False

        test_script = (
            "import sys\n"
            "try:\n"
            "    from numba import cuda\n"
            "    if not cuda.is_available():\n"
            "        sys.exit(1)\n"
            "    d = cuda.get_current_device()\n"
            "    import numpy as np\n"
            "    a = cuda.to_device(np.ones(16, dtype=np.float32))\n"
            "    print(f'OK: {d.name}')\n"
            "except Exception as e:\n"
            "    print(f'FAIL: {e}')\n"
            "    sys.exit(1)\n"
        )
        try:
            result = sp.run(
                [sys.executable, "-c", test_script],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                lines.append(f"  ✅ Numba CUDA: {result.stdout.strip()}")
            else:
                lines.append(f"  ❌ Numba CUDA failed: {result.stdout.strip()} {result.stderr.strip()}")
                gpu_ok = False
        except sp.TimeoutExpired:
            lines.append("  ❌ Numba CUDA test timed out")
            gpu_ok = False
        except Exception as e:
            lines.append(f"  ❌ Numba CUDA test error: {e}")
            gpu_ok = False

        return gpu_ok

    # ── Dry Run methods ──────────────────────────────────────────

    def _start_dry_run(self):
        """Launch dry-run for all tasks in the list sequentially.

        Runs the pre-run check first (same as Start Queue flow).
        If mandatory checks fail, the dry run is aborted.
        """
        if self._dry_run_worker is not None and self._dry_run_worker.isRunning():
            return  # already running

        defs = self._collect_definitions()
        if not defs:
            self._dry_run_output.append("No tasks in the list.")
            return

        # ── Pre-run check (same as Start Queue) ─────────────────────
        file_ok = self._run_prerun_check(interactive=True)
        # Switch to Pre-Run Check tab so user sees results
        for tab_i in range(self._detail_tabs.count()):
            if self._detail_tabs.tabText(tab_i) == "Pre-Run Check":
                self._detail_tabs.setCurrentIndex(tab_i)
                break

        if not file_ok:
            QMessageBox.critical(self, "Pre-Run Check Failed",
                                 "Some input files are missing or paths are empty.\n"
                                 "Please fix the errors shown in the Pre-Run Check tab.\n\n"
                                 "Dry run aborted.")
            return

        # Soft warnings (GPU + duplicates) — inform but don't block dry run
        soft_warnings = []
        if self._prerun_gpu_needed and not self._prerun_gpu_ok:
            soft_warnings.append(
                "GPU validation failed but GPU modes are selected.")
        if getattr(self, '_prerun_dup_warnings', []):
            soft_warnings.append(
                "Duplicate issues detected:\n"
                + "\n".join(f"  • {w}" for w in self._prerun_dup_warnings))
        if soft_warnings:
            reply = QMessageBox.warning(
                self, "Pre-Run Warnings",
                "\n\n".join(soft_warnings)
                + "\n\nProceed with dry run anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No:
                return

        # Determine effective mode overrides (same logic as pre-run check)
        FOLLOW_YAML = "(follow yaml)"
        extra_args = []
        ov_override = self._combo_ov_mode.currentText()
        aln_override = self._combo_aln_mode.currentText()
        cdn_override = self._combo_codon_anl_mode.currentText()
        if ov_override != FOLLOW_YAML:
            extra_args.extend(["--ov_mode", ov_override])
        if aln_override != FOLLOW_YAML:
            extra_args.extend(["--aln_mode", aln_override])
        if cdn_override != FOLLOW_YAML:
            extra_args.extend(["--codon_anl_mode", cdn_override])
        extra_args.append("--dry_run")

        _BLOCK_MODES = {'fastq_file_block', 'fastq_list_block'}
        _ALLGPU_MODES = {'fastq_pair_allgpu', 'fastq_pair_list_allgpu'}
        _LIST_MODES = {'fastq_paired_list', 'fastq_list_block', 'fastq_pair_list_allgpu'}

        commands = []
        for td in defs:
            # Determine input_mode
            _im = td.input_mode_override or ''
            if not _im and td.config_path.strip() and os.path.isfile(td.config_path):
                try:
                    _cfg = _load_yaml_config(td.config_path)
                    _im = _cfg.get('input_mode', 'fastq')
                except Exception:
                    _im = 'fastq'
            if not _im:
                _im = 'fastq'

            if _im in _BLOCK_MODES:
                script = "main_workflow_blocks.py"
            elif _im in _ALLGPU_MODES:
                script = "main_workflow_allgpu.py"
            else:
                script = "main_workflow.py"

            cmd = [sys.executable, script,
                   "--config", td.config_path,
                   "--base_output_dir", td.base_output_dir]
            if _im in _LIST_MODES:
                cmd.extend(["--r1_list_path", td.r1_file_path,
                            "--r2_list_path", td.r2_file_path])
            else:
                cmd.extend(["--r1_file_path", td.r1_file_path,
                            "--r2_file_path", td.r2_file_path])
            if td.input_mode_override:
                cmd.extend(["--input_mode", td.input_mode_override])
            cmd.extend(extra_args)
            commands.append((td.task_name, cmd))

        self._dry_run_output.append(f"\n{'='*70}")
        self._dry_run_output.append(f"  DRY RUN — {len(commands)} task(s)")
        self._dry_run_output.append(f"{'='*70}")

        self._dry_run_btn.setEnabled(False)
        self._dry_run_stop_btn.setEnabled(True)

        self._dry_run_worker = _DryRunWorker(commands, sys.executable, ".")
        self._dry_run_worker.output_line.connect(self._dry_run_output.append)
        self._dry_run_worker.finished.connect(self._on_dry_run_finished)
        self._dry_run_worker.start()

    def _stop_dry_run(self):
        """Stop subsequent dry-run tasks (keep output so far)."""
        if self._dry_run_worker is not None and self._dry_run_worker.isRunning():
            self._dry_run_worker.request_stop()

    def _clear_dry_run_output(self):
        """Clear the dry-run output text box."""
        self._dry_run_output.clear()

    def _on_dry_run_finished(self):
        """Called when the dry-run worker thread finishes."""
        self._dry_run_btn.setEnabled(True)
        self._dry_run_stop_btn.setEnabled(False)

    # ── Codon Heatmap tab ────────────────────────────────────────

    def _build_codon_heatmap_tab(self):
        hm_widget = QWidget()
        hm_layout = QVBoxLayout(hm_widget)

        # Controls row
        ctrl = QHBoxLayout()
        self._hm_live_cb = QCheckBox("Live Update")
        self._hm_live_cb.setToolTip(
            "When checked, automatically reload the CSV for the selected task on every refresh cycle.")
        ctrl.addWidget(self._hm_live_cb)
        ctrl.addStretch()
        hm_layout.addLayout(ctrl)

        # Heatmap canvas
        self._hm_canvas = CodonHeatmapWidget()
        self._hm_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        hm_layout.addWidget(self._hm_canvas, 5)

        # Depth bar chart (per-position total depth) — 1/6 of heatmap height
        self._hm_depth_bar = CodonDepthBarWidget()
        self._hm_depth_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        hm_layout.addWidget(self._hm_depth_bar, 1)

        self._detail_tabs.addTab(hm_widget, "Codon Heatmap")

        # Per-task data cache:  task_index -> csv_path last used
        self._hm_cache = {}        # idx -> numpy data snapshot
        self._hm_last_idx = -1

    # ── GZ Unzip tab ────────────────────────────────────────────────

    def _build_gz_unzip_tab(self):
        """Build the GZ Unzip utility tab."""
        gz_scroll = QScrollArea()
        gz_scroll.setWidgetResizable(True)
        gz_widget = QWidget()
        gz_layout = QVBoxLayout(gz_widget)

        # ── Load from task ───────────────────────────────────────────
        load_row = QHBoxLayout()
        load_row.addWidget(QLabel("Task:"))
        self._gz_task_label = _make_selectable_label("(none)")
        load_row.addWidget(self._gz_task_label, 1)
        self._gz_btn_load = QPushButton("<- Load Selected Task")
        self._gz_btn_load.clicked.connect(self._gz_load_selected_task)
        load_row.addWidget(self._gz_btn_load)
        gz_layout.addLayout(load_row)

        # Input mode
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Input Mode:"))
        self._gz_input_mode_label = _make_selectable_label("-")
        mode_row.addWidget(self._gz_input_mode_label, 1)
        gz_layout.addLayout(mode_row)

        # Status label
        self._gz_status_label = QLabel("")
        self._gz_status_label.setStyleSheet("color: #888;")
        gz_layout.addWidget(self._gz_status_label)

        # ── Alternative output folder ────────────────────────────────
        alt_row = QHBoxLayout()
        alt_row.addWidget(QLabel("Alt output folder (optional):"))
        btn_browse_alt = QPushButton("Browse...")
        btn_browse_alt.setFixedWidth(80)
        btn_browse_alt.clicked.connect(self._gz_browse_alt_folder)
        alt_row.addWidget(btn_browse_alt)
        self._gz_alt_folder = QLineEdit()
        self._gz_alt_folder.setPlaceholderText(
            "Leave empty = unzip next to originals; or set a folder for all unzipped files")
        self._gz_alt_folder.textChanged.connect(self._gz_refresh_preview)
        alt_row.addWidget(self._gz_alt_folder, 1)
        gz_layout.addLayout(alt_row)

        # ── Preview ──────────────────────────────────────────────────
        gz_layout.addWidget(QLabel("── Preview ──"))
        self._gz_preview = QTextEdit()
        self._gz_preview.setReadOnly(True)
        self._gz_preview.setFont(QFont("Courier New", 9))
        self._gz_preview.setMinimumHeight(160)
        gz_layout.addWidget(self._gz_preview)

        # ── Start / Stop / Progress ──────────────────────────────────
        run_row = QHBoxLayout()
        self._gz_btn_start = QPushButton("Start Unzipping")
        self._gz_btn_start.setStyleSheet("font-weight: bold; padding: 6px;")
        self._gz_btn_start.setEnabled(False)
        self._gz_btn_start.clicked.connect(self._gz_start_unzip)
        run_row.addWidget(self._gz_btn_start)
        self._gz_btn_stop = QPushButton("Stop")
        self._gz_btn_stop.setFixedWidth(80)
        self._gz_btn_stop.setEnabled(False)
        self._gz_btn_stop.setToolTip(
            "Stop after the current file finishes decompressing. "
            "Already-completed files are kept.")
        self._gz_btn_stop.clicked.connect(self._gz_stop_unzip)
        run_row.addWidget(self._gz_btn_stop)
        self._gz_progress = QProgressBar()
        self._gz_progress.setValue(0)
        run_row.addWidget(self._gz_progress, 1)
        gz_layout.addLayout(run_row)

        # ── Console output ───────────────────────────────────────────
        self._gz_log = QTextEdit()
        self._gz_log.setReadOnly(True)
        self._gz_log.setFont(QFont("Courier New", 9))
        self._gz_log.setMinimumHeight(120)
        gz_layout.addWidget(self._gz_log)

        gz_layout.addStretch()
        gz_scroll.setWidget(gz_widget)
        self._detail_tabs.addTab(gz_scroll, "GZ Unzip")

        # Internal state
        self._gz_worker: _GzUnzipWorker | None = None
        self._gz_task_row = -1
        self._gz_r1_gz_files: list[str] = []  # resolved .gz paths for R1
        self._gz_r2_gz_files: list[str] = []  # resolved .gz paths for R2
        self._gz_input_mode = ""
        self._gz_r1_path = ""  # original table R1
        self._gz_r2_path = ""  # original table R2
        self._gz_config_path = ""
        self._gz_task_def = None  # TaskDefinition of loaded task

    # ── GZ Unzip helpers ─────────────────────────────────────────────

    def _gz_browse_alt_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Alternative Output Folder",
            self._last_browse_dir or ".")
        if folder:
            self._last_browse_dir = folder
            self._gz_alt_folder.setText(folder)

    def _gz_load_selected_task(self):
        """Load R1/R2 info from the currently selected task row."""
        row = self._table.currentRow()
        if row < 0:
            QMessageBox.warning(self, "No Selection", "Select a task row first.")
            return

        name = self._cell_text(row, COL_NAME)
        config_path = self._cell_text(row, COL_CONFIG)
        r1 = self._cell_text(row, COL_R1)
        r2 = self._cell_text(row, COL_R2)

        # Detect input mode (per-task override takes priority)
        input_ov = self._get_input_override(row)
        if input_ov:
            input_mode = input_ov
        else:
            cfg = _load_yaml_config(config_path) if config_path else {}
            input_mode = cfg.get('input_mode', 'fastq')

        self._gz_task_row = row
        self._gz_task_label.setText(f"[{row+1}] {name}")
        self._gz_input_mode_label.setText(input_mode)
        self._gz_input_mode = input_mode
        self._gz_r1_path = r1
        self._gz_r2_path = r2
        self._gz_config_path = config_path

        # Collect the task definition for later cloning
        self._gz_task_def = TaskDefinition(
            task_name=name,
            config_path=config_path,
            base_output_dir=self._cell_text(row, COL_OUTDIR),
            r1_file_path=r1,
            r2_file_path=r2,
        )

        # Resolve actual .gz file paths
        r1_files, r2_files = [], []
        errors = []
        if input_mode in ('fastq_paired_list', 'fastq_list_block'):
            try:
                from pe_io import _load_file_list
                if r1 and os.path.isfile(r1):
                    r1_files = _load_file_list(r1)
                else:
                    errors.append(f"R1 list file not found: {r1}")
                if r2 and os.path.isfile(r2):
                    r2_files = _load_file_list(r2)
                else:
                    errors.append(f"R2 list file not found: {r2}")
            except Exception as e:
                errors.append(f"Error reading file lists: {e}")
        else:
            if r1:
                r1_files = [r1]
            if r2:
                r2_files = [r2]

        if errors:
            self._gz_status_label.setText("Error: " + "; ".join(errors))
            self._gz_status_label.setStyleSheet("color: red;")
            self._gz_btn_start.setEnabled(False)
            self._gz_r1_gz_files = []
            self._gz_r2_gz_files = []
            self._gz_preview.clear()
            return

        # Check all files are .gz
        all_files = r1_files + r2_files
        non_gz = [f for f in all_files if not f.endswith('.gz')]
        if non_gz:
            self._gz_status_label.setText(
                f"Not all files are .gz ({len(non_gz)} non-gz). "
                "Unzip is only needed for .gz files.")
            self._gz_status_label.setStyleSheet("color: #B08000;")
            self._gz_btn_start.setEnabled(False)
            self._gz_r1_gz_files = []
            self._gz_r2_gz_files = []
            self._gz_preview.clear()
            return

        if not all_files:
            self._gz_status_label.setText("No input files found.")
            self._gz_status_label.setStyleSheet("color: red;")
            self._gz_btn_start.setEnabled(False)
            self._gz_r1_gz_files = []
            self._gz_r2_gz_files = []
            self._gz_preview.clear()
            return

        self._gz_r1_gz_files = r1_files
        self._gz_r2_gz_files = r2_files
        total = len(r1_files) + len(r2_files)
        self._gz_status_label.setText(
            f"Ready: {len(r1_files)} R1 + {len(r2_files)} R2 = {total} .gz file(s)")
        self._gz_status_label.setStyleSheet("color: green;")
        self._gz_btn_start.setEnabled(True)
        self._gz_refresh_preview()

    def _gz_compute_dest(self, gz_path: str, alt_folder: str) -> str:
        """Compute destination path for an unzipped file."""
        base = os.path.basename(gz_path)
        # Remove .gz extension
        if base.endswith('.gz'):
            base = base[:-3]
        if alt_folder:
            return os.path.join(alt_folder, base)
        else:
            return os.path.join(os.path.dirname(gz_path), base)

    def _gz_refresh_preview(self):
        """Rebuild the preview text based on current state."""
        if not self._gz_r1_gz_files and not self._gz_r2_gz_files:
            self._gz_preview.clear()
            return

        alt = self._gz_alt_folder.text().strip()
        is_list_mode = (self._gz_input_mode == 'fastq_paired_list')
        lines = []

        # R1 section
        lines.append("═══ (1) Unzip R1 files ═══")
        if is_list_mode:
            r1_list_path = self._gz_r1_path
            new_r1_list = self._gz_compute_fqlist_path(r1_list_path, alt)
            lines.append(f"  fqlist: {r1_list_path}  ->  {new_r1_list}")
            for gz in self._gz_r1_gz_files:
                dst = self._gz_compute_dest(gz, alt)
                lines.append(f"    {gz}")
                lines.append(f"      -> {dst}")
        else:
            for gz in self._gz_r1_gz_files:
                dst = self._gz_compute_dest(gz, alt)
                lines.append(f"  {gz}")
                lines.append(f"    -> {dst}")

        # R2 section
        lines.append("")
        lines.append("═══ (2) Unzip R2 files ═══")
        if is_list_mode:
            r2_list_path = self._gz_r2_path
            new_r2_list = self._gz_compute_fqlist_path(r2_list_path, alt)
            lines.append(f"  fqlist: {r2_list_path}  ->  {new_r2_list}")
            for gz in self._gz_r2_gz_files:
                dst = self._gz_compute_dest(gz, alt)
                lines.append(f"    {gz}")
                lines.append(f"      -> {dst}")
        else:
            for gz in self._gz_r2_gz_files:
                dst = self._gz_compute_dest(gz, alt)
                lines.append(f"  {gz}")
                lines.append(f"    -> {dst}")

        # New task section
        lines.append("")
        lines.append("═══ (3) New task ═══")
        lines.append("  A new task row will be created with the same config,")
        lines.append("  but R1 and R2 swapped to the unzipped file paths.")
        lines.append("")
        lines.append("  ⚠ The software does NOT track generated files.")
        lines.append("  You must delete the unzipped files manually when done.")
        lines.append("  A deletion script will be printed in the console after unzipping.")

        self._gz_preview.setPlainText("\n".join(lines))

    def _gz_compute_fqlist_path(self, original_list_path: str, alt_folder: str) -> str:
        """Compute path for the new .fqlist file pointing to unzipped files."""
        base = os.path.basename(original_list_path)
        name, ext = os.path.splitext(base)
        new_name = f"{name}_unzipped{ext}"
        if alt_folder:
            return os.path.join(alt_folder, new_name)
        else:
            return os.path.join(os.path.dirname(original_list_path), new_name)

    def _gz_start_unzip(self):
        """Start the decompression process."""
        if self._gz_worker is not None:
            QMessageBox.warning(self, "Busy", "An unzip operation is already running.")
            return

        alt = self._gz_alt_folder.text().strip()
        all_gz = self._gz_r1_gz_files + self._gz_r2_gz_files
        all_dst = [self._gz_compute_dest(f, alt) for f in all_gz]

        # Check for existing files
        existing = [(gz, dst) for gz, dst in zip(all_gz, all_dst) if os.path.isfile(dst)]
        skip_set = set()
        if existing:
            detail = "\n".join(f"  • {os.path.basename(d)}" for _, d in existing[:20])
            if len(existing) > 20:
                detail += f"\n  ... and {len(existing) - 20} more"
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle("Existing Files Detected")
            msg_box.setText(
                f"{len(existing)} output file(s) already exist:\n\n{detail}")
            btn_replace = msg_box.addButton("Replace All", QMessageBox.DestructiveRole)
            btn_skip = msg_box.addButton("Skip Existing", QMessageBox.AcceptRole)
            btn_cancel = msg_box.addButton("Cancel", QMessageBox.RejectRole)
            msg_box.setDefaultButton(btn_cancel)
            msg_box.exec()
            clicked = msg_box.clickedButton()
            if clicked == btn_cancel:
                return
            elif clicked == btn_replace:
                confirm = QMessageBox.warning(
                    self, "Confirm Replace",
                    f"This will delete {len(existing)} existing file(s) and re-decompress them.\n"
                    "Are you sure?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if confirm != QMessageBox.Yes:
                    return
                # Delete existing files before starting
                for _, dst in existing:
                    try:
                        os.remove(dst)
                    except OSError as e:
                        self._gz_log.append(f"  Warning: could not remove {dst}: {e}")
            elif clicked == btn_skip:
                skip_set = {dst for _, dst in existing}

        # Build final lists excluding skipped files
        final_gz = []
        final_dst = []
        for gz, dst in zip(all_gz, all_dst):
            if dst not in skip_set:
                final_gz.append(gz)
                final_dst.append(dst)

        if not final_gz:
            self._gz_log.append("All files already exist and were skipped. Nothing to do.")
            self._gz_status_label.setText("All files skipped (already exist).")
            self._gz_status_label.setStyleSheet("color: #B08000;")
            return

        self._gz_log.clear()
        skipped_count = len(skip_set)
        total = len(final_gz)
        if skipped_count:
            self._gz_log.append(
                f"Skipping {skipped_count} existing file(s). "
                f"Decompressing {total} remaining file(s)...")
        else:
            self._gz_log.append(f"Starting decompression of {total} file(s)...")
        self._gz_progress.setMaximum(total)
        self._gz_progress.setValue(0)
        self._gz_btn_start.setEnabled(False)
        self._gz_btn_stop.setEnabled(True)
        self._gz_btn_load.setEnabled(False)

        self._gz_worker = _GzUnzipWorker(final_gz, final_dst)
        self._gz_worker.progress.connect(self._gz_on_progress)
        self._gz_worker.finished_ok.connect(self._gz_on_finished)
        self._gz_worker.error.connect(self._gz_on_error)
        self._gz_worker.start()

    def _gz_on_progress(self, msg: str, done: int, total: int):
        self._gz_log.append(msg)
        self._gz_progress.setValue(done)

    def _gz_on_finished(self, generated_files: list, failed_files: list):
        """Handle completion: report success/failure, create fqlist files, new task, deletion script."""
        self._gz_progress.setValue(self._gz_progress.maximum())
        self._gz_btn_start.setEnabled(True)
        self._gz_btn_stop.setEnabled(False)
        self._gz_btn_load.setEnabled(True)
        self._gz_worker = None

        # Report failures
        if failed_files:
            fail_detail = "\n".join(f"  • {os.path.basename(f)}" for f in failed_files)
            self._gz_log.append(
                f"\n⚠ {len(failed_files)} file(s) FAILED:\n{fail_detail}")
            QMessageBox.warning(
                self, "Partial Failure",
                f"{len(generated_files)} file(s) decompressed successfully.\n"
                f"{len(failed_files)} file(s) failed:\n\n{fail_detail}\n\n"
                "See the console output for details.")

        alt = self._gz_alt_folder.text().strip()
        is_list_mode = (self._gz_input_mode == 'fastq_paired_list')

        # Compute new R1/R2 paths
        r1_dests = [self._gz_compute_dest(f, alt) for f in self._gz_r1_gz_files]
        r2_dests = [self._gz_compute_dest(f, alt) for f in self._gz_r2_gz_files]

        all_generated = list(generated_files)  # copy
        new_r1_path = ""
        new_r2_path = ""

        if is_list_mode:
            # Create new fqlist files
            new_r1_list = self._gz_compute_fqlist_path(self._gz_r1_path, alt)
            new_r2_list = self._gz_compute_fqlist_path(self._gz_r2_path, alt)
            try:
                os.makedirs(os.path.dirname(new_r1_list) or '.', exist_ok=True)
                with open(new_r1_list, 'w') as f:
                    f.write("\n".join(r1_dests) + "\n")
                all_generated.append(new_r1_list)
                self._gz_log.append(f"  Created R1 fqlist: {new_r1_list}")

                os.makedirs(os.path.dirname(new_r2_list) or '.', exist_ok=True)
                with open(new_r2_list, 'w') as f:
                    f.write("\n".join(r2_dests) + "\n")
                all_generated.append(new_r2_list)
                self._gz_log.append(f"  Created R2 fqlist: {new_r2_list}")
            except Exception as e:
                self._gz_log.append(f"  ERROR creating fqlist: {e}")

            new_r1_path = new_r1_list
            new_r2_path = new_r2_list
        else:
            new_r1_path = r1_dests[0] if r1_dests else ""
            new_r2_path = r2_dests[0] if r2_dests else ""

        # Create the new task row
        if self._gz_task_def and not self._queue_running:
            new_td = TaskDefinition(
                task_name=f"{self._gz_task_def.task_name}_unzipped",
                config_path=self._gz_task_def.config_path,
                base_output_dir=self._gz_task_def.base_output_dir,
                r1_file_path=new_r1_path,
                r2_file_path=new_r2_path,
            )
            self._add_task_row(new_td, editable=True)
            new_row = self._table.rowCount()
            self._gz_log.append(
                f"\n  ✓ New task added as row #{new_row}: {new_td.task_name}")
        elif self._queue_running:
            self._gz_log.append(
                "\n  Note: Queue is running — cannot add new task row now."
                f"\n  New R1: {new_r1_path}"
                f"\n  New R2: {new_r2_path}")

        # Print deletion commands
        is_win = getattr(self, '_detected_os', '') == 'Windows'
        del_cmd = "del" if is_win else "rm"
        self._gz_log.append(
            "\n═══ Deletion commands (copy & run to remove generated files) ═══")
        for f in all_generated:
            self._gz_log.append(f"{del_cmd} \"{f}\"")
        self._gz_log.append("═══ End of deletion commands ═══")

    def _gz_on_error(self, err_msg: str):
        self._gz_log.append(f"ERROR: {err_msg}")
        self._gz_btn_start.setEnabled(True)
        self._gz_btn_stop.setEnabled(False)
        self._gz_btn_load.setEnabled(True)
        self._gz_worker = None
        if "cancelled" not in err_msg.lower():
            QMessageBox.critical(self, "Unzip Failed", err_msg)

    def _gz_stop_unzip(self):
        if self._gz_worker is not None:
            self._gz_log.append(
                "Stopping... will finish current file then stop. "
                "Already-completed files are kept.")
            self._gz_worker.request_cancel()
            self._gz_btn_stop.setEnabled(False)


    # ── Status bar ───────────────────────────────────────────────────

    def _build_statusbar(self):
        # Detect OS
        import platform
        _sys = platform.system()
        if _sys == 'Linux':
            os_label_text = "OS: Linux"
        elif _sys == 'Darwin':
            os_label_text = "OS: macOS"
        elif _sys == 'Windows':
            os_label_text = "OS: Windows"
        else:
            os_label_text = f"OS: {_sys}"
        self._detected_os = _sys  # store for use elsewhere

        self._status_os      = QLabel(os_label_text)
        self._status_cpu     = QLabel("CPU: --%")
        self._status_mem     = QLabel("Mem: --%")
        self._status_running = QLabel("Running: 0")
        self._status_done    = QLabel("Done: 0")
        self._status_failed  = QLabel("Failed: 0")

        sb = self.statusBar()
        sb.addPermanentWidget(self._status_os)
        sb.addPermanentWidget(self._status_cpu)
        sb.addPermanentWidget(self._status_mem)
        sb.addPermanentWidget(self._status_running)
        sb.addPermanentWidget(self._status_done)
        sb.addPermanentWidget(self._status_failed)

    # ── Actions ──────────────────────────────────────────────────────

    def _browse_default_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Config YAML",
            self._last_browse_dir or "",
            "YAML files (*.yaml *.yml)")
        if path:
            self._config_edit.setText(path)
            self._last_browse_dir = os.path.dirname(path)

    def _on_concurrent_changed(self, value: int):
        """Dynamically update the queue's max_concurrent while running."""
        if self._queue:
            self._queue.max_concurrent = value

    def _on_mem_limit_changed(self, value: int):
        """Dynamically update the queue's memory_limit_mb while running."""
        if self._queue:
            self._queue.memory_limit_mb = value

    def _set_no_gpu_mode(self):
        """Set all mode combo boxes to CPU-only values."""
        self._combo_ov_mode.setCurrentText("numba_cpu_batch")
        self._combo_aln_mode.setCurrentText("mappy")
        self._combo_codon_anl_mode.setCurrentText("numba_cpu_para")

    def _on_font_size_changed(self, index: int):
        """Apply the selected font size to the entire application."""
        pt = self._combo_font_size.currentData()
        if pt and pt > 0:
            font = QApplication.font()
            font.setPointSize(pt)
            QApplication.setFont(font)

    def _browse_temp_folder(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Select Temp Folder",
            self._edit_temp_folder.text() or self._last_browse_dir or ".")
        if folder:
            self._edit_temp_folder.setText(folder)
            self._last_browse_dir = folder

    def _get_temp_folder(self) -> str:
        """Return the configured temp folder path, creating it if needed.
        Falls back to dmstar_temp/ in the codebase directory if not writable."""
        folder = self._edit_temp_folder.text().strip()
        if not folder:
            folder = os.path.join(".", "dmstar_temp")
        # Try creating and writing to the requested folder
        try:
            os.makedirs(folder, exist_ok=True)
            test_file = os.path.join(folder, ".write_test")
            with open(test_file, 'w') as f:
                f.write("test")
            os.remove(test_file)
            return folder
        except (OSError, PermissionError):
            pass
        # Fallback: dmstar_temp/ in the codebase directory
        codebase_dir = os.path.dirname(os.path.abspath(__file__))
        fallback = os.path.join(codebase_dir, "dmstar_temp")
        os.makedirs(fallback, exist_ok=True)
        return fallback

    def _on_add_task(self):
        """Add an empty editable row at the bottom of the table."""
        td = TaskDefinition(
            task_name="",
            config_path=self._default_config,
            base_output_dir="",
            r1_file_path="",
            r2_file_path="",
        )
        self._add_task_row(td, editable=True)
        # Invalidate stale queue so _on_start_queue rebuilds from the table
        if not self._queue_running:
            self._queue = None
        # Select the new row and start editing the name cell
        new_row = self._table.rowCount() - 1
        self._table.setCurrentCell(new_row, COL_NAME)
        self._table.editItem(self._table.item(new_row, COL_NAME))

    def _on_table_context_menu(self, pos: QPoint):
        """Right-click context menu for the task table.
        - Path columns (Config, OutDir, R1, R2): modal path editor dialog.
        - Status column: duplicate task."""
        item = self._table.itemAt(pos)
        if not item:
            return
        row = item.row()
        col = item.column()

        # ── Status column: duplicate / skip task ─────────────────
        if col == COL_STATUS:
            menu = QMenu(self)
            status_text = self._cell_text(row, COL_STATUS)
            action_dup = menu.addAction("Duplicate this task")
            action_skip = None
            if not self._queue_running and status_text == TaskStatus.QUEUED.value:
                action_skip = menu.addAction("Skip this task")
            elif self._queue_running and status_text == TaskStatus.QUEUED.value:
                action_skip = menu.addAction("Skip this task")
            chosen = menu.exec(self._table.viewport().mapToGlobal(pos))
            if chosen == action_dup:
                self._duplicate_task(row)
            elif action_skip and chosen == action_skip:
                self._on_skip_selected_row(row)
            return

        # ── Modes column: show full mode names ───────────────────
        if col == COL_MODES:
            config_path = self._cell_text(row, COL_CONFIG)
            actual_yaml = ""
            if self._queue and row < len(self._queue.runners):
                st = self._queue.runners[row].state
                if st.output_dir:
                    try:
                        for fn in os.listdir(st.output_dir):
                            if fn.startswith("config_final_") and fn.endswith(".yaml"):
                                actual_yaml = os.path.join(st.output_dir, fn)
                                break
                    except OSError:
                        pass
            modes = self._get_modes_full(config_path, actual_yaml, row=row)
            menu = QMenu(self)
            menu.addAction(f"Input:  {modes['input_mode']}")
            menu.addAction(f"OV:     {modes['ov_mode']}")
            menu.addAction(f"Aln:    {modes['aln_mode']}")
            menu.addAction(f"Codon:  {modes['codon_anl_mode']}")
            menu.exec(self._table.viewport().mapToGlobal(pos))
            return

        # ── Path columns: edit dialog ─────────────────────────────
        if col not in (COL_CONFIG, COL_OUTDIR, COL_R1, COL_R2):
            return
        if self._queue_running:
            return
        if not (item.flags() & Qt.ItemIsEditable):
            return

        # Build context menu
        menu = QMenu(self)
        col_name = HEADER_LABELS[col]
        action_edit = menu.addAction(f"Edit {col_name}...")
        chosen = menu.exec(self._table.viewport().mapToGlobal(pos))
        if chosen != action_edit:
            return

        # Determine dialog mode
        if col == COL_OUTDIR:
            mode = "folder"
            title = "Edit Output Directory"
            file_filter = ""
        elif col == COL_CONFIG:
            mode = "file"
            title = "Edit Config YAML Path"
            file_filter = "YAML files (*.yaml *.yml);;All files (*)"
        else:
            label = "R1" if col == COL_R1 else "R2"
            mode = "file"
            title = f"Edit {label} FASTQ File Path"
            file_filter = "FASTQ & file lists (*.fastq *.fastq.gz *.fq *.fq.gz *.txt *.fqlist);;All files (*)"

        dlg = _PathEditorDialog(
            self, title=title, current_path=item.text(),
            mode=mode, file_filter=file_filter,
            start_dir=self._last_browse_dir)
        if dlg.exec() == QDialog.Accepted:
            result = dlg.selected_path()
            if result:
                item.setText(result)
                self._last_browse_dir = (os.path.dirname(result)
                                         if mode == "file" else result)

    def _duplicate_task(self, row: int):
        """Duplicate the task at the given row with an empty name."""
        td = TaskDefinition(
            task_name="",
            config_path=self._cell_text(row, COL_CONFIG),
            base_output_dir=self._cell_text(row, COL_OUTDIR),
            r1_file_path=self._cell_text(row, COL_R1),
            r2_file_path=self._cell_text(row, COL_R2),
            input_mode_override=self._get_input_override(row),
        )
        self._add_task_row(td, editable=True)
        new_row = self._table.rowCount() - 1
        self._table.setCurrentCell(new_row, COL_NAME)
        self._table.editItem(self._table.item(new_row, COL_NAME))

    def _on_skip_selected_row(self, row: int):
        """Mark a specific row as Skipped (used from context menu)."""
        status_text = self._cell_text(row, COL_STATUS)
        if status_text != TaskStatus.QUEUED.value:
            return
        if self._queue and row < len(self._queue.runners):
            self._queue.skip_task(row)
        status_item = self._table.item(row, COL_STATUS)
        if status_item:
            status_item.setText(TaskStatus.SKIPPED.value)
            status_item.setForeground(STATUS_COLORS[TaskStatus.SKIPPED])

    def _on_import_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Task File",
            self._last_browse_dir or "",
            "CSV/TSV files (*.csv *.tsv)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)
        try:
            defs = load_task_definitions_from_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Import Error", str(e))
            return
        for td in defs:
            self._add_task_row(td, editable=not self._queue_running)

    def _on_export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Task File", "tasks.csv",
            "CSV files (*.csv);;TSV files (*.tsv)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)
        defs = self._collect_definitions()
        try:
            save_task_definitions_to_csv(defs, path)
        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def _on_save_snapshot(self):
        """Save current table state as a .csv.rslt snapshot file.

        Works with or without a running queue — reads directly from the table.
        """
        if self._table.rowCount() == 0:
            QMessageBox.information(self, "Save Snapshot",
                                    "No tasks in the table to save.")
            return

        default_name = f"task_manager_snapshot_{time.strftime('%Y%m%d_%H%M%S')}.csv.rslt"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Snapshot", default_name,
            "Result files (*.csv.rslt);;All files (*)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)

        try:
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=RESULT_CSV_FIELDS)
                writer.writeheader()
                for row in range(self._table.rowCount()):
                    # Try to get rich data from runners if available
                    elapsed = ""
                    progress_current = 0
                    progress_total = 0
                    error_message = ""
                    log_file_path = ""
                    if (self._queue and hasattr(self._queue, 'runners')
                            and row < len(self._queue.runners)):
                        st = self._queue.runners[row].state
                        if st.start_time and st.end_time:
                            secs = int(st.end_time - st.start_time)
                            elapsed = f"{secs // 3600}:{(secs % 3600) // 60:02d}:{secs % 60:02d}"
                        progress_current = st.progress_current
                        progress_total = st.progress_total
                        error_message = st.error_message or ""
                        log_file_path = st.log_file_path or ""

                    # Output dir: prefer tooltip of RunDir column (full path)
                    rundir_item = self._table.item(row, COL_RUNDIR)
                    output_dir = rundir_item.toolTip() if rundir_item else ""

                    writer.writerow({
                        'task_name': self._cell_text(row, COL_NAME),
                        'config_path': self._cell_text(row, COL_CONFIG),
                        'base_output_dir': self._cell_text(row, COL_OUTDIR),
                        'r1_file_path': self._cell_text(row, COL_R1),
                        'r2_file_path': self._cell_text(row, COL_R2),
                        'input_mode_override': self._get_input_override(row),
                        'status': self._cell_text(row, COL_STATUS),
                        'output_dir': output_dir,
                        'elapsed': elapsed,
                        'progress_current': progress_current,
                        'progress_total': progress_total,
                        'error_message': error_message,
                        'log_file_path': log_file_path,
                    })
            self.statusBar().showMessage(
                f"Snapshot saved: {os.path.basename(path)}", 8000)
        except Exception as e:
            QMessageBox.critical(self, "Save Snapshot Error", str(e))

    def _on_import_result(self):
        """Import a .csv.rslt file and populate the table with finished tasks."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Queue Result",
            self._last_browse_dir or ".",
            "Result files (*.csv.rslt);;All files (*)")
        if not path:
            return
        self._last_browse_dir = os.path.dirname(path)
        try:
            rows = load_queue_results_from_csv(path)
        except Exception as e:
            QMessageBox.critical(self, "Import Error", str(e))
            return
        for row in rows:
            td = TaskDefinition(
                task_name=row.get('task_name', ''),
                config_path=row.get('config_path', ''),
                base_output_dir=row.get('base_output_dir', ''),
                r1_file_path=row.get('r1_file_path', ''),
                r2_file_path=row.get('r2_file_path', ''),
            )
            self._add_task_row(td, editable=False)
            table_row = self._table.rowCount() - 1
            readonly_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
            editable_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsEditable

            # Status
            status_text = row.get('status', TaskStatus.COMPLETED.value)
            status_item = QTableWidgetItem(status_text)
            status_item.setFlags(readonly_flags)
            # Map status text to color
            for ts in TaskStatus:
                if ts.value == status_text:
                    status_item.setForeground(STATUS_COLORS.get(ts, QColor("#000000")))
                    break
            self._table.setItem(table_row, COL_STATUS, status_item)

            # Allow editing task name for imported tasks (when queue not running)
            if status_text == TaskStatus.IMPORTED.value:
                name_item = self._table.item(table_row, COL_NAME)
                if name_item:
                    name_item.setFlags(editable_flags)

            # ETA / Speed (not available for imported results)
            eta_item = QTableWidgetItem('')
            eta_item.setFlags(readonly_flags)
            self._table.setItem(table_row, COL_ETA, eta_item)
            speed_item = QTableWidgetItem('')
            speed_item.setFlags(readonly_flags)
            self._table.setItem(table_row, COL_SPEED, speed_item)
            mem_item = QTableWidgetItem('')
            mem_item.setFlags(readonly_flags)
            self._table.setItem(table_row, COL_MEMORY, mem_item)

            # Run Dir
            output_dir = row.get('output_dir', '')
            rundir_item = QTableWidgetItem(os.path.basename(output_dir) if output_dir else '')
            rundir_item.setFlags(readonly_flags)
            rundir_item.setToolTip(output_dir)
            self._table.setItem(table_row, COL_RUNDIR, rundir_item)

            # Update Modes from actual YAML if available
            if output_dir and os.path.isdir(output_dir):
                try:
                    for fn in os.listdir(output_dir):
                        if fn.startswith('config_final_') and fn.endswith('.yaml'):
                            actual_yaml = os.path.join(output_dir, fn)
                            modes_item = self._table.item(table_row, COL_MODES)
                            if modes_item:
                                modes_item.setText(
                                    self._compute_modes_abbr(td.config_path, actual_yaml))
                            break
                except OSError:
                    pass

    def _on_import_run_folder(self):
        """Open persistent Import Run Folder dialog for adding tasks from run folders."""
        dlg = _ImportRunFolderDialog(self, self._last_browse_dir or ".")
        dlg.task_added.connect(self._handle_imported_run_folder)
        dlg.exec()
        # Update last browse dir from dialog
        if dlg._last_dir:
            self._last_browse_dir = dlg._last_dir

    def _handle_imported_run_folder(self, folder: str, task_name: str, config_yaml: str):
        """Handle a validated run folder import from the dialog."""
        cfg = _load_yaml_config(config_yaml)
        input_mode = cfg.get("input_mode", "fastq")
        if input_mode in ("fastq_paired_list", "fastq_list_block"):
            r1 = cfg.get("r1_list_path", "")
            r2 = cfg.get("r2_list_path", "")
        else:
            r1 = cfg.get("r1_file_path", "")
            r2 = cfg.get("r2_file_path", "")
        base_output_dir = cfg.get("base_output_dir", "")
        if not base_output_dir:
            base_output_dir = os.path.dirname(folder)

        td = TaskDefinition(
            task_name=task_name,
            config_path="",
            base_output_dir=base_output_dir,
            r1_file_path=r1,
            r2_file_path=r2,
        )
        self._add_task_row(td, editable=False)
        table_row = self._table.rowCount() - 1
        readonly_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled

        status_item = QTableWidgetItem(TaskStatus.IMPORTED.value)
        status_item.setFlags(readonly_flags)
        status_item.setForeground(STATUS_COLORS[TaskStatus.IMPORTED])
        self._table.setItem(table_row, COL_STATUS, status_item)

        name_item = self._table.item(table_row, COL_NAME)
        if name_item:
            name_item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsEditable)

        rundir_item = QTableWidgetItem(os.path.basename(folder))
        rundir_item.setFlags(readonly_flags)
        rundir_item.setToolTip(folder)
        self._table.setItem(table_row, COL_RUNDIR, rundir_item)

        modes_item = self._table.item(table_row, COL_MODES)
        if modes_item:
            modes_item.setText(self._compute_modes_abbr("", config_yaml))

        self.statusBar().showMessage(
            f"Imported run folder: {os.path.basename(folder)}", 5000)

    def _on_remove_task(self):
        row = self._table.currentRow()
        if row < 0:
            return
        if self._queue_running:
            if self._queue and row < len(self._queue.runners):
                st = self._queue.runners[row].state.status
                if st not in (TaskStatus.QUEUED, TaskStatus.SKIPPED):
                    QMessageBox.warning(self, "Cannot Remove",
                                        "Can only remove queued or skipped tasks while the queue is active.")
                    return
                self._queue.remove_task(row)
        else:
            # Queue is not running — invalidate stale queue so that
            # _on_start_queue will rebuild it from the (now changed) table.
            self._queue = None
        self._table.removeRow(row)
        # Re-number the # column
        self._renumber_rows()

    def _on_start_queue(self):
        # If queue already exists with queued tasks (after reset), restart it
        if self._queue and any(
            r.state.status == TaskStatus.QUEUED for r in self._queue.runners
        ):
            self._queue_running = True
            self._results_saved = False
            self._retried_rows.clear()
            self._lock_table()
            self._queue.start_queue()
            self._act_start.setEnabled(False)
            self._act_stop_all.setEnabled(True)
            self._act_pause.setEnabled(True)
            self._act_pause.setText("|| Pause Queue")
            self._act_add.setEnabled(False)
            self._act_import.setEnabled(False)
            self._act_import_runfolder.setEnabled(False)
            self._act_remove.setEnabled(False)
            self._atq_btn_add.setEnabled(True)
            return

        # Validate all tasks
        defs = self._collect_definitions()
        if not defs:
            QMessageBox.warning(self, "No Tasks",
                                "Add at least one task before starting.")
            return

        errors = []
        for i, td in enumerate(defs):
            # Skip validation for imported/skipped rows.
            # NOTE: Imported tasks are read-only and cannot be reset or re-run,
            # so their fields do not need to be validated here.
            row_status = self._cell_text(i, COL_STATUS)
            if row_status in (TaskStatus.IMPORTED.value, TaskStatus.SKIPPED.value):
                continue
            if not td.task_name.strip():
                errors.append(f"Row {i+1}: Task name is empty.")
            if not td.config_path.strip():
                errors.append(f"Row {i+1} ({td.task_name}): Config YAML is empty.")
            if not td.base_output_dir.strip():
                errors.append(f"Row {i+1} ({td.task_name}): Output Dir is empty.")
            if not td.r1_file_path.strip():
                errors.append(f"Row {i+1} ({td.task_name}): R1 File is empty.")
            if not td.r2_file_path.strip():
                errors.append(f"Row {i+1} ({td.task_name}): R2 File is empty.")
        if errors:
            QMessageBox.warning(self, "Validation Errors",
                                "Please fix the following:\n\n" + "\n".join(errors[:15]))
            return

        # ── RetryX suffix warning ─────────────────────────────
        import re as _re
        retry_names = []
        for i, td in enumerate(defs):
            row_status = self._cell_text(i, COL_STATUS)
            if row_status in (TaskStatus.IMPORTED.value, TaskStatus.SKIPPED.value):
                continue
            if _re.search(r'-Retry\d+$', td.task_name):
                retry_names.append(td.task_name)
        if retry_names:
            reply = QMessageBox.warning(
                self, "RetryX Suffix Detected",
                "The following task names contain a -RetryX suffix:\n\n"
                + "\n".join(f"  • {n}" for n in retry_names[:10])
                + ("\n  ..." if len(retry_names) > 10 else "")
                + "\n\nAuto-retry will not create retries with these exact "
                  "names again. Consider renaming if you want fresh retries.",
                QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Ok)
            if reply == QMessageBox.Cancel:
                return

        # ── Pre-run checks (file existence + GPU) ────────────────
        file_ok = self._run_prerun_check(interactive=True)
        # Switch to Pre-Run Check tab so user sees results
        for tab_i in range(self._detail_tabs.count()):
            if self._detail_tabs.tabText(tab_i) == "Pre-Run Check":
                self._detail_tabs.setCurrentIndex(tab_i)
                break

        if not file_ok:
            QMessageBox.critical(self, "Pre-Run Check Failed",
                                 "Some input files are missing or paths are empty.\n"
                                 "Please fix the errors shown in the Pre-Run Check tab.")
            return

        # Collect soft warnings (GPU + duplicates) for a single dialog
        soft_warnings = []
        if self._prerun_gpu_needed and not self._prerun_gpu_ok:
            soft_warnings.append(
                "GPU validation failed but GPU modes are selected.\n"
                "Suggestion: click 'No GPU Mode' button to switch to CPU-only modes.")
        if getattr(self, '_prerun_dup_warnings', []):
            soft_warnings.append(
                "Duplicate issues detected:\n"
                + "\n".join(f"  • {w}" for w in self._prerun_dup_warnings))
        if soft_warnings:
            reply = QMessageBox.warning(
                self, "Pre-Run Warnings",
                "\n\n".join(soft_warnings)
                + "\n\nDo you want to proceed anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No:
                return

        # Handle experimental mode warnings — offer to skip or go back
        exp_skip_indices = set()
        exp_indices = getattr(self, '_prerun_exp_task_indices', [])
        if exp_indices:
            exp_names = [defs[i].task_name for i in exp_indices if i < len(defs)]
            reply = QMessageBox.warning(
                self, "Experimental Mode Warning",
                "The following tasks use experimental modes without "
                "unstable_exp_mode: true in their YAML:\n\n"
                + "\n".join(f"  • Task {i+1}: {defs[i].task_name}" for i in exp_indices if i < len(defs))
                + "\n\nClick 'Yes' to run them anyway, or 'No' to skip "
                  "these tasks (other tasks will still run).",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.No)
            if reply == QMessageBox.Cancel:
                return
            if reply == QMessageBox.No:
                exp_skip_indices = set(exp_indices)

        # Export a log of the task list
        log_csv_path = os.path.join(
            self._get_temp_folder(), f"task_manager_queue_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        try:
            save_task_definitions_to_csv(defs, log_csv_path)
        except Exception:
            pass

        # Build mode override args
        FOLLOW_YAML = "(follow yaml)"
        extra_args = []
        active_overrides = []
        for arg_name, combo in [
            ("--ov_mode", self._combo_ov_mode),
            ("--aln_mode", self._combo_aln_mode),
            ("--codon_anl_mode", self._combo_codon_anl_mode),
        ]:
            val = combo.currentText()
            if val != FOLLOW_YAML:
                extra_args.extend([arg_name, val])
                active_overrides.append(f"{arg_name.lstrip('-')} = {val}")

        # Confirmation dialog when overrides are active
        # Check for per-task input_mode overrides
        input_overrides = []
        for td in defs:
            if td.input_mode_override:
                input_overrides.append(f"{td.task_name}: input_mode = {td.input_mode_override}")
        all_overrides_msgs = []
        if active_overrides:
            all_overrides_msgs.append(
                "Queue-wide mode overrides (apply to ALL tasks):\n"
                + "\n".join(f"  • {ov}" for ov in active_overrides))
        if input_overrides:
            all_overrides_msgs.append(
                "Per-task input_mode overrides:\n"
                + "\n".join(f"  • {ov}" for ov in input_overrides[:10])
                + (f"\n  ... and {len(input_overrides) - 10} more" if len(input_overrides) > 10 else ""))
        if all_overrides_msgs:
            msg = "\n\n".join(all_overrides_msgs) + "\n\nProceed?"
            reply = QMessageBox.question(
                self, "Mode Overrides Active", msg,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if reply == QMessageBox.No:
                return

        self._queue = TaskQueue(
            max_concurrent=self._spin_concurrent.value(),
            memory_limit_mb=self._spin_mem.value(),
            python_executable=sys.executable,
            working_dir=".",
            extra_args=extra_args,
        )
        for td in defs:
            self._queue.add_task(td)

        # Skip experimental tasks that the user declined
        for idx in sorted(exp_skip_indices):
            self._queue.skip_task(idx)
            # Update the table UI to show Skipped status
            self._table.item(idx, COL_STATUS).setText(TaskStatus.SKIPPED.value)

        # Preserve status and output_dir of already-finished rows (e.g. imported results)
        for i in range(len(defs)):
            table_status = self._cell_text(i, COL_STATUS)
            if table_status != TaskStatus.QUEUED.value:
                for ts in TaskStatus:
                    if ts.value == table_status:
                        self._queue.runners[i].state.status = ts
                        break
                # Restore output_dir from the Run Folder tooltip
                rundir_item = self._table.item(i, COL_RUNDIR)
                if rundir_item and rundir_item.toolTip():
                    self._queue.runners[i].state.output_dir = rundir_item.toolTip()

        # Lock the table
        self._queue_running = True
        self._results_saved = False
        self._retried_rows.clear()
        self._rolling_snapshot_path = ""
        self._rolling_snapshot_time = time.time()
        self._lock_table()

        self._queue.start_queue()
        self._act_start.setEnabled(False)
        self._act_stop_all.setEnabled(True)
        self._act_pause.setEnabled(True)
        self._act_pause.setText("|| Pause Queue")
        self._act_add.setEnabled(False)
        self._act_import.setEnabled(False)
        self._act_import_result.setEnabled(False)
        self._act_import_runfolder.setEnabled(False)
        self._act_remove.setEnabled(False)
        self._atq_btn_add.setEnabled(True)

        # Start session logging
        self._start_session_log(defs, extra_args)

    def _on_pause_queue(self):
        """Toggle pause/resume on the running queue."""
        if not self._queue or not self._queue.is_active:
            return
        if self._queue.is_paused:
            self._queue.resume_queue()
            self._act_pause.setText("|| Pause Queue")
        else:
            self._queue.pause_queue()
            self._act_pause.setText("|> Resume Queue")

    def _on_stop_all(self):
        if self._queue:
            self._queue.stop_all()
        self._queue_running = False
        self._act_stop_all.setEnabled(False)
        self._act_pause.setEnabled(False)
        self._act_pause.setText("|| Pause Queue")
        self._act_start.setEnabled(True)
        self._act_add.setEnabled(True)
        self._act_import.setEnabled(True)
        self._act_import_result.setEnabled(True)
        self._act_import_runfolder.setEnabled(True)
        self._act_remove.setEnabled(True)
        self._atq_btn_add.setEnabled(False)

    def _on_stop_selected(self):
        row = self._table.currentRow()
        if row < 0 or not self._queue:
            return
        if row < len(self._queue.runners):
            self._queue.stop_task(row)

    def _on_reset_selected(self):
        """Reset a failed/stopped/skipped task back to Queued so it can be re-run."""
        row = self._table.currentRow()
        if row < 0:
            return
        # Do not allow resetting IMPORTED tasks
        status_text = self._cell_text(row, COL_STATUS)
        if status_text == TaskStatus.IMPORTED.value:
            QMessageBox.information(self, "Cannot Reset",
                                    "Imported tasks cannot be reset.\n"
                                    "Use 'Duplicate this task' from the right-click menu instead.")
            return
        if self._queue and row < len(self._queue.runners):
            if self._queue.reset_task(row):
                self._reset_table_row(row)
        elif not self._queue:
            # Before queue starts — just reset the display
            self._reset_table_row(row)
        # Clear frozen console key so output refreshes for the reset task
        self._console_frozen_key = None
        # Refresh modes column so overrides are reflected immediately
        self._refresh_modes_column()

    def _on_reset_all(self):
        """Reset all tasks back to Queued."""
        if self._queue_running:
            QMessageBox.warning(self, "Queue Active",
                                "Cannot reset tasks while the queue is running.\n"
                                "Stop the queue first.")
            return
        for row in range(self._table.rowCount()):
            # Skip imported tasks during Reset All
            status_text = self._cell_text(row, COL_STATUS)
            if status_text == TaskStatus.IMPORTED.value:
                continue
            if self._queue and row < len(self._queue.runners):
                self._queue.reset_task(row)
            self._reset_table_row(row)
        # Refresh modes column so overrides are reflected immediately
        self._refresh_modes_column()

    def _on_skip_selected(self):
        """Mark a queued task as Skipped so the queue will bypass it."""
        row = self._table.currentRow()
        if row < 0:
            return
        status_text = self._cell_text(row, COL_STATUS)
        if status_text != TaskStatus.QUEUED.value:
            QMessageBox.information(self, "Cannot Skip",
                                    "Only queued tasks can be skipped.")
            return
        if self._queue and row < len(self._queue.runners):
            self._queue.skip_task(row)
        # Update the visual
        status_item = self._table.item(row, COL_STATUS)
        if status_item:
            status_item.setText(TaskStatus.SKIPPED.value)
            status_item.setForeground(STATUS_COLORS[TaskStatus.SKIPPED])

    def _reset_table_row(self, row: int):
        """Reset the visual state of a table row to Queued."""
        status_item = self._table.item(row, COL_STATUS)
        if status_item:
            status_item.setText(TaskStatus.QUEUED.value)
            status_item.setForeground(STATUS_COLORS[TaskStatus.QUEUED])
        prog_item = self._table.item(row, COL_PROGRESS)
        if prog_item:
            prog_item.setData(Qt.UserRole, (0, 0))
        eta_item = self._table.item(row, COL_ETA)
        if eta_item:
            eta_item.setText("")
        speed_item = self._table.item(row, COL_SPEED)
        if speed_item:
            speed_item.setText("")
        mem_item = self._table.item(row, COL_MEMORY)
        if mem_item:
            mem_item.setText("")

    # ── Table helpers ────────────────────────────────────────────────

    def _add_task_row(self, td: TaskDefinition, editable: bool = True):
        """Add a row to the task table. If editable=True, task-definition
        columns can be double-clicked to edit (spreadsheet-like)."""
        row = self._table.rowCount()
        self._table.insertRow(row)

        editable_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsEditable
        readonly_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled

        # #
        idx_item = QTableWidgetItem(str(row + 1))
        idx_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_INDEX, idx_item)

        # Editable task-definition columns
        for col, value in [
            (COL_NAME,   td.task_name),
            (COL_CONFIG, td.config_path),
            (COL_OUTDIR, td.base_output_dir),
            (COL_R1,     td.r1_file_path),
            (COL_R2,     td.r2_file_path),
        ]:
            item = QTableWidgetItem(value)
            item.setFlags(editable_flags if editable else readonly_flags)
            self._table.setItem(row, col, item)

        # Input mode — per-task dropdown (NoWheelComboBox to ignore wheel scrolls)
        input_combo = NoWheelComboBox()
        input_combo.addItems(INPUT_MODE_CHOICES)
        if td.input_mode_override and td.input_mode_override in INPUT_MODE_CHOICES:
            input_combo.setCurrentText(td.input_mode_override)
        else:
            input_combo.setCurrentIndex(0)  # "(follow yaml)"
        input_combo.setEnabled(editable)
        input_combo.currentTextChanged.connect(self._refresh_modes_column)
        self._table.setCellWidget(row, COL_INPUT, input_combo)

        # Modes — read from config YAML + apply queue-wide overrides + per-task input
        modes_item = QTableWidgetItem(self._compute_modes_abbr(td.config_path, row=row))
        modes_item.setFlags(readonly_flags)
        modes_item.setToolTip("Right-click for mode details")
        self._table.setItem(row, COL_MODES, modes_item)

        # Status — always fresh "Queued"
        status_item = QTableWidgetItem(TaskStatus.QUEUED.value)
        status_item.setFlags(readonly_flags)
        status_item.setForeground(STATUS_COLORS[TaskStatus.QUEUED])
        self._table.setItem(row, COL_STATUS, status_item)

        # Progress
        prog_item = QTableWidgetItem()
        prog_item.setData(Qt.UserRole, (0, 0))
        prog_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_PROGRESS, prog_item)

        # ETA
        eta_item = QTableWidgetItem("")
        eta_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_ETA, eta_item)

        # Speed
        speed_item = QTableWidgetItem("")
        speed_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_SPEED, speed_item)

        # Memory
        mem_item = QTableWidgetItem("")
        mem_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_MEMORY, mem_item)

        # Run Dir
        rundir_item = QTableWidgetItem("")
        rundir_item.setFlags(readonly_flags)
        self._table.setItem(row, COL_RUNDIR, rundir_item)

    def _lock_table(self):
        """Make all cells read-only (copy-only) once queue starts."""
        readonly_flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
        for row in range(self._table.rowCount()):
            for col in range(NUM_COLS):
                item = self._table.item(row, col)
                if item:
                    item.setFlags(readonly_flags)
            # Disable the per-task input combo
            combo = self._table.cellWidget(row, COL_INPUT)
            if isinstance(combo, QComboBox):
                combo.setEnabled(False)

    def _renumber_rows(self):
        """Re-number the # column after row removal."""
        for row in range(self._table.rowCount()):
            item = self._table.item(row, COL_INDEX)
            if item:
                item.setText(str(row + 1))

    def _collect_definitions(self) -> list:
        """Read TaskDefinitions from the current table cells."""
        defs = []
        for row in range(self._table.rowCount()):
            td = TaskDefinition(
                task_name=self._cell_text(row, COL_NAME),
                config_path=self._cell_text(row, COL_CONFIG),
                base_output_dir=self._cell_text(row, COL_OUTDIR),
                r1_file_path=self._cell_text(row, COL_R1),
                r2_file_path=self._cell_text(row, COL_R2),
                input_mode_override=self._get_input_override(row),
            )
            defs.append(td)
        return defs

    def _cell_text(self, row: int, col: int) -> str:
        item = self._table.item(row, col)
        return item.text().strip() if item else ""

    def _get_input_override(self, row: int) -> str:
        """Return the per-task input_mode override for the given row.
        Returns '' if "(follow yaml)" is selected or no widget exists."""
        FOLLOW_YAML = "(follow yaml)"
        combo = self._table.cellWidget(row, COL_INPUT)
        if isinstance(combo, QComboBox):
            val = combo.currentText()
            if val != FOLLOW_YAML:
                return val
        return ""

    def _compute_modes_abbr(self, config_path: str, actual_yaml_path: str = "",
                             row: int = -1) -> str:
        """Return 4-letter abbreviation for (input, ov, aln, cdn) modes.

        If actual_yaml_path is given (post-start), use that.
        Otherwise use the config YAML + queue-wide overrides.
        If row >= 0, also apply per-task input_mode override from the combo.
        """
        FOLLOW_YAML = "(follow yaml)"
        if actual_yaml_path:
            cfg = _load_yaml_config(actual_yaml_path)
        else:
            cfg = _load_yaml_config(config_path) if config_path else {}
            # Apply queue-wide overrides
            if hasattr(self, '_combo_ov_mode'):
                ov_val = self._combo_ov_mode.currentText()
                if ov_val != FOLLOW_YAML:
                    cfg['ov_mode'] = ov_val
            if hasattr(self, '_combo_aln_mode'):
                aln_val = self._combo_aln_mode.currentText()
                if aln_val != FOLLOW_YAML:
                    cfg['aln_mode'] = aln_val
            if hasattr(self, '_combo_codon_anl_mode'):
                cdn_val = self._combo_codon_anl_mode.currentText()
                if cdn_val != FOLLOW_YAML:
                    cfg['codon_anl_mode'] = cdn_val
            # Apply per-task input_mode override
            if row >= 0:
                input_ov = self._get_input_override(row)
                if input_ov:
                    cfg['input_mode'] = input_ov

        i = INPUT_MODE_ABBR.get(cfg.get('input_mode', 'fastq'), '?')
        o = OV_MODE_ABBR.get(cfg.get('ov_mode', 'numba_cpu_batch'), '?')
        a = ALN_MODE_ABBR.get(cfg.get('aln_mode', 'mappy'), '?')
        c = CDN_MODE_ABBR.get(cfg.get('codon_anl_mode', 'numba_cpu_para'), '?')
        return f"{i}{o}{a}{c}"

    def _get_modes_full(self, config_path: str, actual_yaml_path: str = "",
                        row: int = -1) -> dict:
        """Return dict of full mode names for a task (same override logic)."""
        FOLLOW_YAML = "(follow yaml)"
        if actual_yaml_path:
            cfg = _load_yaml_config(actual_yaml_path)
        else:
            cfg = _load_yaml_config(config_path) if config_path else {}
            if hasattr(self, '_combo_ov_mode'):
                ov_val = self._combo_ov_mode.currentText()
                if ov_val != FOLLOW_YAML:
                    cfg['ov_mode'] = ov_val
            if hasattr(self, '_combo_aln_mode'):
                aln_val = self._combo_aln_mode.currentText()
                if aln_val != FOLLOW_YAML:
                    cfg['aln_mode'] = aln_val
            if hasattr(self, '_combo_codon_anl_mode'):
                cdn_val = self._combo_codon_anl_mode.currentText()
                if cdn_val != FOLLOW_YAML:
                    cfg['codon_anl_mode'] = cdn_val
            # Apply per-task input_mode override
            if row >= 0:
                input_ov = self._get_input_override(row)
                if input_ov:
                    cfg['input_mode'] = input_ov
        return {
            'input_mode':     cfg.get('input_mode', 'fastq'),
            'ov_mode':        cfg.get('ov_mode', 'numba_cpu_batch'),
            'aln_mode':       cfg.get('aln_mode', 'mappy'),
            'codon_anl_mode': cfg.get('codon_anl_mode', 'numba_cpu_para'),
        }

    def _check_auto_retry(self, max_retries: int):
        """Check for newly failed tasks and auto-retry them if allowed.

        For each failed task not yet retried, duplicate it at the bottom
        of the queue with a '-RetryN' suffix, up to max_retries.
        """
        import re
        for i, runner in enumerate(self._queue.runners):
            if runner.state.status != TaskStatus.FAILED:
                continue
            if i in self._retried_rows:
                continue

            # Determine current retry number from task name
            name = runner.task_def.task_name
            m = re.search(r'-Retry(\d+)$', name)
            current_retry = int(m.group(1)) if m else 0
            if current_retry >= max_retries:
                self._retried_rows.add(i)
                continue

            next_retry = current_retry + 1
            # Build base name (strip existing -RetryN suffix)
            base_name = re.sub(r'-Retry\d+$', '', name)
            new_name = f"{base_name}-Retry{next_retry}"

            td = TaskDefinition(
                task_name=new_name,
                config_path=self._cell_text(i, COL_CONFIG),
                base_output_dir=self._cell_text(i, COL_OUTDIR),
                r1_file_path=self._cell_text(i, COL_R1),
                r2_file_path=self._cell_text(i, COL_R2),
                input_mode_override=self._get_input_override(i),
            )

            # Quick pre-run check: verify input files exist
            prerun_ok = True
            if not td.config_path or not os.path.isfile(td.config_path):
                prerun_ok = False
            if not td.r1_file_path or not os.path.isfile(td.r1_file_path):
                prerun_ok = False
            if not td.r2_file_path or not os.path.isfile(td.r2_file_path):
                prerun_ok = False

            # Add to queue engine and table
            self._queue.add_task(td)
            self._add_task_row(td, editable=False)
            self._lock_table()
            new_row = self._table.rowCount() - 1

            if not prerun_ok:
                # Mark as skipped if pre-run check fails
                self._queue.skip_task(len(self._queue.runners) - 1)
                status_item = self._table.item(new_row, COL_STATUS)
                if status_item:
                    status_item.setText(TaskStatus.SKIPPED.value)
                    status_item.setForeground(STATUS_COLORS[TaskStatus.SKIPPED])
                self.statusBar().showMessage(
                    f"Retry '{new_name}' skipped (pre-run check failed)", 5000)
            else:
                self.statusBar().showMessage(
                    f"Auto-retry: '{new_name}' queued (retry {next_retry}/{max_retries})",
                    5000)

            self._retried_rows.add(i)

    def _refresh_modes_column(self):
        """Re-compute Modes abbreviation for all pre-run rows when overrides change."""
        for row in range(self._table.rowCount()):
            status_text = self._cell_text(row, COL_STATUS)
            # Only update queued rows (not running/completed/etc.)
            if status_text in ('', TaskStatus.QUEUED.value):
                config_path = self._cell_text(row, COL_CONFIG)
                modes_item = self._table.item(row, COL_MODES)
                if modes_item:
                    modes_item.setText(self._compute_modes_abbr(config_path, row=row))
        # Also refresh the detail pane in case the selected task is affected
        self._refresh_detail_pane()

    # ── Row selection ────────────────────────────────────────────────

    def _on_row_selected(self, row, *_args):
        self._selected_task_index = row
        self._console_frozen_key = None  # reset so console loads for new selection
        # Immediately update detail pane (even before queue starts)
        self._refresh_detail_pane()

    # ── Periodic refresh ─────────────────────────────────────────────

    def _refresh(self):
        self._refresh_status_bar_idle()

        if not self._queue:
            # Pre-queue: still update detail pane on selection
            self._refresh_detail_pane()
            return

        # Update table from queue state
        for i, runner in enumerate(self._queue.runners):
            if i >= self._table.rowCount():
                break
            st = runner.state

            # Status
            status_item = self._table.item(i, COL_STATUS)
            if status_item:
                status_item.setText(st.status.value)
                color = STATUS_COLORS.get(st.status, QColor("#000000"))
                status_item.setForeground(color)

            # Progress
            prog_item = self._table.item(i, COL_PROGRESS)
            if prog_item:
                prog_item.setData(Qt.UserRole, (st.progress_current, st.progress_total))

            # ETA & Speed (based on last-5-batch speed)
            eta_item = self._table.item(i, COL_ETA)
            speed_item = self._table.item(i, COL_SPEED)
            eta_text = ""
            speed_text = ""
            if (st.status == TaskStatus.RUNNING
                    and st.progress_total > 0
                    and st.progress_current > 0):
                rate = runner.get_recent_speed(5)
                if rate and rate > 0:
                    speed_text = f"{rate:.1f} rp/s"
                    remaining = (st.progress_total - st.progress_current) / rate
                    r = int(remaining)
                    if r >= 3600:
                        eta_text = f"{r // 3600}:{(r % 3600) // 60:02d}:{r % 60:02d}"
                    elif r >= 60:
                        eta_text = f"{r // 60}:{r % 60:02d}"
                    else:
                        eta_text = f"0:{r:02d}"
            if eta_item:
                eta_item.setText(eta_text)
            if speed_item:
                speed_item.setText(speed_text)

            # Memory (per-task RSS)
            mem_item = self._table.item(i, COL_MEMORY)
            if mem_item:
                if st.status == TaskStatus.RUNNING:
                    mb = runner.get_memory_mb()
                    mem_item.setText(f"{mb:.0f} MB" if mb > 0 else "")
                else:
                    mem_item.setText("")

            # Run dir
            rundir_item = self._table.item(i, COL_RUNDIR)
            if rundir_item and st.output_dir:
                rundir_item.setText(os.path.basename(st.output_dir))
                rundir_item.setToolTip(st.output_dir)

            # Modes — update from actual YAML once run dir is known
            modes_item = self._table.item(i, COL_MODES)
            if modes_item and st.output_dir:
                actual_yaml = ""
                try:
                    for fn in os.listdir(st.output_dir):
                        if fn.startswith("config_final_") and fn.endswith(".yaml"):
                            actual_yaml = os.path.join(st.output_dir, fn)
                            break
                except OSError:
                    pass
                if actual_yaml:
                    modes_item.setText(self._compute_modes_abbr("", actual_yaml))

        # Force repaint of progress column
        self._table.viewport().update()

        # Update detail pane
        self._refresh_detail_pane()

        # Update status bar
        self._refresh_status_bar()

        # Update session files (throttled to every ~4 refresh cycles = ~6s)
        self._session_log_tick += 1
        if self._session_log_tick % 4 == 0:
            self._update_session_status()

        # Rolling session snapshot every 10 minutes
        if time.time() - self._rolling_snapshot_time >= 600:
            self._save_rolling_snapshot()

        # Auto-retry failed tasks
        max_retries = int(self._combo_retries.currentText())
        if max_retries > 0:
            self._check_auto_retry(max_retries)

        # If queue finished, re-enable controls
        if self._queue.is_finished():
            self._queue_running = False
            self._act_stop_all.setEnabled(False)
            self._act_pause.setEnabled(False)
            self._act_pause.setText("|| Pause Queue")
            self._act_start.setEnabled(True)
            self._act_add.setEnabled(True)
            self._act_import.setEnabled(True)
            self._act_import_result.setEnabled(True)
            self._act_import_runfolder.setEnabled(True)
            self._act_remove.setEnabled(True)
            self._atq_btn_add.setEnabled(False)

            # Auto-save queue results to .csv.rslt
            if not getattr(self, '_results_saved', False):
                self._results_saved = True
                ts = self._session_ts or time.strftime('%Y%m%d_%H%M%S')
                rslt_path = os.path.join(
                    self._get_temp_folder(), f"task_manager_result_{ts}.csv.rslt")
                try:
                    save_queue_results_to_csv(self._queue.runners, rslt_path)
                    self.statusBar().showMessage(f"Results saved to {rslt_path}", 8000)
                except Exception as e:
                    rslt_path = f"(save failed: {e})"
                    self.statusBar().showMessage(f"Failed to save results: {e}", 8000)

                # Finalize session log and clean up session status file
                self._finalize_session_log()

                # Delete rolling snapshot (final result supersedes it)
                if self._rolling_snapshot_path:
                    try:
                        os.remove(self._rolling_snapshot_path)
                    except OSError:
                        pass
                    self._rolling_snapshot_path = ""

                # Queue-finished popup
                finish_ts = time.strftime('%Y-%m-%d %H:%M:%S')
                n_ok = sum(1 for r in self._queue.runners
                           if r.state.status == TaskStatus.COMPLETED)
                n_fail = sum(1 for r in self._queue.runners
                             if r.state.status == TaskStatus.FAILED)
                n_stop = sum(1 for r in self._queue.runners
                             if r.state.status == TaskStatus.STOPPED)
                n_skip = sum(1 for r in self._queue.runners
                             if r.state.status == TaskStatus.SKIPPED)
                summary_parts = [f"Completed: {n_ok}"]
                if n_fail:
                    summary_parts.append(f"Failed: {n_fail}")
                if n_stop:
                    summary_parts.append(f"Stopped: {n_stop}")
                if n_skip:
                    summary_parts.append(f"Skipped: {n_skip}")
                QMessageBox.information(
                    self, "Queue Finished",
                    f"All tasks have finished.\n\n"
                    f"Finished at: {finish_ts}\n"
                    f"{', '.join(summary_parts)}\n\n"
                    f"Results saved to:\n{os.path.abspath(rslt_path)}")

    # ── Rolling session snapshot ──────────────────────────────────────

    def _save_rolling_snapshot(self):
        """Save a rolling .csv.rslt snapshot (same file, overwritten each time)."""
        if not self._queue:
            return
        self._rolling_snapshot_time = time.time()
        # Use unified session timestamp — always the same filename
        if not self._rolling_snapshot_path:
            ts = self._session_ts or time.strftime('%Y%m%d_%H%M%S')
            self._rolling_snapshot_path = os.path.join(
                self._get_temp_folder(),
                f"task_manager_session_{ts}.csv.rslt")
        try:
            save_queue_results_to_csv(self._queue.runners, self._rolling_snapshot_path)
        except Exception:
            return

    # ── Session logging ────────────────────────────────────────────────

    def _start_session_log(self, defs: list, extra_args: list):
        """Create .tmlog and .tmsession files when the queue starts."""
        ts = time.strftime('%Y%m%d_%H%M%S')
        self._session_ts = ts
        _temp = self._get_temp_folder()
        self._session_log_path = os.path.join(_temp, f"task_manager_session_{ts}.tmlog")
        self._session_status_path = os.path.join(_temp, f"task_manager_session_{ts}.tmsession")
        self._session_log_tick = 0

        lines = []
        lines.append(f"Session started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"Task Manager GUI version: {__composite_version__}")

        # main_workflow.py version
        try:
            lines.append(f"main_workflow.py version: {__project_version__}")
        except Exception:
            lines.append("main_workflow.py version: (import failed)")

        lines.append(f"Python: {sys.version.split()[0]}")
        lines.append(f"Working dir: {os.path.abspath('.')}")
        lines.append(f"Temp folder: {os.path.abspath(_temp)}")
        lines.append(f"Max concurrent: {self._spin_concurrent.value()}")
        lines.append(f"Memory limit: {self._spin_mem.value()} MB")
        lines.append(f"Max retries: {self._combo_retries.currentText()}")
        if extra_args:
            lines.append(f"Mode overrides: {' '.join(extra_args)}")
        lines.append("")

        # System info
        if HAS_PSUTIL:
            import psutil
            vm = psutil.virtual_memory()
            lines.append(f"CPU cores: {psutil.cpu_count()}")
            lines.append(f"System memory: {vm.total / (1024**3):.1f} GB")

        # GPU info
        try:
            result = sp.run(["nvidia-smi", "--query-gpu=name,memory.total",
                             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                for gpu_line in result.stdout.strip().splitlines():
                    lines.append(f"GPU: {gpu_line.strip()}")
        except Exception:
            lines.append("GPU: not available")
        lines.append("")

        # Tasks
        lines.append(f"Tasks in queue: {len(defs)}")
        lines.append("-" * 60)
        for i, td in enumerate(defs):
            lines.append(f"  [{i+1}] {td.task_name}")
            lines.append(f"      Config: {td.config_path}")
            if td.input_mode_override:
                lines.append(f"      Input override: {td.input_mode_override}")
            lines.append(f"      Output: {td.base_output_dir}")
            lines.append(f"      R1: {td.r1_file_path}")
            lines.append(f"      R2: {td.r2_file_path}")
        lines.append("-" * 60)
        lines.append("")

        try:
            with open(self._session_log_path, 'w') as f:
                f.write("\n".join(lines) + "\n")
        except Exception:
            pass

        # Initial session status
        self._update_session_status()

    def _update_session_status(self):
        """Write/update the .tmsession file with current task status table."""
        update_session_status(self._session_status_path, self._session_log_path, self._queue)

    def _finalize_session_log(self):
        """Finalize .tmlog and remove .tmsession if queue completed cleanly."""
        finalize_session_log(self._session_log_path, self._session_status_path, self._queue, clean=True)
        self._session_log_path = ""
        self._session_status_path = ""

    def _refresh_detail_pane(self):
        """Update Properties, Configuration, and Console tabs for the selected task."""
        idx = self._selected_task_index
        if idx < 0 or idx >= self._table.rowCount():
            return

        # If queue is running, use runner data
        if self._queue and idx < len(self._queue.runners):
            self._refresh_detail_from_runner(idx)
        else:
            # Pre-queue: show data from the table cells + pre-loaded YAML
            self._refresh_detail_from_table(idx)

    def _refresh_detail_from_runner(self, idx: int):
        """Update detail pane from a running/finished TaskRunner."""
        runner = self._queue.runners[idx]
        st = runner.state
        td = runner.task_def

        self._lbl_name.setText(td.task_name)
        self._lbl_status.setText(st.status.value)
        self._lbl_config.setText(td.config_path)
        self._lbl_outdir.setText(st.output_dir or td.base_output_dir)
        self._lbl_r1.setText(td.r1_file_path)
        self._lbl_r2.setText(td.r2_file_path)
        self._lbl_pid.setText(str(st.pid) if st.pid else "-")
        self._lbl_elapsed.setText(runner.get_elapsed_str() or "-")

        # Speed & ETA based on last 5 batches
        rate = runner.get_recent_speed(5) if st.status == TaskStatus.RUNNING else None
        if rate and rate > 0 and st.progress_total > 0 and st.progress_current > 0:
            self._lbl_speed.setText(f"{rate:.1f} rp/s")
            remaining = int((st.progress_total - st.progress_current) / rate)
            if remaining >= 3600:
                self._lbl_eta.setText(f"{remaining // 3600}:{(remaining % 3600) // 60:02d}:{remaining % 60:02d}")
            elif remaining >= 60:
                self._lbl_eta.setText(f"{remaining // 60}:{remaining % 60:02d}")
            else:
                self._lbl_eta.setText(f"0:{remaining:02d}")
        else:
            self._lbl_speed.setText("-")
            self._lbl_eta.setText("-")

        if st.progress_total > 0:
            pct = st.progress_current / st.progress_total * 100
            self._lbl_progress.setText(
                f"{st.progress_current:,} / {st.progress_total:,}  ({pct:.1f}%)  batch #{st.batch_num}")
        else:
            self._lbl_progress.setText("-")

        # Look for batch_size / benchmark in the final config YAML in the run dir
        config_data = {}
        if st.output_dir:
            # Try to find config_final_*.yaml in the output dir
            try:
                for fn in os.listdir(st.output_dir):
                    if fn.startswith("config_final_") and fn.endswith(".yaml"):
                        config_data = _load_yaml_config(os.path.join(st.output_dir, fn))
                        break
            except OSError:
                pass
        if not config_data:
            config_data = _load_yaml_config(td.config_path)

        self._lbl_batch_size.setText(str(config_data.get("batch_size", "-")))
        self._lbl_benchmark.setText(str(config_data.get("benchmark_try_first_batches", "-")))

        self._lbl_error.setText(st.error_message or "-")
        self._lbl_logfile.setText(st.log_file_path or "-")

        # Configuration tab — runner mode: left=original YAML, right=actual final YAML
        yaml_data = _load_yaml_config(td.config_path)
        actual_data = config_data  # already loaded above (from run dir or fallback)
        self._cfg_path_label.setText(td.config_path or "(none)")
        self._cfg_current_yaml_path = td.config_path or ""
        self._update_config_tab(yaml_data, actual_data=actual_data, status='running')

        # Console output tab
        _console_tab_idx = self._detail_tabs.indexOf(self._console_text)
        if self._detail_tabs.currentIndex() == _console_tab_idx:
            is_finished = st.status in (TaskStatus.COMPLETED, TaskStatus.FAILED,
                                        TaskStatus.STOPPED)
            frozen_key = (idx, st.status.value) if is_finished else None
            if self._console_frozen_key == frozen_key and frozen_key is not None:
                pass  # already loaded final output for this task; don't overwrite
            else:
                tail = runner.get_output_tail(300)
                self._console_text.setPlainText(tail)
                sb = self._console_text.verticalScrollBar()
                sb.setValue(sb.maximum())
                if is_finished:
                    self._console_frozen_key = frozen_key

        # Codon heatmap tab
        self._refresh_heatmap(idx, st.output_dir)

    def _refresh_detail_from_table(self, idx: int):
        """Update detail pane from table cells (before queue starts)."""
        name   = self._cell_text(idx, COL_NAME)
        config = self._cell_text(idx, COL_CONFIG)
        outdir = self._cell_text(idx, COL_OUTDIR)
        r1     = self._cell_text(idx, COL_R1)
        r2     = self._cell_text(idx, COL_R2)
        status_text = self._cell_text(idx, COL_STATUS) or "Queued"

        self._lbl_name.setText(name or "-")
        self._lbl_status.setText(status_text)
        self._lbl_config.setText(config or "-")
        self._lbl_outdir.setText(outdir or "-")
        self._lbl_r1.setText(r1 or "-")
        self._lbl_r2.setText(r2 or "-")
        self._lbl_pid.setText("-")
        self._lbl_elapsed.setText("-")
        self._lbl_progress.setText("-")
        self._lbl_eta.setText("-")
        self._lbl_speed.setText("-")
        self._lbl_error.setText("-")
        self._lbl_logfile.setText("-")

        # Pre-load YAML config for display
        config_data = _load_yaml_config(config) if config else {}
        self._lbl_batch_size.setText(str(config_data.get("batch_size", "-")))
        self._lbl_benchmark.setText(str(config_data.get("benchmark_try_first_batches", "-")))

        # Determine if this is a completed/stopped/failed imported task with a run folder
        is_finished = status_text in (TaskStatus.COMPLETED.value,
                                      TaskStatus.FAILED.value,
                                      TaskStatus.STOPPED.value)
        actual_data = None
        if is_finished:
            rundir_item = self._table.item(idx, COL_RUNDIR)
            run_dir = rundir_item.toolTip() if rundir_item else ''
            if run_dir and os.path.isdir(run_dir):
                try:
                    for fn in os.listdir(run_dir):
                        if fn.startswith('config_final_') and fn.endswith('.yaml'):
                            actual_data = _load_yaml_config(os.path.join(run_dir, fn))
                            break
                except OSError:
                    pass

        if is_finished and actual_data:
            self._cfg_path_label.setText(config or "(none)")
            self._cfg_current_yaml_path = config or ""
            self._update_config_tab(config_data, actual_data=actual_data, status='running')
        else:
            self._cfg_path_label.setText(config or "(none)")
            self._cfg_current_yaml_path = config or ""
            self._update_config_tab(config_data, status='queued',
                template_path=config_data.get('template_file_path', ''))

        # Clear console
        _console_tab_idx = self._detail_tabs.indexOf(self._console_text)
        if self._detail_tabs.currentIndex() == _console_tab_idx:
            self._console_text.setPlainText("")

        # Heatmap: for completed/imported tasks, load from run folder
        run_dir = None
        if status_text in (TaskStatus.COMPLETED.value, TaskStatus.IMPORTED.value,
                           TaskStatus.FAILED.value, TaskStatus.STOPPED.value):
            rundir_item = self._table.item(idx, COL_RUNDIR)
            run_dir = rundir_item.toolTip() if rundir_item else ''
            if not run_dir or not os.path.isdir(run_dir):
                run_dir = None
        self._refresh_heatmap(idx, run_dir)

    def _refresh_heatmap(self, idx: int, output_dir: str | None):
        """Refresh the heatmap tab for the given task index."""
        # Only reload when the heatmap tab is visible
        hm_tab_idx = self._detail_tabs.indexOf(self._hm_canvas.parent())
        if self._detail_tabs.currentIndex() != hm_tab_idx:
            # If task changed, clear so stale data isn't shown later
            if idx != self._hm_last_idx:
                self._hm_canvas.clear_data()
                self._hm_depth_bar.clear_data()
                self._hm_last_idx = idx
                self._hm_cache.pop(idx, None)
            return

        switched = (idx != self._hm_last_idx)
        self._hm_last_idx = idx

        if switched:
            # Try cached data first
            cached = self._hm_cache.get(idx)
            if cached is not None:
                self._hm_canvas._positions = cached['positions']
                self._hm_canvas._data = cached['data']
                self._hm_canvas._log_data = cached['log_data']
                self._hm_canvas._vmax = cached['vmax']
                self._hm_canvas.update()
                self._hm_depth_bar.set_data(cached['data'], cached['positions'])
            else:
                self._hm_canvas.clear_data()
                self._hm_depth_bar.clear_data()

        # Live update or first load after switch
        if self._hm_live_cb.isChecked() or (switched and idx not in self._hm_cache):
            if output_dir:
                csv_path = os.path.join(output_dir, "result_mutation_summary.csv")
                if os.path.isfile(csv_path):
                    self._hm_canvas.load_csv(csv_path)
                    # Cache it
                    if self._hm_canvas._data is not None:
                        self._hm_cache[idx] = {
                            'positions': list(self._hm_canvas._positions),
                            'data': self._hm_canvas._data.copy(),
                            'log_data': self._hm_canvas._log_data.copy(),
                            'vmax': self._hm_canvas._vmax,
                        }
                        self._hm_depth_bar.set_data(
                            self._hm_canvas._data, self._hm_canvas._positions)

    def _on_edit_config_yaml(self):
        """Open the ConfigEditorDialog for the currently selected task's YAML."""
        yaml_path = self._cfg_current_yaml_path
        if not yaml_path:
            QMessageBox.information(self, "No Config",
                                    "No task is selected or no config YAML is set.")
            return
        dlg = ConfigEditorDialog(self, yaml_path)
        dlg.exec()
        # After dialog closes, refresh the config tab to show any changes
        idx = self._selected_task_index
        if idx >= 0:
            self._refresh_detail_pane()

    def _update_config_tab(self, yaml_data: dict, *,
                           actual_data: dict | None = None,
                           status: str = 'queued',
                           template_path: str = ''):
        """Populate left/right Configuration tab panes.

        Left side: always shows the config from the original YAML file.
        Right side:
          - queued: shows overrides that differ from yaml (bold); also CDS preview.
          - running/completed/stopped/failed: shows actual final config, bolding diffs.
        """
        # ── Clear left ──
        while self._cfg_left_layout.rowCount() > 0:
            self._cfg_left_layout.removeRow(0)
        self._cfg_left_labels.clear()

        # ── Clear right ──
        while self._cfg_right_layout.rowCount() > 0:
            self._cfg_right_layout.removeRow(0)
        self._cfg_right_labels.clear()

        # ── Populate left (original YAML) ──
        if not yaml_data:
            self._cfg_left_layout.addRow(_make_selectable_label("(No configuration loaded)"))
        else:
            for key in sorted(yaml_data.keys()):
                lbl = _make_selectable_label(str(yaml_data[key]))
                self._cfg_left_labels[key] = lbl
                self._cfg_left_layout.addRow(f"{key}:", lbl)

        # ── Populate right ──
        if status == 'queued':
            # Show overrides that are active (not "follow yaml")
            FOLLOW_YAML = "(follow yaml)"
            override_map = {}
            for attr, cfg_key in [
                ('_combo_ov_mode',        'ov_mode'),
                ('_combo_aln_mode',       'aln_mode'),
                ('_combo_codon_anl_mode', 'codon_anl_mode'),
            ]:
                if hasattr(self, attr):
                    val = getattr(self, attr).currentText()
                    if val != FOLLOW_YAML:
                        override_map[cfg_key] = val

            if override_map:
                for key, val in sorted(override_map.items()):
                    orig = str(yaml_data.get(key, ''))
                    lbl = _make_selectable_label(val)
                    if val != orig:
                        lbl.setStyleSheet("font-weight: bold;")
                    self._cfg_right_labels[key] = lbl
                    self._cfg_right_layout.addRow(f"{key}:", lbl)
            else:
                self._cfg_right_layout.addRow(_make_selectable_label(
                    "(Output Dir, R1 and R2 file paths are overridden as in the "
                    "task queue above. No additional mode overrides active)"))

            # ── CDS sequence preview ──
            cds_start = yaml_data.get('cdn_template_cds_start', 0)
            cds_end = yaml_data.get('cdn_template_cds_end', None)
            tpl_path = template_path or yaml_data.get('template_file_path', '')
            cds_seq = self._extract_cds_sequence(tpl_path, cds_start, cds_end)
            if cds_seq is not None:
                sep_lbl = QLabel("── CDS Sequence Preview ──")
                sep_lbl.setStyleSheet("color: #666; font-style: italic; margin-top: 8px;")
                self._cfg_right_layout.addRow(sep_lbl)
                start_lbl = _make_selectable_label(str(cds_start))
                self._cfg_right_layout.addRow("cdn_template_cds_start:", start_lbl)
                end_lbl = _make_selectable_label(str(cds_end) if cds_end is not None else "(full length)")
                self._cfg_right_layout.addRow("cdn_template_cds_end:", end_lbl)
                len_lbl = _make_selectable_label(f"{len(cds_seq)} nt")
                self._cfg_right_layout.addRow("CDS length:", len_lbl)
                seq_lbl = _make_selectable_label(cds_seq)
                seq_lbl.setFont(QFont("Courier New", 8))
                seq_lbl.setWordWrap(True)
                self._cfg_right_layout.addRow("CDS seq:", seq_lbl)
        else:
            # running/completed/stopped/failed — show actual config, bold diffs
            right_data = actual_data if actual_data else yaml_data
            if not right_data:
                self._cfg_right_layout.addRow(_make_selectable_label("(No actual config)"))
            else:
                for key in sorted(right_data.keys()):
                    val_str = str(right_data[key])
                    lbl = _make_selectable_label(val_str)
                    orig_str = str(yaml_data.get(key, ''))
                    if val_str != orig_str:
                        lbl.setStyleSheet("font-weight: bold;")
                    self._cfg_right_labels[key] = lbl
                    self._cfg_right_layout.addRow(f"{key}:", lbl)

    @staticmethod
    def _extract_cds_sequence(template_path: str, cds_start: int, cds_end) -> str | None:
        """Read the first sequence from a FASTA file and slice the CDS region.

        Uses the same indexing logic as generate_template_codon_array:
        cds_start is the 0-indexed position of the first codon's A nucleotide.
        cds_end is exclusive (like Python slicing). None means full length.
        """
        if not template_path or not os.path.isfile(template_path):
            return None
        try:
            import dnaio
            with dnaio.open(template_path) as reader:
                for record in reader:
                    seq = record.sequence.upper()
                    if cds_end is None or cds_end <= 0:
                        return seq[cds_start:]
                    return seq[cds_start:cds_end]
            return None
        except Exception:
            return None

    def _refresh_status_bar(self):
        if not self._queue:
            return
        res = self._queue.get_resource_usage()
        self._status_cpu.setText(f"CPU: {res['cpu_percent']:.1f}%")
        # Memory: show task total / mem limit in MB + task percentage of limit
        task_mb = self._queue.get_total_task_memory_mb()
        if HAS_PSUTIL:
            import psutil
            limit_mb = self._queue.memory_limit_mb
            if limit_mb > 0:
                task_pct = task_mb / limit_mb * 100
                self._status_mem.setText(
                    f"Mem: {task_mb:.0f} / {limit_mb} MB ({task_pct:.1f}%)")
            else:
                total_sys_mb = psutil.virtual_memory().total / (1024 * 1024)
                task_pct = task_mb / total_sys_mb * 100 if total_sys_mb > 0 else 0
                self._status_mem.setText(
                    f"Mem: {task_mb:.0f} / {total_sys_mb:.0f} MB ({task_pct:.1f}%)")
        else:
            self._status_mem.setText(f"Mem: {res['memory_percent']:.1f}%")

        # Sync spinbox if queue auto-reduced concurrency
        if self._queue.max_concurrent != self._spin_concurrent.value():
            self._spin_concurrent.blockSignals(True)
            self._spin_concurrent.setValue(self._queue.max_concurrent)
            self._spin_concurrent.blockSignals(False)

        running_text = f"Running: {self._queue.running_count()}"
        if self._queue.is_paused:
            running_text += " (PAUSED)"
        self._status_running.setText(running_text)
        self._status_done.setText(f"Done: {self._queue.completed_count()}")
        self._status_failed.setText(f"Failed: {self._queue.failed_count()}")

    def _refresh_status_bar_idle(self):
        if HAS_PSUTIL:
            import psutil
            vm = psutil.virtual_memory()
            self._status_cpu.setText(f"CPU: {psutil.cpu_percent(interval=0):.1f}%")
            used_mb = (vm.total - vm.available) / (1024 * 1024)
            total_mb = vm.total / (1024 * 1024)
            self._status_mem.setText(
                f"Mem: {used_mb:.0f} MB / {total_mb:.0f} MB ({vm.percent:.1f}%)")

    # ── Event filter (block wheel on unfocused spinboxes) ──────────

    def eventFilter(self, obj, event):
        """Block wheel events on spinboxes that don't have focus."""
        if event.type() == QEvent.Wheel and isinstance(obj, QSpinBox):
            if not obj.hasFocus():
                event.ignore()
                return True
        return super().eventFilter(obj, event)

    # ── Cleanup ──────────────────────────────────────────────────────

    def closeEvent(self, event):
        if self._queue and self._queue.is_active:
            reply = QMessageBox.question(
                self, "Quit",
                "Tasks are still running. Stop all and quit?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
            self._queue.stop_all()
        event.accept()


# ── Entry point ──────────────────────────────────────────────────────

def main():
    # Suppress Wayland platform warning on systems without Wayland (e.g. WSL2)
    if "WAYLAND_DISPLAY" not in os.environ:
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    app = QApplication(sys.argv)
    app.setApplicationName("DMS Task Manager")

    if not HAS_PSUTIL:
        QMessageBox.warning(None, "psutil not found",
                            "psutil is not installed. CPU/memory monitoring will be disabled.\n"
                            "Install with: pip install psutil")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
