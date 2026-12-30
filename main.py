"""
main.py - Modern PySide6 + OpenCASCADE (OCP) + VTK desktop application
for STEP 3D Model Viewing and Precision B-Rep Dimension Measurement.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

os.environ.setdefault("QT_API", "pyside6")

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QStatusBar,
    QToolBar,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cad_loader import LoadedModel, PartNode, load_step_file
from measure_engine import (
    EntityGeometry,
    MeasurementResult,
    format_length,
    measure_pair,
    measure_single,
)
from viewer_widget import CADViewerWidget

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #12171e;
    color: #e6edf3;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Noto Sans CJK TC", sans-serif;
    font-size: 13px;
}
QToolBar {
    background-color: #181f28;
    border-bottom: 1px solid #2b3440;
    spacing: 5px;
    padding: 4px 6px;
}
QDockWidget::title {
    background-color: #181f28;
    padding: 7px 10px;
    border-bottom: 1px solid #2b3440;
    font-weight: 600;
    color: #c9d6e4;
}
QPushButton {
    background-color: #212a36;
    border: 1px solid #323f4f;
    border-radius: 5px;
    padding: 5px 10px;
    color: #e6edf3;
}
QPushButton:hover {
    background-color: #2b3747;
    border-color: #4f86f7;
}
QPushButton:checked {
    background-color: #e66a00;
    border-color: #ff9436;
    color: #ffffff;
    font-weight: 600;
}
QComboBox, QLineEdit {
    background-color: #181f28;
    border: 1px solid #323f4f;
    border-radius: 5px;
    padding: 4px 8px;
    color: #e6edf3;
}
QTreeWidget, QListWidget {
    background-color: #151b23;
    border: 1px solid #27313d;
    border-radius: 5px;
    outline: none;
}
QTreeWidget::item:selected, QListWidget::item:selected {
    background-color: #224472;
    color: #ffffff;
}
QTreeWidget::item:hover, QListWidget::item:hover {
    background-color: #1d2734;
}
QFrame#InfoCard {
    background-color: #181f28;
    border: 1px solid #2b3440;
    border-radius: 6px;
    padding: 6px;
}
QStatusBar {
    background-color: #151b23;
    border-top: 1px solid #2b3440;
}
QProgressBar {
    border: 1px solid #323f4f;
    border-radius: 4px;
    background-color: #181f28;
    text-align: center;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}
"""

LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #f3f6fa;
    color: #1b222c;
    font-family: "Segoe UI", "Microsoft JhengHei UI", "Noto Sans CJK TC", sans-serif;
    font-size: 13px;
}
QToolBar {
    background-color: #ffffff;
    border-bottom: 1px solid #d4dde7;
    spacing: 5px;
    padding: 4px 6px;
}
QDockWidget::title {
    background-color: #e9eff6;
    padding: 7px 10px;
    border-bottom: 1px solid #d4dde7;
    font-weight: 600;
    color: #1b222c;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #c6d1de;
    border-radius: 5px;
    padding: 5px 10px;
    color: #1b222c;
}
QPushButton:hover {
    background-color: #eaf2ff;
    border-color: #2563eb;
}
QPushButton:checked {
    background-color: #e66a00;
    border-color: #c75a00;
    color: #ffffff;
    font-weight: 600;
}
QComboBox, QLineEdit {
    background-color: #ffffff;
    border: 1px solid #c6d1de;
    border-radius: 5px;
    padding: 4px 8px;
    color: #1b222c;
}
QTreeWidget, QListWidget {
    background-color: #ffffff;
    border: 1px solid #d4dde7;
    border-radius: 5px;
    outline: none;
}
QTreeWidget::item:selected, QListWidget::item:selected {
    background-color: #dbeafe;
    color: #1e3a8a;
}
QFrame#InfoCard {
    background-color: #ffffff;
    border: 1px solid #d4dde7;
    border-radius: 6px;
    padding: 6px;
}
QStatusBar {
    background-color: #e9eff6;
    border-top: 1px solid #d4dde7;
}
QProgressBar {
    border: 1px solid #c6d1de;
    border-radius: 4px;
    background-color: #ffffff;
    text-align: center;
    height: 16px;
}
QProgressBar::chunk {
    background-color: #2563eb;
    border-radius: 3px;
}
"""


class StepLoaderWorker(QThread):
    """Background worker thread for non-blocking STEPCAF parsing & meshing."""

    progress = Signal(int, str)
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, filepath: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._filepath = filepath

    def run(self) -> None:
        try:
            model = load_step_file(
                self._filepath,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
            )
            self.loaded.emit(model)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    """Main desktop application window for STEP 3D viewing and B-Rep measurement."""

    def __init__(self, initial_file: Optional[str] = None) -> None:
        super().__init__()
        self.setWindowTitle("STEP 3D 模型檢視與精準 B-Rep 尺寸量測工具")
        self.resize(1440, 880)
        self.setAcceptDrops(True)

        self._model: Optional[LoadedModel] = None
        self._loader_thread: Optional[StepLoaderWorker] = None
        self._dark_theme: bool = True
        self._unit: str = "mm"
        self._tree_items_by_id: Dict[int, QTreeWidgetItem] = {}
        self._updating_tree_checks: bool = False

        # Measurement state
        self._next_measure_id: int = 1
        self._measurements: List[MeasurementResult] = []
        self._first_pick: Optional[EntityGeometry] = None

        # Central 3D Viewer
        self.viewer = CADViewerWidget(self)
        self.setCentralWidget(self.viewer)
        self.viewer.hoverChanged.connect(self._on_hover_changed)
        self.viewer.partClicked.connect(self._on_viewer_part_clicked)
        self.viewer.entityPicked.connect(self._on_entity_picked)

        self._build_toolbars()
        self._build_assembly_dock()
        self._build_measure_dock()
        self._build_status_bar()
        self._bind_shortcuts()

        self._apply_theme(dark=True)

        if initial_file and os.path.isfile(initial_file):
            self.open_step_file(initial_file)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_toolbars(self) -> None:
        # Primary CAD toolbar
        tb = QToolBar("主工具列", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        btn_open = QPushButton("開啟 STEP")
        btn_open.setToolTip("開啟 .step / .stp 檔案 (Ctrl+O)，或直接拖放檔案至視窗")
        btn_open.clicked.connect(self._prompt_open_file)
        tb.addWidget(btn_open)

        tb.addSeparator()

        tb.addWidget(QLabel(" 顯示: "))
        self._display_combo = QComboBox()
        self._display_combo.addItem("實體＋邊線", "shaded_edges")
        self._display_combo.addItem("純實體", "shaded")
        self._display_combo.addItem("線框", "wireframe")
        self._display_combo.addItem("半透明 (X-Ray)", "xray")
        self._display_combo.currentIndexChanged.connect(self._on_display_mode_changed)
        tb.addWidget(self._display_combo)

        tb.addSeparator()

        # Standard view buttons
        views = [
            ("等角", "iso"),
            ("上", "top"),
            ("下", "bottom"),
            ("前", "front"),
            ("後", "back"),
            ("左", "left"),
            ("右", "right"),
        ]
        for label, key in views:
            btn = QPushButton(label)
            btn.setFixedWidth(40)
            btn.clicked.connect(lambda _checked=False, k=key: self.viewer.set_standard_view(k))
            tb.addWidget(btn)

        btn_fit = QPushButton("置中")
        btn_fit.setToolTip("一鍵置中縮放 (Fit All)，或在畫面雙擊左鍵")
        btn_fit.clicked.connect(self.viewer.fit_all)
        tb.addWidget(btn_fit)

        tb.addSeparator()

        # Measure mode toggle
        self._btn_measure = QPushButton("📏 量測模式")
        self._btn_measure.setCheckable(True)
        self._btn_measure.setToolTip("啟用精準 B-Rep 尺寸量測模式 (按 Esc 取消起點)")
        self._btn_measure.toggled.connect(self._on_measure_mode_toggled)
        tb.addWidget(self._btn_measure)

        tb.addSeparator()

        # Grid, BBox, Theme toggles
        self._chk_grid = QCheckBox("底面網格")
        self._chk_grid.setChecked(True)
        self._chk_grid.toggled.connect(self.viewer.set_grid_visible)
        tb.addWidget(self._chk_grid)

        self._chk_bbox = QCheckBox("外框尺寸盒")
        self._chk_bbox.setChecked(False)
        self._chk_bbox.toggled.connect(self.viewer.set_bbox_visible)
        tb.addWidget(self._chk_bbox)

        tb.addSeparator()

        self._btn_theme = QPushButton("☀ 淺色背景")
        self._btn_theme.clicked.connect(self._toggle_theme)
        tb.addWidget(self._btn_theme)

        # Second toolbar row: Clipping Plane controls
        self.addToolBarBreak()
        clip_tb = QToolBar("剖面檢視工具列", self)
        clip_tb.setMovable(False)
        self.addToolBar(clip_tb)

        self._chk_clip = QCheckBox("剖面檢視 (Clipping Plane)")
        self._chk_clip.toggled.connect(self._update_clipping)
        clip_tb.addWidget(self._chk_clip)

        clip_tb.addWidget(QLabel("  剖面軸: "))
        self._clip_axis_combo = QComboBox()
        self._clip_axis_combo.addItems(["X", "Y", "Z"])
        self._clip_axis_combo.currentTextChanged.connect(self._update_clipping)
        clip_tb.addWidget(self._clip_axis_combo)

        clip_tb.addWidget(QLabel("  位置: "))
        self._clip_slider = QSlider(Qt.Orientation.Horizontal)
        self._clip_slider.setRange(0, 100)
        self._clip_slider.setValue(50)
        self._clip_slider.setFixedWidth(220)
        self._clip_slider.valueChanged.connect(self._update_clipping)
        clip_tb.addWidget(self._clip_slider)

        self._clip_pct_label = QLabel(" 50% ")
        self._clip_pct_label.setFixedWidth(44)
        clip_tb.addWidget(self._clip_pct_label)

        self._chk_clip_invert = QCheckBox("反轉方向")
        self._chk_clip_invert.toggled.connect(self._update_clipping)
        clip_tb.addWidget(self._chk_clip_invert)

    def _build_assembly_dock(self) -> None:
        dock = QDockWidget("裝配體零件樹", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea)
        dock.setMinimumWidth(260)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(6)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("🔍 搜尋零件名稱...")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._filter_assembly_tree)
        vbox.addWidget(self._search_edit)

        btn_row = QHBoxLayout()
        btn_isolate = QPushButton("單獨檢視")
        btn_isolate.clicked.connect(self._isolate_selected_part)
        btn_show_all = QPushButton("全部顯示")
        btn_show_all.clicked.connect(self._show_all_parts)
        btn_row.addWidget(btn_isolate)
        btn_row.addWidget(btn_show_all)
        vbox.addLayout(btn_row)

        self._tree = QTreeWidget()
        self._tree.setHeaderHidden(True)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._show_tree_context_menu)
        self._tree.itemChanged.connect(self._on_tree_item_changed)
        self._tree.currentItemChanged.connect(self._on_tree_selection_changed)
        vbox.addWidget(self._tree, 1)

        # Selected part bounding box info card
        info_card = QFrame()
        info_card.setObjectName("InfoCard")
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(8, 6, 8, 6)
        self._part_info_label = QLabel("尚未選取零件\n邊界框尺寸: —")
        self._part_info_label.setWordWrap(True)
        info_layout.addWidget(self._part_info_label)
        vbox.addWidget(info_card)

        dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)

    def _build_measure_dock(self) -> None:
        dock = QDockWidget("精準 B-Rep 尺寸量測", self)
        dock.setAllowedAreas(Qt.DockWidgetArea.RightDockWidgetArea | Qt.DockWidgetArea.LeftDockWidgetArea)
        dock.setMinimumWidth(300)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(8, 8, 8, 8)
        vbox.setSpacing(8)

        # Unit + Measure Sub-mode row
        top_row = QHBoxLayout()
        top_row.addWidget(QLabel("單位:"))
        self._unit_combo = QComboBox()
        self._unit_combo.addItems(["mm", "cm", "in"])
        self._unit_combo.currentTextChanged.connect(self._on_unit_changed)
        top_row.addWidget(self._unit_combo)

        top_row.addSpacing(8)
        top_row.addWidget(QLabel("模式:"))
        self._measure_submode_combo = QComboBox()
        self._measure_submode_combo.addItem("雙選量測", "dual")
        self._measure_submode_combo.addItem("單選快查", "single")
        self._measure_submode_combo.currentIndexChanged.connect(self._cancel_first_pick)
        top_row.addWidget(self._measure_submode_combo, 1)
        vbox.addLayout(top_row)

        # Active pick status banner
        status_card = QFrame()
        status_card.setObjectName("InfoCard")
        sc_layout = QVBoxLayout(status_card)
        sc_layout.setContentsMargins(8, 6, 8, 6)
        self._measure_status_label = QLabel(
            "點擊上方「📏 量測模式」開始量測。\n支援：面↔面、圓孔圓心距、邊線長度與直徑快查。"
        )
        self._measure_status_label.setWordWrap(True)
        sc_layout.addWidget(self._measure_status_label)
        vbox.addWidget(status_card)

        # Measurement history list
        vbox.addWidget(QLabel("量測歷史清單:"))
        self._measure_list = QListWidget()
        self._measure_list.setWordWrap(True)
        vbox.addWidget(self._measure_list, 1)

        # Action buttons
        btn_row = QHBoxLayout()
        btn_del = QPushButton("刪除選取")
        btn_del.clicked.connect(self._delete_selected_measurement)
        btn_clear = QPushButton("全部清除")
        btn_clear.clicked.connect(self._clear_all_measurements)
        btn_copy = QPushButton("複製全部")
        btn_copy.clicked.connect(self._copy_all_measurements)
        btn_row.addWidget(btn_del)
        btn_row.addWidget(btn_clear)
        btn_row.addWidget(btn_copy)
        vbox.addLayout(btn_row)

        dock.setWidget(container)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.setStatusBar(sb)

        self._status_label = QLabel("就緒 — 請開啟或拖放 .step / .stp 檔案")
        sb.addWidget(self._status_label, 1)

        self._progress_bar = QProgressBar()
        self._progress_bar.setFixedWidth(220)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.hide()
        sb.addPermanentWidget(self._progress_bar)

    def _bind_shortcuts(self) -> None:
        open_sc = QShortcut(QKeySequence("Ctrl+O"), self)
        open_sc.activated.connect(self._prompt_open_file)

        esc_sc = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        esc_sc.activated.connect(self._cancel_first_pick)

    # ------------------------------------------------------------------
    # Theme & File Loading (Drag-Drop + QThread)
    # ------------------------------------------------------------------
    def _apply_theme(self, dark: bool) -> None:
        self._dark_theme = dark
        self.setStyleSheet(DARK_QSS if dark else LIGHT_QSS)
        self.viewer.set_theme(dark=dark)
        self._btn_theme.setText("☀ 淺色背景" if dark else "🌙 深色背景")

    def _toggle_theme(self) -> None:
        self._apply_theme(not self._dark_theme)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.toLocalFile().lower().endswith((".step", ".stp")):
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path.lower().endswith((".step", ".stp")):
                self.open_step_file(path)
                return

    def _prompt_open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "開啟 STEP 3D 模型",
            "",
            "STEP 檔案 (*.step *.stp *.STEP *.STP);;所有檔案 (*.*)",
        )
        if path:
            self.open_step_file(path)

    def open_step_file(self, filepath: str) -> None:
        if self._loader_thread is not None and self._loader_thread.isRunning():
            QMessageBox.information(self, "載入中", "目前正在解析 STEP 檔案，請稍候完成。")
            return

        self._progress_bar.setValue(0)
        self._progress_bar.show()
        self._status_label.setText(f"正在載入 {os.path.basename(filepath)} ...")

        self._loader_thread = StepLoaderWorker(filepath, self)
        self._loader_thread.progress.connect(self._on_load_progress)
        self._loader_thread.loaded.connect(self._on_model_loaded)
        self._loader_thread.failed.connect(self._on_load_failed)
        self._loader_thread.start()

    def _on_load_progress(self, pct: int, msg: str) -> None:
        self._progress_bar.setValue(pct)
        self._status_label.setText(msg)

    def _on_model_loaded(self, model: LoadedModel) -> None:
        self._progress_bar.hide()
        self._model = model
        self._clear_all_measurements()
        self._cancel_first_pick()

        self.viewer.set_model(model)
        self._populate_assembly_tree(model)

        dx, dy, dz = model.overall_dimensions
        fname = os.path.basename(model.filepath)
        self.setWindowTitle(f"STEP 3D 模型檢視與精準 B-Rep 尺寸量測 — {fname}")
        self._status_label.setText(
            f"已載入 {fname} | 整體尺寸: "
            f"{format_length(dx, self._unit)} × {format_length(dy, self._unit)} × {format_length(dz, self._unit)} | "
            f"{len(model.faces_by_id)} 面 / {len(model.edges_by_id)} 邊"
        )

    def _on_load_failed(self, err: str) -> None:
        self._progress_bar.hide()
        self._status_label.setText("載入失敗")
        QMessageBox.critical(self, "STEP 載入失敗", f"無法載入 STEP 檔案：\n{err}")

    # ------------------------------------------------------------------
    # Assembly Tree Operations
    # ------------------------------------------------------------------
    def _populate_assembly_tree(self, model: LoadedModel) -> None:
        self._updating_tree_checks = True
        self._tree.clear()
        self._tree_items_by_id.clear()

        def _add_node(node: PartNode, parent_item: Optional[QTreeWidgetItem]) -> None:
            icon_prefix = "📁 " if node.is_assembly else "🧊 "
            item = QTreeWidgetItem([f"{icon_prefix}{node.name}"])
            item.setData(0, Qt.ItemDataRole.UserRole, node.node_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked)
            self._tree_items_by_id[node.node_id] = item
            if parent_item is None:
                self._tree.addTopLevelItem(item)
            else:
                parent_item.addChild(item)
            for child in node.children:
                _add_node(child, item)

        for root in model.root_nodes:
            _add_node(root, None)

        self._tree.expandAll()
        self._updating_tree_checks = False

    def _filter_assembly_tree(self, text: str) -> None:
        query = text.strip().lower()

        def _apply_filter(item: QTreeWidgetItem) -> bool:
            matched_self = not query or query in item.text(0).lower()
            matched_child = False
            for i in range(item.childCount()):
                if _apply_filter(item.child(i)):
                    matched_child = True
            visible = matched_self or matched_child
            item.setHidden(not visible)
            return visible

        for i in range(self._tree.topLevelItemCount()):
            _apply_filter(self._tree.topLevelItem(i))

    def _collect_leaf_part_ids(self, node_id: int) -> List[int]:
        if self._model is None:
            return []
        node = self._model.parts_by_id.get(node_id)
        if node is None:
            return []
        if not node.is_assembly:
            return [node.node_id]
        ids: List[int] = []
        for ch in node.children:
            ids.extend(self._collect_leaf_part_ids(ch.node_id))
        return ids

    def _on_tree_item_changed(self, item: QTreeWidgetItem, _col: int) -> None:
        if self._updating_tree_checks or self._model is None:
            return
        node_id = item.data(0, Qt.ItemDataRole.UserRole)
        checked = item.checkState(0) == Qt.CheckState.Checked

        self._updating_tree_checks = True

        def _set_subtree(it: QTreeWidgetItem, state: Qt.CheckState) -> None:
            it.setCheckState(0, state)
            for i in range(it.childCount()):
                _set_subtree(it.child(i), state)

        _set_subtree(item, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._updating_tree_checks = False

        leaf_ids = self._collect_leaf_part_ids(node_id)
        self.viewer.set_parts_visibility_map({pid: checked for pid in leaf_ids})

    def _on_tree_selection_changed(
        self, current: Optional[QTreeWidgetItem], _prev: Optional[QTreeWidgetItem]
    ) -> None:
        if current is None or self._model is None:
            self.viewer.highlight_part(None)
            self._part_info_label.setText("尚未選取零件\n邊界框尺寸: —")
            return
        node_id = current.data(0, Qt.ItemDataRole.UserRole)
        node = self._model.parts_by_id.get(node_id)
        if node is None:
            return
        self.viewer.highlight_part(None if node.is_assembly else node.node_id)
        self._update_part_info_card(node)

    def _update_part_info_card(self, node: PartNode) -> None:
        dx, dy, dz = node.dimensions
        kind = "裝配體" if node.is_assembly else "零件"
        self._part_info_label.setText(
            f"{kind}: {node.name}\n"
            f"邊界框尺寸 (X × Y × Z):\n"
            f"{format_length(dx, self._unit)} × {format_length(dy, self._unit)} × {format_length(dz, self._unit)}"
        )

    def _on_viewer_part_clicked(self, part_id: int) -> None:
        item = self._tree_items_by_id.get(part_id)
        if item is not None:
            self._tree.setCurrentItem(item)
            self._tree.scrollToItem(item)

    def _show_tree_context_menu(self, pos) -> None:
        item = self._tree.itemAt(pos)
        if item is None:
            return
        self._tree.setCurrentItem(item)
        menu = QMenu(self)
        act_isolate = menu.addAction("單獨檢視 (Isolate)")
        act_show_all = menu.addAction("全部顯示 (Show All)")
        act_hide = menu.addAction("隱藏此項目")

        chosen = menu.exec(self._tree.viewport().mapToGlobal(pos))
        if chosen == act_isolate:
            self._isolate_selected_part()
        elif chosen == act_show_all:
            self._show_all_parts()
        elif chosen == act_hide:
            item.setCheckState(0, Qt.CheckState.Unchecked)

    def _isolate_selected_part(self) -> None:
        item = self._tree.currentItem()
        if item is None or self._model is None:
            return
        target_id = item.data(0, Qt.ItemDataRole.UserRole)
        keep_ids = set(self._collect_leaf_part_ids(target_id))

        self._updating_tree_checks = True
        vis_map: Dict[int, bool] = {}
        for nid, node in self._model.parts_by_id.items():
            if not node.is_assembly:
                vis = nid in keep_ids
                vis_map[nid] = vis
                it = self._tree_items_by_id.get(nid)
                if it is not None:
                    it.setCheckState(
                        0, Qt.CheckState.Checked if vis else Qt.CheckState.Unchecked
                    )
        self._updating_tree_checks = False
        self.viewer.set_parts_visibility_map(vis_map)

    def _show_all_parts(self) -> None:
        if self._model is None:
            return
        self._updating_tree_checks = True
        vis_map: Dict[int, bool] = {}
        for nid, it in self._tree_items_by_id.items():
            it.setCheckState(0, Qt.CheckState.Checked)
            node = self._model.parts_by_id.get(nid)
            if node is not None and not node.is_assembly:
                vis_map[nid] = True
        self._updating_tree_checks = False
        self.viewer.set_parts_visibility_map(vis_map)

    # ------------------------------------------------------------------
    # Display Mode, Clipping Plane & Hover Status
    # ------------------------------------------------------------------
    def _on_display_mode_changed(self) -> None:
        mode = self._display_combo.currentData()
        if mode:
            self.viewer.set_display_mode(mode)

    def _update_clipping(self) -> None:
        pct = self._clip_slider.value()
        self._clip_pct_label.setText(f" {pct}% ")
        self.viewer.set_clipping(
            enabled=self._chk_clip.isChecked(),
            axis=self._clip_axis_combo.currentText(),
            ratio=pct / 100.0,
            invert=self._chk_clip_invert.isChecked(),
        )

    def _on_hover_changed(self, text: str) -> None:
        if text:
            self._status_label.setText(text)
        elif self._model is not None:
            self._status_label.setText(f"模型就緒: {os.path.basename(self._model.filepath)}")

    # ------------------------------------------------------------------
    # Precision B-Rep Measurement Workflow
    # ------------------------------------------------------------------
    def _on_measure_mode_toggled(self, checked: bool) -> None:
        self.viewer.set_measure_mode(checked)
        self._cancel_first_pick()
        if checked:
            self._update_measure_status_banner()
        else:
            self._measure_status_label.setText(
                "點擊上方「📏 量測模式」開始量測。\n支援：面↔面、圓孔圓心距、邊線長度與直徑快查。"
            )

    def _update_measure_status_banner(self) -> None:
        if not self._btn_measure.isChecked():
            return
        submode = self._measure_submode_combo.currentData()
        if submode == "single":
            self._measure_status_label.setText(
                "【單選快查模式】\n直接點擊圓邊、圓柱面、直線邊或平面即可顯示精準 B-Rep 參數。"
            )
            return

        if self._first_pick is None:
            self._measure_status_label.setText(
                "【雙選量測模式】\n請點選第 1 個幾何（面 / 邊 / 圓孔）。\n（按 Esc 可隨時取消起點）"
            )
        else:
            self._measure_status_label.setText(
                f"已選起點: {self._first_pick.hover_summary(self._unit)}\n"
                "請點選第 2 個幾何完成量測（按 Esc 取消）。"
            )

    def _cancel_first_pick(self) -> None:
        self._first_pick = None
        self.viewer.clear_anchor_highlight()
        self._update_measure_status_banner()

    def _on_entity_picked(self, geom: EntityGeometry) -> None:
        submode = self._measure_submode_combo.currentData()
        try:
            if submode == "single":
                res = measure_single(geom, self._next_measure_id)
                self._next_measure_id += 1
                self._record_measurement(res)
                return

            # Dual-pick mode
            if self._first_pick is None:
                self._first_pick = geom
                self.viewer.set_anchor_highlight(geom)
                self._update_measure_status_banner()
                return

            # If user clicks the exact same entity twice, treat as quick single-entity inspection
            if (
                self._first_pick.kind == geom.kind
                and self._first_pick.entity_id == geom.entity_id
            ):
                res = measure_single(geom, self._next_measure_id)
            else:
                res = measure_pair(self._first_pick, geom, self._next_measure_id)

            self._next_measure_id += 1
            self._first_pick = None
            self.viewer.clear_anchor_highlight()
            self._record_measurement(res)
            self._update_measure_status_banner()
        except Exception as exc:
            self._cancel_first_pick()
            QMessageBox.warning(self, "量測計算失敗", f"無法完成 B-Rep 量測：\n{exc}")

    def _record_measurement(self, result: MeasurementResult) -> None:
        self._measurements.append(result)
        item = QListWidgetItem("\n".join(result.format_lines(self._unit)))
        item.setData(Qt.ItemDataRole.UserRole, result.measure_id)
        self._measure_list.addItem(item)
        self._measure_list.scrollToBottom()
        self.viewer.add_measurement_annotation(result)

    def _on_unit_changed(self, unit: str) -> None:
        self._unit = unit
        self.viewer.set_unit(unit)
        # Refresh measurement history display
        self._measure_list.clear()
        for res in self._measurements:
            item = QListWidgetItem("\n".join(res.format_lines(self._unit)))
            item.setData(Qt.ItemDataRole.UserRole, res.measure_id)
            self._measure_list.addItem(item)
        # Refresh part info card if a part is selected
        cur = self._tree.currentItem()
        if cur is not None and self._model is not None:
            node = self._model.parts_by_id.get(cur.data(0, Qt.ItemDataRole.UserRole))
            if node is not None:
                self._update_part_info_card(node)
        self._update_measure_status_banner()

    def _delete_selected_measurement(self) -> None:
        row = self._measure_list.currentRow()
        if row < 0:
            return
        item = self._measure_list.takeItem(row)
        mid = item.data(Qt.ItemDataRole.UserRole)
        self._measurements = [m for m in self._measurements if m.measure_id != mid]
        self.viewer.remove_measurement_annotation(mid)

    def _clear_all_measurements(self) -> None:
        self._measurements.clear()
        self._measure_list.clear()
        self.viewer.clear_all_annotations()

    def _copy_all_measurements(self) -> None:
        if not self._measurements:
            self._status_label.setText("量測清單目前為空，沒有可複製的資料。")
            return
        text = "\n\n".join(m.to_clipboard_text(self._unit) for m in self._measurements)
        QApplication.clipboard().setText(text)
        self._status_label.setText(f"已複製 {len(self._measurements)} 筆精準量測結果到剪貼簿。")


def _setup_crash_logging() -> str:
    """Enable faulthandler and global exception logging to crash_log.txt next to the app."""
    import faulthandler
    import tempfile
    import traceback

    base_dir = (
        os.path.dirname(os.path.abspath(sys.executable))
        if getattr(sys, "frozen", False)
        else os.path.dirname(os.path.abspath(__file__))
    )
    log_path = os.path.join(base_dir, "crash_log.txt")
    try:
        fh = open(log_path, "a", encoding="utf-8", errors="replace")
    except Exception:
        log_path = os.path.join(tempfile.gettempdir(), "StepBRepViewer_crash_log.txt")
        fh = open(log_path, "a", encoding="utf-8", errors="replace")

    try:
        faulthandler.enable(file=fh, all_threads=True)
    except Exception:
        pass

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        try:
            fh.write("\n=== Unhandled Python Exception ===\n")
            fh.write(tb_text)
            fh.flush()
        except Exception:
            pass
        try:
            QMessageBox.critical(
                None,
                "程式發生未預期錯誤",
                f"錯誤資訊已記錄至：\n{log_path}\n\n{exc_type.__name__}: {exc_value}",
            )
        except Exception:
            pass

    sys.excepthook = _excepthook
    # Keep file handle alive for process lifetime
    _setup_crash_logging._fh = fh  # type: ignore[attr-defined]
    return log_path


def main() -> int:
    _setup_crash_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("STEP 3D Viewer & B-Rep Precision Measurer")
    initial_file = sys.argv[1] if len(sys.argv) > 1 else None
    win = MainWindow(initial_file=initial_file)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
