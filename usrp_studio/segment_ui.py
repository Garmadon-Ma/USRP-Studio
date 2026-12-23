from pathlib import Path

from PySide6 import QtCore, QtWidgets as W
import numpy as np

from .editors import CenteredCombo
from .icons import IconButton
from .openset import ood_folder, ood_groups, read_ood, reference
from .score_panel import ScorePanel
from .recognition import EMITTERS, LABELS, MODS, checkpoint, load_model, predict
from .segments import (DEFAULT_ROOT, SPLITS, browser_records, blocks, read_window, check_file_source,
                       locate_segment, recognition_folder, recognition_groups,
                       simulation_records, simulation_file)


def combo(title):
    widget = CenteredCombo()
    widget.setAccessibleName(title)
    widget.setToolTip(title)
    widget.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToContents)
    return widget


def number_box():
    widget = W.QSpinBox()
    widget.setRange(1, 1)
    widget.setKeyboardTracking(False)
    widget.setPrefix("第 ")
    widget.setSuffix(" 段")
    widget.setMinimumWidth(122)
    widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    return widget


def caption(text, style="Muted"):
    widget = W.QLabel(text)
    widget.setObjectName(style)
    widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    return widget


class SegmentBar(W.QWidget):
    selected = QtCore.Signal(object, object)
    error = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("Row")
        self.root = DEFAULT_ROOT
        self.rows = []
        self.capture_root = None
        self.data = self.path = self.constellation_window = None
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self.split = combo("数据集")
        self.mod = combo("调制方式")
        self.tx = combo("辐射源")
        self.matches = []
        self.current_row = None
        self.file_index = 0
        self.index = number_box()
        self.index.setEnabled(False)
        self.prev = IconButton("prev", "上一段", self.index.stepDown)
        self.next = IconButton("next", "下一段", self.index.stepUp)
        self.total = caption("")
        self.export = IconButton("export", "导出当前 1024 点", self.save)
        self.browse = IconButton("folder", "打开 NPY 或切片库", self.choose)
        for control in (self.prev, self.next, self.export):
            control.setEnabled(False)
        for widget in (self.browse, self.split, self.mod, self.tx, self.prev,
                       self.index, self.next, self.total, self.export):
            layout.addWidget(widget)
        self.split.currentIndexChanged.connect(self.change_source)
        self.mod.currentIndexChanged.connect(self.change_modulation)
        self.tx.currentIndexChanged.connect(self.filter)
        self.index.valueChanged.connect(self.refresh)

    def choose(self):
        name, _ = W.QFileDialog.getOpenFileName(
            self, "打开本地切片", str(self.capture_root or self.root),
            "NumPy (*.npy);;切片库 (manifest.json)")
        if not name:
            return
        path = Path(name)
        if path.name.lower() == "manifest.json":
            self.load(path.parent)
            return
        try:
            if path.suffix.lower() != ".npy":
                raise ValueError("请选择 NPY 文件或切片库的 manifest.json")
            # An original recording has a receipt. Only exported copies need a lookup.
            records = []
            if self.capture_root and not (path.parent / "receipt.json").is_file():
                records = simulation_records(self.capture_root / "SIMULATION")
            row = simulation_file(path, records)
            data, context = read_window(row["file"], 0)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            W.QMessageBox.warning(self, "无法打开本地切片", str(exc))
            return
        self._show_library(False)
        self.browse.setToolTip(str(row["file"]))
        self._set_range([row], 1)
        self._show_block(row, 0, data, context)

    def _show_library(self, visible):
        for box in (self.split, self.mod, self.tx):
            box.setVisible(visible)

    def open_sources(self, output):
        self.capture_root = Path(output).resolve() if output else None
        self._show_library(True)
        self.browse.setToolTip("打开 NPY 或切片库")
        if not self.rows and (self.root / "manifest.json").is_file():
            self.load(self.root, inline_error=True)
        elif self.rows:
            if self.matches and self.matches[0]["split"] == "simulation":
                self.filter()
            else:
                self.refresh()
        else:
            self._show_library(False)
            self._set_range([], 1)
            self.current_row = self.data = self.path = self.constellation_window = None
            self.total.clear()

    def load(self, root, *, inline_error=False):
        try:
            rows = browser_records(root)
        except Exception as e:
            if inline_error:
                self.error.emit(str(e))
            else:
                W.QMessageBox.warning(self, "切片目录不可用", str(e))
            return
        self.root, self.rows = Path(root), rows
        self._show_library(True)
        self.browse.setToolTip("打开 NPY 或切片库")
        items = [(label, key) for key, label in SPLITS.items() if any(r["split"] == key for r in rows)]
        self._fill(self.split, items)
        self.change_source()

    @staticmethod
    def _fill(box, items, selected=None):
        with QtCore.QSignalBlocker(box):
            box.clear()
            for label, key in items:
                box.addItem(label, key)
            if selected is not None and box.findData(selected) >= 0:
                box.setCurrentIndex(box.findData(selected))

    def change_source(self):
        split = self.split.currentData()
        keys = [m for m in MODS if any(r["mod"] == m and r["split"] == split for r in self.rows)]
        self._fill(self.mod, [(m,m) for m in keys], self.mod.currentData())
        self.change_modulation()

    def change_modulation(self):
        split, mod = self.split.currentData(), self.mod.currentData()
        keys = [tx for tx in EMITTERS if any(r["mod"] == mod and r["tx"] == tx and r["split"] == split
                                              for r in self.rows)]
        self._fill(self.tx, [(tx,tx) for tx in keys], self.tx.currentData())
        self.filter()

    def filter(self):
        rows = [r for r in self.rows if r["split"] == self.split.currentData()
                and r["mod"] == self.mod.currentData() and r["tx"] == self.tx.currentData()]
        rows.sort(key=lambda r: (r["repeat"], r["stamp"], r["file"]))
        number = 1 if not rows or rows[0]["start"] else (rows[0]["count"]+1)//2
        self._set_range(rows, number)
        self.refresh()

    def _set_range(self, rows, number):
        self.matches = rows
        n = sum(r["count"] for r in rows)
        self.index.setEnabled(n > 0)
        with QtCore.QSignalBlocker(self.index):
            self.index.setRange(1, max(1, n))
            self.index.setValue(number)
        self.total.setText(f"/ {n:,}")
        self.export.setEnabled(False)
        self.prev.setEnabled(number > 1)
        self.next.setEnabled(number < n)

    def refresh(self):
        self.export.setEnabled(False)
        self.current_row = None
        self.path = self.data = self.constellation_window = None
        if not self.matches:
            self.error.emit("没有匹配的采集记录")
            return
        try:
            row, index = locate_segment(self.matches, self.index.value())
            data, context = read_window(self.root / row["file"], index, start=row["start"])
        except Exception as e:
            self.error.emit(str(e))
            return
        self._show_block(row, index, data, context)

    def _show_block(self, row, index, data, context):
        self.path = self.root / row["file"]
        self.data, self.constellation_window = data, context
        self.current_row = row
        self.file_index = index
        self.prev.setEnabled(self.index.value() > 1)
        self.next.setEnabled(self.index.value() < self.index.maximum())
        self.export.setEnabled(True)
        self.selected.emit(self.data, row)

    def save(self):
        row = self.current_row
        if row is None:
            return
        source = row.get("tx", "IQ")
        name = f'{row["split"]}_{row["mod"]}_{source}_{self.path.stem}_{self.index.value():05d}.npy'
        target = W.QFileDialog.getSaveFileName(self, "导出单段", name, "NumPy (*.npy)")[0]
        if target:
            try:
                path = Path(target if target.endswith(".npy") else target + ".npy").resolve()
                if path == self.path.resolve() or path in {(self.root / r["file"]).resolve() for r in self.rows}:
                    raise ValueError("不能覆盖切片库中的采集记录")
                np.save(path, self.data, allow_pickle=False)
            except Exception as e:
                W.QMessageBox.warning(self, "导出失败", str(e))


def format_confidence(value):
    """Show bounds when the displayed precision would imply certainty."""
    percent = float(value) * 100
    if percent > 99.99:
        return ">99.99%"
    if percent < 0.01:
        return "<0.01%"
    return f"{percent:.2f}%"


def segment_task(modulation, tx=None):
    return dict(modulation=modulation, tx=tx, rate=400000, local_segment=True,
                sps=16, alpha=.5, filter_span=4)


class InferencePage(W.QWidget):
    """Browse held-out local segments independently of the acquisition dashboard."""

    def __init__(self, folder, signal_views, card):
        super().__init__()
        self.setObjectName("PageContent")
        self.model_root = Path(folder)
        self.ood_assets = self.model_root.parent / "ood"
        self.ood_source = False
        self.model_paths = {task: checkpoint(folder, task) for task in LABELS}
        self.root = None
        self.records = []
        self.matches = []
        self.groups = {}
        self.group = None
        self.current_row = None
        self.external_file = False
        self.path = self.data = self.constellation_window = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        summary, box = card()
        box.setContentsMargins(18, 11, 18, 11)
        metrics = W.QHBoxLayout()
        self.closed_metrics = []
        self.result, self.score, self.power, self.duration, self.truth = [
            caption("—", "StatValue") for _ in range(5)]
        for title, value in (("识别结果", self.result), ("概率", self.score),
                             ("平均功率", self.power), ("片段时长", self.duration),
                             ("真实标签", self.truth)):
            cell = W.QWidget()
            cell.setObjectName("Row")
            column = W.QVBoxLayout(cell)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(3)
            heading=caption(title, "StatLabel")
            if value is self.score:self.score_heading=heading
            column.addWidget(heading)
            column.addWidget(value)
            metrics.addWidget(cell, 1)
            if value in (self.power, self.duration):
                self.closed_metrics.append(cell)
        box.addLayout(metrics)
        self.summary = summary

        controls, box = card()
        line = W.QHBoxLayout()
        line.setSpacing(9)
        self.task = combo("识别任务")
        self.task.addItem("调制识别", "modulation")
        self.task.addItem("辐射源识别", "emitter")
        self.task.addItem("调制开集识别", "modulation_open")
        self.task.addItem("辐射源开集识别", "emitter_open")
        self.model_button = W.QPushButton("模型")
        self.model_button.setAccessibleName("选择模型")
        self.model_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.model_button.clicked.connect(self.choose_model)
        self.local_button = W.QPushButton("本地切片")
        self.local_button.setObjectName("SlicePicker")
        self.local_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.local_button.clicked.connect(self.choose_slice)
        self.index = number_box()
        self.index.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.prev = IconButton("prev", "上一段", self.index.stepDown)
        self.next = IconButton("next", "下一段", self.index.stepUp)
        self.count = caption("")
        self.run = W.QPushButton("推理")
        self.run.setObjectName("Primary")
        self.run.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.run.clicked.connect(self.classify)
        self.index.setMinimumWidth(156)
        self.count.setMinimumWidth(78)
        left = W.QHBoxLayout()
        left.addWidget(self.task)
        left.addWidget(self.local_button)
        self.ood_button = W.QPushButton("未知类")
        self.ood_button.setObjectName("SlicePicker")
        self.ood_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.ood_button.clicked.connect(self.choose_ood)
        self.ood_button.hide()
        left.addWidget(self.ood_button)
        left.addStretch()
        line.addLayout(left, 1)
        for control in (self.prev, self.index, self.next, self.count):
            line.addWidget(control)
        right = W.QHBoxLayout()
        right.addStretch()
        right.addWidget(self.model_button)
        right.addWidget(self.run)
        line.addLayout(right, 1)
        box.addLayout(line)
        self.detail = caption("")
        self.detail.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.detail.setWordWrap(True)
        box.addWidget(self.detail)
        layout.addWidget(controls)
        layout.addWidget(summary)

        self.index.lineEdit().setAcceptDrops(False)
        self.signal_views = signal_views
        signal_views.setMinimumHeight(284)
        signal_views.setMaximumHeight(392)
        layout.addWidget(signal_views, 3)

        scores, box = card("各类别概率")
        box.setContentsMargins(18, 12, 18, 12)
        box.itemAt(0).widget().setFixedHeight(24)
        grid = W.QGridLayout()
        self.score_grid=grid
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(5)
        self.rows = []
        for i in range(max(map(len, LABELS.values()))):
            name = caption("", "ClassName")
            name.setSizePolicy(W.QSizePolicy.Policy.Preferred, W.QSizePolicy.Policy.Expanding)
            bar = W.QProgressBar()
            bar.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
            bar.setRange(0, 10000)
            bar.setTextVisible(False)
            score = caption("")
            name.setMinimumWidth(78)
            score.setTextFormat(QtCore.Qt.TextFormat.PlainText)
            score.setMinimumWidth(86)
            col = (i % 2) * 4
            grid.addWidget(name, i//2, col)
            grid.addWidget(bar, i//2, col+1)
            grid.addWidget(score, i//2, col+2)
            self.rows.append((name, bar, score))
        grid.setColumnMinimumWidth(3, 14)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(5, 1)
        box.addLayout(grid, 1)
        self.confidence_panel = scores
        self.bottom = W.QHBoxLayout()
        self.bottom.setSpacing(13)
        self.bottom.addWidget(scores,1)
        self.distribution_panel, hist_box = card("置信度分布")
        hist_box.setContentsMargins(14,12,14,12)
        hist_box.setSpacing(4)
        self.histogram=ScorePanel()
        hist_box.addWidget(self.histogram,1)
        self.bottom.addWidget(self.distribution_panel,1)
        self.distribution_panel.hide()
        layout.addLayout(self.bottom,2)
        self.index.valueChanged.connect(self.preview)
        self.task.currentIndexChanged.connect(self.task_changed)
        self.set_range(0)

    def base_task(self):
        return self.task.currentData().removesuffix("_open")

    def is_open(self):
        return self.task.currentData().endswith("_open")

    def _update_decision(self, winner, score, distribution):
        # Keep about 95% of known validation samples. Compare before rounding.
        threshold = float(np.quantile(distribution, .05))
        self.result.setText("已知类" if score>=threshold else "未知类")
        self.result.setToolTip("已知类最高概率 · "+winner)
        value=self.histogram.draw(distribution, score, threshold)
        self.score.setText(value)
        self.score.setToolTip(self.histogram.plot.toolTip())

    def choose_ood(self):
        root=self.root or DEFAULT_ROOT
        task=self.base_task()
        folder=ood_folder(root,task)
        try:
            groups=ood_groups(root,task)
            if not groups:
                raise ValueError("未找到当前任务的未知类切片")
            filename,_=W.QFileDialog.getOpenFileName(self,"未知类",
                                                     str(folder),"未知类切片 (*.npy)")
            if not filename:return
            path=Path(filename).resolve()
            label=path.parent.name
            number=int(path.stem) if path.stem.isdecimal() and len(path.stem)<=9 else 0
            if (path.parent.parent!=folder.resolve() or label not in groups or
                not 1<=number<=len(groups[label]) or path.name!=f"{number}.npy"):
                raise ValueError("请选择当前任务的 未知类切片")
        except Exception as exc:
            self.set_range(0)
            self.message(str(exc))
            return
        self.root=root
        self.external_file=False
        self.ood_source=True
        self.groups = recognition_groups(self.records, task)
        self.matches = []
        self.ood_rows=groups[label]
        self.group=label
        self.set_range(len(self.ood_rows),number)
        self.preview()

    def open_default_library(self, root):
        if self.root is None and not self.external_file:
            self.load_library(root)

    def load_library(self, root):
        self.external_file = False
        self.root = Path(root)
        try:
            self.records = browser_records(self.root)
        except (OSError, ValueError, KeyError, TypeError):
            self.records = []
        self.task_changed()

    def choose_slice(self):
        root = self.root or DEFAULT_ROOT
        task = self.base_task()
        folder = recognition_folder(root, task)
        if not folder.is_dir():
            directory = W.QFileDialog.getExistingDirectory(self, "选择切片库", str(root))
            if not directory:
                return
            root = Path(directory)
            folder = recognition_folder(root, task)
            self.load_library(root)
            if not folder.is_dir():
                self.message("未找到识别切片目录")
                return
        filename, _ = W.QFileDialog.getOpenFileName(
            self, self.task.currentText() + " · " + self.local_button.text(), str(folder), "测试切片 (*.npy)")
        if not filename:
            return
        if self.external_file or not self.records:
            self.load_library(root)
        path = Path(filename).resolve()
        label = path.parent.name
        number = int(path.stem) if path.stem.isdecimal() and len(path.stem) <= 9 else 0
        if (path.parent.parent != folder.resolve() or label not in self.groups
                or path.name != f"{number}.npy" or not path.is_file()
                or not 1 <= number <= sum(r["count"] for r in self.groups[label])):
            self.set_range(0)
            self.message("请选择当前任务文件夹中的测试切片")
            return
        self.select_group(label, number)

    def choose_model(self):
        task = self.base_task()
        directory = checkpoint(self.model_root, task).parent
        filename, _ = W.QFileDialog.getOpenFileName(
            self, self.task.currentText() + " · 选择模型", str(directory), "ResNet18 模型 (*.npz)")
        if not filename:
            return
        path = Path(filename).resolve()
        try:
            if not path.is_file():
                raise ValueError("文件不存在")
            load_model(path, task)
            if self.is_open():reference(path,task,self.ood_assets)
        except Exception as exc:
            self.message(f"请选择兼容的{self.task.currentText()}模型（{exc}）")
            return
        self.model_paths[task] = path
        self.clear_result()

    def task_changed(self):
        self.ood_source = False
        opened=self.is_open()
        for cell in self.closed_metrics:
            cell.setVisible(not opened)
        self.score_heading.setText("置信度" if opened else "概率")
        self.score_grid.setHorizontalSpacing(7 if opened else 16)
        self.local_button.setText("已知类" if opened else "本地切片")
        self.ood_button.setVisible(opened)
        self.distribution_panel.setVisible(opened)
        for name,bar,score in self.rows:
            name.setMinimumWidth(55 if opened else 78)
            score.setMinimumWidth(66 if opened else 86)
        if self.external_file:
            self.clear_result()
            return
        # Keep the test index available for both modes, but wait for an explicit
        # source choice before loading an open-set example.
        self.groups = recognition_groups(self.records, self.base_task())
        self.ood_rows = []
        if opened:
            self.group, self.matches = None, []
            self.set_range(0)
            return
        if self.groups:
            self.select_group(next(iter(self.groups)))
        else:
            self.group, self.matches = None, []
            self.set_range(0)
            self.message("没有匹配的测试切片" if self.records else "请选择有效的本地切片目录")

    def select_group(self, label, number=1):
        self.ood_source = False
        self.ood_rows = []
        self.group = label
        self.matches = self.groups[label]
        self.set_range(sum(row["count"] for row in self.matches), number)
        self.preview()

    def set_range(self, count, number=1):
        self.path = None
        self.clear_preview()
        with QtCore.QSignalBlocker(self.index):
            self.index.setRange(1, max(1, count))
            self.index.setValue(number)
        self.index.setSpecialValueText("" if count else "—")
        self.index.setEnabled(count > 1)
        self.count.setText(f"/ {count:,}")
        self.prev.setEnabled(False)
        self.next.setEnabled(False)

    def clear_preview(self):
        self.current_row = self.data = self.constellation_window = None
        self.message("")
        self.clear_result()

    def message(self, text):
        self.detail.setText(text)
        self.detail.setVisible(bool(text))

    def clear_result(self):
        self.histogram.clear()
        self.result.setToolTip("")
        self.score.setToolTip("")
        for value in (self.result, self.score, self.power, self.duration, self.truth):
            value.setText("—")
        self.signal_views.clear()
        self.run.setEnabled(self.data is not None)
        if self.data is not None:
            self.message("")
        labels = LABELS[self.base_task()]
        for i, (name, bar, score) in enumerate(self.rows):
            for widget in (name, bar, score):
                widget.setVisible(i < len(labels))
                widget.setToolTip("")
            name.setText(labels[i] if i < len(labels) else "")
            score.setText("—")
            bar.setValue(0)

    def load(self, path, number=None):
        """Compatibility for the explicit --infer-npy command line option."""
        self.external_file = True
        self.ood_source = False
        self.set_range(0)
        self.matches, self.groups, self.group = [], {}, None
        try:
            check_file_source(path)
            n = len(blocks(path))
            if number is None:
                number = (n+1)//2
            if not 1 <= number <= n:
                raise ValueError("片段序号越界")
        except Exception as exc:
            self.message(str(exc))
            return
        self.set_range(n, number)
        self.path = Path(path)
        self.preview()

    def preview(self):
        self.clear_preview()
        number = self.index.value()
        self.prev.setEnabled(number > 1)
        self.next.setEnabled(number < self.index.maximum())
        try:
            if self.ood_source:
                folder=ood_folder(self.root,self.base_task())
                self.path, self.data = read_ood(folder, self.group, self.ood_rows[number-1])
            elif self.external_file:
                self.data, self.constellation_window = read_window(self.path, number - 1)
            else:
                self.current_row, index = locate_segment(self.matches, number)
                recording = self.root / self.current_row["file"]
                folder = recognition_folder(self.root, self.base_task())
                self.path = folder / self.group / f"{number}.npy"
                # Keep the display window inside the source recording even at file boundaries.
                original, window = read_window(recording, index, start=self.current_row["start"])
                if folder.is_dir():
                    sample = np.load(self.path, allow_pickle=False)
                    if sample.shape != original.shape or not np.array_equal(sample, original):
                        raise ValueError("切片与原始记录不一致")
                    self.data = sample
                else:
                    self.path, self.data = recording, original
                self.constellation_window = window
        except Exception as exc:
            self.message(str(exc))
            return
        self.run.setEnabled(True)

    def classify(self):
        self.clear_result()
        if self.data is None:
            return
        task = self.base_task()
        try:
            mod = "BPSK"
            if task == "emitter" and self.external_file and not self.is_open():
                mod = predict(self.data, "modulation", self.model_paths["modulation"])[0][0]
            if self.is_open():
                distribution = reference(self.model_paths[task], task, self.ood_assets)
            ranking = predict(self.data, task, self.model_paths[task])
            if task == "modulation":
                mod = ranking[0][0]
            # Keep the same local plot on both pages, even on a misclassification.
            # Only the measured block above goes to the model.
            row = self.current_row
            display_task = segment_task(row["mod"], row["tx"]) if row else segment_task(mod)
            if self.ood_source:
                display_task=dict(local_segment=True,raw_ood=True)
            self.signal_views.update_data(self.data, None if self.ood_source else 400000, display_task,
                                          constellation_window=self.constellation_window)
        except Exception as exc:
            self.message(str(exc))
            return
        if self.is_open():
            if self.ood_source:
                self.truth.setText("未知类")
            elif self.current_row is not None:
                self.truth.setText("已知类")
            # Use the maximum softmax probability before display rounding.
            self._update_decision(ranking[0][0], ranking[0][1], distribution)
        else:
            if self.current_row is not None:
                self.truth.setText(self.current_row["tx" if task == "emitter" else "mod"])
            self.result.setText(ranking[0][0])
            self.score.setText(format_confidence(ranking[0][1]))
        # predict() already applied softmax. Map by label, never normalize again.
        probabilities = dict(ranking)
        for key, (name, bar, score) in zip(LABELS[task], self.rows):
            value = probabilities.get(key, 0.)
            bar.setValue(round(float(value)*10000))
            score.setText(format_confidence(value))
            for widget in (name, bar, score):
                widget.setToolTip(f"{key}  ·  P = {float(value):.10g}")
        if not self.is_open():
            power = np.mean(abs(self.data.astype(complex))**2)
            self.power.setText(f"{10*np.log10(power):.1f} dB" if power else "−∞ dB")
            self.duration.setText(f"{len(self.data)*1000/400000:.2f} ms")
        if task == "emitter" and mod != "BPSK":
            self.message("调制模型未判为 BPSK，闭集结果可能无效")
