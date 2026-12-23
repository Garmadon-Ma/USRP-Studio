from __future__ import annotations

from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time

import numpy as np
from . import qt_compat
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg

from .coordinator import Coordinator, QuickSimulation
from . import __version__
from .data_tools import export_iq
from .editors import CenteredCombo, ConditionChoice, RateInput, DistanceGainEditor
from .icons import IconButton, icon
from .segment_ui import SegmentBar, InferencePage, segment_task
from .recovery import recover_constellation
from .network import TxWorker, WorkerClient, WorkerServer
from .monitor import LiveMonitor
from .plan import Plan, PlanQueue, short_demo, FORMATS
from .radio import discover_devices, find_ni_driver
from .storage import atomic_json
from .theme import stylesheet, apply_palette
from .paths import app_folder, portable_path, runtime_path


def asset(name):
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))/"assets"/name


def label(text, name=None):
    result = W.QLabel(text)
    if name:
        result.setObjectName(name)
    return result


def button(text, slot=None, name=None):
    result = W.QPushButton(text)
    result.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    if slot:
        result.clicked.connect(slot)
    if name:
        result.setObjectName(name)
    return result


def card(title=None, subtitle=None):
    frame = W.QFrame()
    frame.setObjectName("Card")
    layout = W.QVBoxLayout(frame)
    layout.setContentsMargins(18, 15, 18, 15)
    layout.setSpacing(11)
    if title:
        caption=label(title,'CardTitle')
        caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(caption)
    if subtitle:
        frame.setToolTip(subtitle)
    return frame, layout


def spin(value, minimum, maximum, suffix="", decimals=0):
    widget = W.QDoubleSpinBox() if decimals else W.QSpinBox()
    if decimals:
        widget.setDecimals(decimals)
    widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    widget.setSuffix(suffix)
    widget.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
    return widget


def row(*widgets):
    result = W.QWidget()
    result.setObjectName('Row')
    layout = W.QHBoxLayout(result)
    layout.setContentsMargins(0,0,0,0)
    layout.setSpacing(10)
    for widget in widgets:
        layout.addWidget(widget)
    return result


def form(layout):
    result = W.QFormLayout()
    result.setHorizontalSpacing(20)
    result.setVerticalSpacing(13)
    result.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
    layout.addLayout(result)
    return result


class DeviceMessage(W.QLabel):
    def sizeHint(self):
        hint=super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(self.text())+10)
        hint.setHeight(self.heightForWidth(hint.width()))
        return hint


class DeviceFeedback(W.QWidget):
    """An explicitly opened result. Background checks may refresh it but never reopen it."""
    def __init__(self, title):
        super().__init__()
        self.setObjectName('Row')
        layout=W.QHBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(7)
        self.message=DeviceMessage()
        self.message.setObjectName('Muted')
        self.message.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.mark=label('')
        self.mark.setFixedSize(18,18)
        self.dismiss=IconButton('close','关闭'+title,self.hide)
        self.dismiss.setFixedSize(28,28)
        self.dismiss.setIconSize(QtCore.QSize(17,17))
        layout.addWidget(self.message)
        layout.addWidget(self.mark)
        layout.addStretch(1)
        layout.addWidget(self.dismiss)
        self.hide()

    def begin(self,text):
        self.update_result(text,None)
        self.show()

    def update_result(self,text,ok):
        self.message.setText(text)
        self.mark.setVisible(ok is not None)
        if ok is not None:
            name='成功' if ok else '失败'
            self.mark.setToolTip(name)
            self.mark.setAccessibleName(name)
            self.mark.setPixmap(icon('success' if ok else 'failure').pixmap(18,18))


class ActivityLog(W.QTextEdit):
    def __init__(self):
        super().__init__()
        self.setObjectName('ActivityLog')
        self.setReadOnly(True)
        self.setPlaceholderText('暂无活动')
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(2)
        self.document().setMaximumBlockCount(1000)

        self.entry_format=QtGui.QTextBlockFormat()
        self.entry_format.setLeftMargin(62)
        self.entry_format.setTextIndent(-62)
        self.entry_format.setBottomMargin(7)
        self.entry_format.setLineHeight(135,QtGui.QTextBlockFormat.LineHeightTypes.ProportionalHeight.value)
        tab=QtGui.QTextOption.Tab()
        tab.position=62
        self.entry_format.setTabPositions([tab])
        self.time_format=QtGui.QTextCharFormat()
        self.time_format.setFontFamilies(['Segoe UI'])
        self.time_format.setForeground(QtGui.QColor('#8e8e96'))
        self.message_format=QtGui.QTextCharFormat()
        self.message_format.setForeground(QtGui.QColor('#d5d5d9'))

    def append_entry(self, stamp, message):
        scroll=self.verticalScrollBar()
        previous=scroll.value()
        follow=previous>=scroll.maximum()-2
        cursor=QtGui.QTextCursor(self.document())
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        if cursor.document().isEmpty():
            cursor.setBlockFormat(self.entry_format)
        else:
            cursor.insertBlock(self.entry_format)
        cursor.insertText(stamp+'\t',self.time_format)
        cursor.insertText(message.replace('\n','\u2028'),self.message_format)
        scroll.setValue(scroll.maximum() if follow else previous)


class Bridge(QtCore.QObject):
    event = QtCore.Signal(object)
    result = QtCore.Signal(object)


class CompactYAxis(pg.AxisItem):
    # Move the title next to the rendered ticks without resizing the plot area.
    def generateDrawSpecs(self, painter):
        specs=super().generateDrawSpecs(painter)
        if specs and self.label is not None:
            left=min((rect.left() for rect,_,_ in specs[2]),default=self.width()-8)
            self.label.setX(max(-5, left-self.label.boundingRect().height()-1))
        return specs


class SignalViews(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName('SignalViews')
        outer = W.QHBoxLayout(self)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(13)
        tick_font = QtGui.QFont("Segoe UI", 9)
        metrics = QtGui.QFontMetrics(tick_font)
        # Reserve space for small raw I/Q amplitudes before the first frame.
        tick_width = max(metrics.horizontalAdvance(s) for s in ("-0.00000", "-2.5e-05")) + 2
        self.plots = []
        self.last_recovery=None
        titles = ('时域波形','星座图','基带频谱')
        for title in titles:
            frame, box = card()
            box.setContentsMargins(13,12,13,9)
            box.setSpacing(5)
            caption=label(title,'CardTitle');caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            caption.ensurePolished()
            caption.setMinimumWidth(max(map(caption.fontMetrics().horizontalAdvance, titles)))
            caption.setFixedHeight(40)
            box.addWidget(caption)
            if title == '星座图':
                self.constellation_title = caption
            plot = pg.PlotWidget(background="#222222",axisItems={"left":CompactYAxis("left")})
            plot.setStyleSheet('QGraphicsView {background:#222222;border:0;padding:0;}')
            plot.getPlotItem().layout.setContentsMargins(3,3,8,12)
            plot.setMinimumHeight(160)
            plot.showGrid(x=True,y=True,alpha=.09)
            plot.setMenuEnabled(False)
            plot.hideButtons()
            plot.setMouseEnabled(x=False,y=False)
            plot.enableAutoRange(x=True,y=True)
            for side in ("left", "bottom"):
                axis = plot.getAxis(side)
                axis.setPen(pg.mkPen("#404040"))
                axis.setTextPen("#a3a3a3")
                axis.setStyle(tickFont=tick_font)
                axis.enableAutoSIPrefix(False)
            plot.getAxis("left").setStyle(autoExpandTextSpace=False, tickTextWidth=tick_width)
            box.addWidget(plot,1)
            self.plots.append(plot)
            outer.addWidget(frame, 1)
        self.i_curve = self.plots[0].plot(pen=pg.mkPen("#c3bacf",width=1.5))
        self.q_curve = self.plots[0].plot(pen=pg.mkPen("#9274bd",width=1.3))
        self.plots[0].setLabel("bottom", "采样点")
        self.plots[0].setLabel("left", "幅度")
        self.scatter = pg.ScatterPlotItem(size=5,pen=None,brush=pg.mkBrush(184,159,219,195))
        self.plots[1].addItem(self.scatter)
        self.plots[1].setAspectLocked(True)
        self.plots[1].setLabel("bottom","I")
        self.plots[1].setLabel("left","Q")
        self.spectrum = self.plots[2].plot(pen=pg.mkPen("#a18ab7",width=1.4),
                                         brush=pg.mkBrush(158,132,188,34))
        self.plots[2].setLabel("bottom", "频率", units="kHz")
        self.spectrum_unit = "dBFS"
        self.plots[2].setLabel("left", self.spectrum_unit)
        # Reserve identical space for all three vertical labels, including CJK fonts.
        axes = [plot.getAxis("left") for plot in self.plots]
        shared_width = max(axis.minimumWidth() for axis in axes)
        for axis in axes:
            axis.setWidth(shared_width)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Put indivisible pixels at the edges instead of widening one panel.
        layout = self.layout()
        spare = (self.width() - 2 * layout.spacing()) % 3
        layout.setContentsMargins(spare // 2, 0, spare - spare // 2, 0)

    def clear_constellation(self):
        self.last_recovery=None
        self.constellation_title.setText('星座图')
        self.scatter.setData([], [])

    def clear(self):
        self.clear_constellation()
        for curve in (self.i_curve, self.q_curve, self.spectrum):
            curve.setData([], [])

    def update_data(self, data, rate, task, *, constellation_window=None):
        frame = np.asarray(data)[-32768:]
        data = frame[-8192:]
        if len(data) < 8:
            self.clear()
            return
        detail = data if task.get("local_segment") else data[:min(400,len(data))]
        self.i_curve.setData(detail.real)
        self.q_curve.setData(detail.imag)
        if task.get("raw_ood"):
            self.last_recovery=None
            self.scatter.setData(detail.real,detail.imag)
        elif task.get("modulation"):
            self.update_constellation(frame, rate, task, constellation_window)
        else:
            self.clear_constellation()
        recovered = constellation_window is not None and not task.get("simulation_segment")
        unit = "dB" if recovered or not rate else "dBFS"
        if getattr(self,'normalized_frequency',False)!=(not rate):
            self.normalized_frequency=not rate
            self.plots[2].setLabel("bottom","归一化频率" if not rate else "频率",units=None if not rate else "kHz")
        if unit != self.spectrum_unit:
            self.plots[2].setLabel("left", unit)
            self.spectrum_unit = unit
        n = min(len(data),4096)
        window = np.hanning(n)
        spectrum = np.fft.fftshift(np.fft.fft(data[:n]*window))/max(window.sum(),1)
        freq = np.fft.fftshift(np.fft.fftfreq(n)) * (rate/1000 if rate else 1)
        power=20*np.log10(np.maximum(abs(spectrum),1e-7))
        self.spectrum.setData(freq,power,fillLevel=float(power.min()))
        for plot in self.plots:
            plot.enableAutoRange(x=True,y=True)

    def update_constellation(self, frame, rate, task, constellation_window):
        if task.get("simulation_segment") and constellation_window is not None:
            frame = constellation_window.samples
        elif constellation_window is not None:
            self.last_recovery = None
            symbols = constellation_window.display_symbols(task["modulation"], task.get("tx"))
            self.scatter.setData(symbols.real, symbols.imag)
            return
        if task.get("simulation_segment"):
            result = recover_constellation(frame, rate, task, single_preview=True)
        else:
            result = recover_constellation(frame, rate, task)
        self.last_recovery = result
        if result.locked:
            symbols = result.symbols[-2048:]
            self.scatter.setData(symbols.real, symbols.imag)
        else:
            self.scatter.setData([], [])


class RemoveTaskDelegate(W.QStyledItemDelegate):
    """Paint the row action only for visible cells, even for large imported plans."""
    def __init__(self, parent):
        super().__init__(parent)
        self.close_icon = icon("close")

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        rect = option.rect
        if (option.state & W.QStyle.StateFlag.State_MouseOver
                and option.state & W.QStyle.StateFlag.State_Enabled):
            painter.save()
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor('#4a3238'))
            painter.drawRoundedRect(rect.adjusted(5, 3, -5, -3), 6, 6)
            painter.restore()
        mode = (QtGui.QIcon.Mode.Normal if option.state & W.QStyle.StateFlag.State_Enabled
                else QtGui.QIcon.Mode.Disabled)
        self.close_icon.paint(painter, QtCore.QRect(rect.center().x()-9, rect.center().y()-9, 18, 18),
                              QtCore.Qt.AlignmentFlag.AlignCenter, mode)


class MainWindow(W.QMainWindow):
    REMOVE_COLUMN = 8
    MODE_NAMES = {'single': '添加任务', 'scan': '导入任务'}

    def __init__(self):
        super().__init__()
        pg.setConfigOptions(antialias=True,foreground='#aaaaaa')
        self.setWindowTitle("USRP Studio")
        self.setWindowIcon(QtGui.QIcon(str(asset("logo.svg"))))
        self.resize(1480,970)
        self.setMinimumSize(1080,700)
        application=W.QApplication.instance()
        ui_font=QtGui.QFont('Microsoft YaHei UI',10)
        ui_font.setHintingPreference(QtGui.QFont.HintingPreference.PreferNoHinting)
        application.setFont(ui_font)
        apply_palette(application)
        application.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Dark)
        self.setStyleSheet(stylesheet())
        self.plan = Plan(name=self.MODE_NAMES['single'],rates=[400000],modulations=['QPSK'],distances=[1],repetitions=1)
        self._acquisition_mode='single'
        self.controller = None
        self.simulation = None
        self.monitor = None
        self.server = None
        self.local_run_server = None
        self.closing = False
        self.busy = False
        self.export_notice = None
        self.pending_plan = False
        self.completed_count = 0
        self.result_rows = []
        self.simulation_count = 0
        self.last_data = None
        self.receive_frame_count = 0
        self.last_receive_update = None
        self.receive_frame_label = None
        self.receive_live = False
        self.last_rate = 20000
        self.last_task = self.plan.tasks()[0]
        self.latest_output = None
        self.preview_slot = threading.BoundedSemaphore(1)
        self.bridge = Bridge(self)
        self.bridge.event.connect(self.handle_posted_event)
        self.bridge.result.connect(self.handle_job)
        self._build()
        self._load_profile()
        for panel in self.exports.values():
            panel['directory'].setText(str(Path(self.output_dir.text())/'exports'))
        self._default_settle = self.settle.value()
        self._profile_gains = self.plan.gains.copy()
        self._queues = {'single': None, 'scan': None}
        self._import_index = 0
        self._populate_plan()
        self.plan = None
        self.refresh_plan()
        self.reset_signal_views()
        self.started_at = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_clock)
        self.timer.start(1000)
        self._probe_pending=False
        self._left_result=None
        self._ip_revision=0
        self._probe_revision=0
        self._remote_checked=False
        self._probe_timer=QtCore.QTimer(self)
        self._probe_timer.setSingleShot(True)
        self._probe_timer.timeout.connect(self._probe_devices)
        for widget in (self.backend,self.topology):
            widget.currentIndexChanged.connect(self._device_settings_changed)
        for widget in (self.rx_device,self.tx_device,self.tx_host,self.token,self.dll_path):
            widget.textChanged.connect(self._device_settings_changed)
        self.tx_port.valueChanged.connect(self._device_settings_changed)
        self._device_settings_changed()

    def _build(self):
        shell=W.QWidget();self.setCentralWidget(shell)
        shell_box=W.QHBoxLayout(shell);shell_box.setContentsMargins(0,0,0,0);shell_box.setSpacing(0)
        sidebar=W.QFrame();sidebar.setObjectName('Sidebar');sidebar.setFixedWidth(68)
        side=W.QVBoxLayout(sidebar);side.setContentsMargins(12,22,12,20);side.setSpacing(12)
        logo=label('');logo.setPixmap(QtGui.QIcon(str(asset('logo.svg'))).pixmap(32,32))
        side.addWidget(logo,0,QtCore.Qt.AlignmentFlag.AlignHCenter);side.addSpacing(22)
        self.navigation=[];self.navigation_group=W.QButtonGroup(self);self.navigation_group.setExclusive(True)
        shell_box.addWidget(sidebar)
        workspace=W.QWidget();workspace.setObjectName('Workspace');shell_box.addWidget(workspace,1)
        main=W.QVBoxLayout(workspace);main.setContentsMargins(28,20,28,22);main.setSpacing(18)
        header=W.QGridLayout();header.setColumnStretch(1,1)
        left=W.QWidget();left.setObjectName('Row');left.setFixedWidth(90);header.addWidget(left,0,0)
        self.page_title=label('','Title');self.page_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        header.addWidget(self.page_title,0,1)
        self.header_state=label('未检测','Pill');self.header_state.setFixedWidth(90)
        self.header_state.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);header.addWidget(self.header_state,0,2)
        main.addLayout(header)
        self.pages=W.QStackedWidget();self.pages.setObjectName('Pages');self.pages.setFrameShape(W.QFrame.Shape.NoFrame)
        main.addWidget(self.pages,1)
        def add_page(icon, title, content):
            index = self.pages.addWidget(self.scroll_page(content))
            nav = IconButton(icon, title, lambda checked=False: self.switch_page(index))
            nav.setObjectName('Nav')
            nav.setFixedSize(42, 42)
            nav.setCheckable(True)
            self.navigation_group.addButton(nav)
            side.addWidget(nav)
            self.navigation.append(nav)
            return index

        self.settings_index = add_page('settings', '设置', self._plan_page())
        self.devices_index = add_page('plug', '设备', self._devices_page())
        self.dashboard_index = add_page('dashboard', '采集', self._dashboard())
        self.data_index = add_page('folder', '数据', self._data_page())
        self.inference_page = InferencePage(asset("models"), SignalViews(), card)
        self.inference_index = add_page('recognition', '识别', self.inference_page)
        side.addStretch()
        for field in self.findChildren(W.QLineEdit):
            if not isinstance(field.parentWidget(),W.QAbstractSpinBox):
                field.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.switch_page(self.dashboard_index)

    def set_configuration_enabled(self, enabled):
        self.simulation_button.setEnabled(enabled or self.simulation is not None)
        self._probe_revision+=1
        self.header_state.setToolTip('')
        if enabled and self.backend.currentData()=='ni':self._probe_timer.start(800)
        else:self._probe_timer.stop()
        self.pages.widget(self.settings_index).setEnabled(enabled)
        self.pages.widget(self.devices_index).setEnabled(enabled)

    def switch_page(self,index):
        if index == self.inference_index:
            self.inference_page.open_default_library(self.segments.root)
        self.pages.setCurrentIndex(index);self.navigation[index].setChecked(True)
        self.page_title.setText('信号识别' if index == self.inference_index else self.navigation[index].accessibleName())

    def _dashboard(self):
        page=W.QWidget();page.setObjectName('PageContent')
        layout=W.QVBoxLayout(page);layout.setContentsMargins(0,0,0,0);layout.setSpacing(14)
        stats_frame,stats_box=card();stats_box.setContentsMargins(18,11,18,11)
        stats=W.QHBoxLayout();self.stat_values=[]
        for title,value in [('任务','1'),('调制','1'),('时长','20 秒'),('采样率','400k')]:
            frame=W.QWidget();frame.setObjectName('Row');box=W.QVBoxLayout(frame)
            box.setContentsMargins(0,0,0,0);box.setSpacing(3)
            caption=label(title,'StatLabel');caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            number=label(value,'StatValue');number.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            box.addWidget(caption);box.addWidget(number);self.stat_values.append(number);stats.addWidget(frame,1)
        stats_box.addLayout(stats);layout.addWidget(stats_frame)
        active,box=card();top=W.QHBoxLayout();current=W.QVBoxLayout();current.setSpacing(4)
        self.current_title=label('待采集','TaskTitle');self.current_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);current.addWidget(self.current_title)
        self.current_detail=label('','Muted');self.current_detail.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);current.addWidget(self.current_detail)
        top.addLayout(current,1)
        self.monitor_button=IconButton('eye','预览接收',self.toggle_monitor)
        self.start_button=IconButton('play','开始采集',self.start_plan);self.start_button.setProperty('primary',True)
        self.pause_button=IconButton('pause','暂停',self.pause_resume);self.pause_button.setEnabled(False)
        self.stop_button=IconButton('stop','停止',self.stop_plan);self.stop_button.setEnabled(False)
        for control in (self.monitor_button,self.start_button,self.pause_button,self.stop_button):top.addWidget(control)
        box.addLayout(top);self.stage_labels=[]
        bottom=W.QHBoxLayout();self.total_progress=W.QProgressBar();self.total_progress.setRange(0,1000)
        self.total_progress.setTextVisible(False);bottom.addWidget(self.total_progress,1)
        self.progress_text=label('0 / 1','Muted');bottom.addWidget(self.progress_text)
        self.elapsed=label('00:00','Muted');bottom.addWidget(self.elapsed);box.addLayout(bottom);layout.addWidget(active)
        self.preview_source=label('等待接收','Muted');self.preview_source.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        source = W.QHBoxLayout()
        self.local_button = button("本地切片", None, "Segment")
        self.local_button.setCheckable(True)
        self.local_button.toggled.connect(self.local_mode)
        self.segments = SegmentBar()
        self.segments.hide()
        self.segments.selected.connect(self.show_segment)
        self.segments.error.connect(self.segment_error)
        self.local_button.setFixedHeight(38)
        source.addWidget(self.local_button)
        source.addWidget(self.segments, 1)
        self.simulation_button = button("模拟采集", self.toggle_simulation, "Segment")
        self.simulation_button.setFixedHeight(38)
        self.simulation_button.setToolTip("按任务表顺序模拟采集，空队列使用当前设置")
        source.addWidget(self.simulation_button)
        source.addWidget(self.preview_source, 1)
        layout.addLayout(source)
        self.signal_views=SignalViews()
        self.signal_views.setMinimumHeight(284)
        self.signal_views.setMaximumHeight(392)
        layout.addWidget(self.signal_views, 3)
        queue_frame,queue_box=card();queue_top=W.QHBoxLayout()
        caption=label('任务','CardTitle');caption.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter);queue_top.addWidget(caption,1)
        self.queue_caption=label('','Muted');queue_top.addWidget(self.queue_caption);queue_box.addLayout(queue_top)
        self.task_table=W.QTableWidget(0,self.REMOVE_COLUMN+1)
        self.task_table.setHorizontalHeaderLabels(['任务','调制','采样率','距离','次数','时长','状态','进度',''])
        self.settings_table.setModel(self.task_table.model())
        for view in (self.task_table,self.settings_table):
            view.setObjectName('TaskTable')
            view.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
            view.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
            view.setAlternatingRowColors(True);view.verticalHeader().hide()
            view.verticalHeader().setDefaultSectionSize(32)
            view.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.task_table.hideColumn(self.REMOVE_COLUMN)
        self.settings_table.horizontalHeader().setSectionResizeMode(self.REMOVE_COLUMN,W.QHeaderView.ResizeMode.Fixed)
        self.settings_table.setColumnWidth(self.REMOVE_COLUMN,42)
        self.settings_table.setItemDelegateForColumn(self.REMOVE_COLUMN,RemoveTaskDelegate(self.settings_table))
        self.settings_table.setMouseTracking(True)
        self.settings_table.clicked.connect(self._settings_task_clicked)
        self.task_table.setMinimumHeight(130);queue_box.addWidget(self.task_table,1)
        log_frame,log_box=card();head=W.QHBoxLayout()
        head.addWidget(label('活动日志','CardTitle'),1)
        self.output_button=IconButton('folder','打开数据目录',self.open_output)
        self.output_button.setFixedSize(28,28)
        head.addWidget(self.output_button)
        log_box.addLayout(head)
        self.log_view=ActivityLog()
        self.log_view.setMinimumHeight(130)
        log_box.addWidget(self.log_view,1)
        lower=W.QHBoxLayout();lower.setSpacing(14);lower.addWidget(queue_frame,3);lower.addWidget(log_frame,1)
        layout.addLayout(lower,2)
        return page

    def _plan_page(self):
        page=W.QWidget();page.setObjectName('PageContent');outer=W.QVBoxLayout(page)
        outer.setContentsMargins(0,0,8,0);outer.setSpacing(16)
        toolbar=W.QHBoxLayout();toolbar.setSpacing(9)
        self.acquisition_mode_group=W.QButtonGroup(self);self.acquisition_mode_group.setExclusive(True)
        self.single_mode_button=button(self.MODE_NAMES['single'],lambda:self.set_acquisition_mode('single'),'Segment')
        self.scan_mode_button=button(self.MODE_NAMES['scan'],lambda:self.set_acquisition_mode('scan'),'Segment')
        for control in (self.single_mode_button,self.scan_mode_button):
            control.setCheckable(True);self.acquisition_mode_group.addButton(control);toolbar.addWidget(control)
        toolbar.addStretch(1)
        self.import_button=button('选择文件',self.import_plan,'Primary')
        self.export_button=IconButton('export','导出任务',self.export_plan)
        self.clear_plan_button=IconButton('trash','清空任务',self.clear_plan)
        self.apply_button=button('加入队列',self.apply_plan,'Primary')
        for control in (self.export_button,self.clear_plan_button,self.import_button,self.apply_button):
            toolbar.addWidget(control)
        outer.addLayout(toolbar)
        grid=W.QGridLayout();grid.setSpacing(16);grid.setColumnStretch(0,1);grid.setColumnStretch(1,1)
        signal,box=card('信号');box.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop);fields=form(box)
        self.format_choice=ConditionChoice([(name,name) for name in FORMATS]);fields.addRow('调制',self.format_choice)
        self.rate_input=RateInput();fields.addRow('采样率',self.rate_input);box.addStretch();grid.addWidget(signal,0,0)
        capture,box=card('采集');box.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop);fields=form(box)
        self.repetitions=spin(1,1,10000,' 次');self.duration=spin(20,.01,3600,' 秒',2);self.settle=spin(1,0,60,' 秒',2)
        for title,control in [('重复次数',self.repetitions),('采集时长',self.duration),('稳定等待',self.settle)]:fields.addRow(title,control)
        grid.addWidget(capture,0,1)
        waveform,box=card('波形');box.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.carrier=spin(900,50,2200,' MHz',3);self.sps=spin(16,2,128);self.alpha=spin(.5,.01,1,'',2)
        self.filter_span=spin(4,2,32,' 符号');self.filter_span.setSingleStep(2);self.pn_order=spin(13,13,20)
        self.tx_peak=spin(.65,.05,.9,' FS',2)
        self._numbers=(self.repetitions,self.duration,self.settle,self.carrier,self.sps,self.alpha,
                       self.filter_span,self.pn_order,self.tx_peak)
        self._suffixes=[control.suffix() for control in self._numbers]
        wave_grid=W.QGridLayout();wave_grid.setSpacing(12);box.addLayout(wave_grid)
        for i,(title,control) in enumerate([('载频',self.carrier),('每符号点数',self.sps),('滚降系数',self.alpha),
                                           ('滤波跨度',self.filter_span),('PN 阶数',self.pn_order),('发射峰值',self.tx_peak)]):
            column=2*(i%2)
            wave_grid.addWidget(label(title),i//2,column)
            # An empty import hides the suffixes. Keep both value columns equally wide.
            control.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
            control.setMinimumWidth(90)
            wave_grid.addWidget(control,i//2,column+1)
            wave_grid.setColumnStretch(column+1,1)
        grid.addWidget(waveform,1,0)
        gains,box=card('距离与增益');box.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.distance_editor=DistanceGainEditor();box.addWidget(self.distance_editor);box.addStretch();grid.addWidget(gains,1,1)
        outer.addLayout(grid)
        queue,box=card('任务')
        self.settings_table=W.QTableView()
        self.settings_table.setMinimumHeight(140)
        box.addWidget(self.settings_table,1)
        self.plan_summary=label('','Muted');self.plan_summary.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self.plan_summary)
        outer.addWidget(queue,1)
        save,box=card();self.output_dir=W.QLineEdit(str(app_folder()/'captures'))
        box.addWidget(row(label('保存目录'),self.output_dir,IconButton('folder','保存目录',self.select_output)))
        outer.addWidget(save)
        return page

    def _devices_page(self):
        page=W.QWidget()
        page.setObjectName('PageContent')
        outer=W.QVBoxLayout(page)
        outer.setContentsMargins(0,0,0,0)
        columns=W.QHBoxLayout()
        columns.setSpacing(16)
        mode,box=card("运行环境")
        fields=form(box)
        fields.setVerticalSpacing(8)
        self.topology=CenteredCombo()
        self.topology.addItem("单电脑 · 双 USRP 自动收发","single_pc")
        self.topology.addItem("双电脑 · 局域网协同","two_pc")
        self._topology_value='single_pc'
        fields.addRow("连接方式",self.topology)
        self.backend=CenteredCombo()
        self.backend.addItem("simulation","simulation")
        self.backend.addItem("ni","ni")
        self.backend.setCurrentIndex(1)
        self.backend.hide()
        self.backend.currentIndexChanged.connect(self.mode_changed)
        self.dll_path=W.QLineEdit(find_ni_driver() or "")
        self.dll_path.setPlaceholderText("自动查找 System32\\niusrp2.dll，或选择64位驱动")
        fields.addRow("本机 NI 驱动",row(self.dll_path,button("选择DLL",self.select_dll)))
        discover_row=W.QHBoxLayout()
        self.find_button=button('查找本机 USRP',self.find_devices)
        self.ip_button=button('显示本机控制 IP',self.show_local_ips)
        for action in (self.find_button,self.ip_button):
            action.setFixedHeight(36)
            discover_row.addWidget(action)
        discover_row.addStretch()
        box.addLayout(discover_row)
        self.discovery_feedback=DeviceFeedback('查询结果')
        box.addWidget(self.discovery_feedback)
        columns.addWidget(mode,1,QtCore.Qt.AlignmentFlag.AlignTop)
        devices,box=card("收发设备")
        fields=form(box)
        fields.setVerticalSpacing(8)
        self.tx_host=W.QLineEdit("127.0.0.1")
        self.tx_port=spin(8765,1024,65535)
        self.token=W.QLineEdit(secrets.token_urlsafe(18))
        self.token.setEchoMode(W.QLineEdit.EchoMode.Password)
        reveal=button("显示",lambda:self.token.setEchoMode(W.QLineEdit.EchoMode.Normal if self.token.echoMode()==W.QLineEdit.EchoMode.Password else W.QLineEdit.EchoMode.Password))
        self.rx_device=W.QLineEdit("192.168.11.2")
        self.rx_antenna=CenteredCombo()
        self.rx_antenna.addItems(["RX2","RX1"])
        self.rx_antenna.setFixedWidth(84)
        self.rx_antenna.setToolTip("接收天线口")
        self.listen_host=W.QLineEdit("0.0.0.0")
        self.listen_port=spin(8765,1024,65535)
        self.tx_device=W.QLineEdit("192.168.10.2")
        self.tx_antenna=CenteredCombo()
        self.tx_antenna.addItems(["TX1","TX2"])
        self.tx_antenna.setFixedWidth(84)
        self.tx_antenna.setToolTip("发射天线口")
        fields.addRow("接收 USRP",row(self.rx_device,self.rx_antenna))
        fields.addRow("发射 USRP",row(self.tx_device,self.tx_antenna))
        actions=W.QHBoxLayout()
        self.check_button=button("检测连接",self.check_connection)
        self.check_button.setFixedHeight(36)
        actions.addWidget(self.check_button)
        actions.addStretch()
        actions.addWidget(IconButton('save','保存设备设置',self.save_profile))
        box.addLayout(actions)
        self.connection_feedback=DeviceFeedback('连接结果')
        self.connection_status=self.connection_feedback.message
        box.addWidget(self.connection_feedback)
        self.device_form=form(box)
        self.device_form.setVerticalSpacing(8)
        self.device_form.addRow("发射电脑控制 IP",self.tx_host)
        self.device_form.addRow("控制端口",self.tx_port)
        self.device_form.addRow("连接密钥",row(self.token,reveal))
        self.device_form.addRow("监听地址",self.listen_host)
        self.device_form.addRow("监听端口",self.listen_port)
        self.worker_button=button("启动发射工作端",self.toggle_worker,"Teal")
        self.copy_connection_button=button("复制连接信息",self.copy_connection)
        self.worker_actions=row(self.worker_button,self.copy_connection_button)
        box.addWidget(self.worker_actions)
        self.worker_state=label("工作端服务未启动", "Muted")
        self.worker_state.setWordWrap(True)
        box.addWidget(self.worker_state)
        columns.addWidget(devices,1,QtCore.Qt.AlignmentFlag.AlignTop)
        outer.addLayout(columns)
        outer.addStretch()
        self.topology.currentIndexChanged.connect(self.topology_changed)
        self.topology_changed()
        self.mode_changed()
        return page

    def _data_page(self):
        page=W.QWidget()
        page.setObjectName('PageContent')
        outer=W.QVBoxLayout(page)
        outer.setContentsMargins(0,0,0,0)
        outer.setSpacing(15)
        captures,box=card("本次运行的采集记录")
        self.result_table=W.QTableWidget(0,6)
        self.result_table.setHorizontalHeaderLabels(["任务","调制","基带速率","样本数","平均功率 dBFS","来源"])
        self.result_table.verticalHeader().hide()
        self.result_table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.result_table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.result_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.result_table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.result_table.cellClicked.connect(self.select_record)
        self.result_table.currentCellChanged.connect(self._record_changed)
        self.result_table.cellDoubleClicked.connect(self.open_result)
        box.addWidget(self.result_table,1)
        outer.addWidget(captures,1)
        tools=W.QHBoxLayout()
        tools.setSpacing(16)
        self.exports={}
        for kind in ('npy','csv'):
            frame,box=card(kind.upper()+' 导出')
            fields=W.QGridLayout()
            fields.setVerticalSpacing(13)
            fields.setHorizontalSpacing(10)
            fields.setColumnStretch(1,1)
            box.addLayout(fields)
            source=W.QLineEdit()
            source.setPlaceholderText('选择采集记录或本地 NPY')
            directory=W.QLineEdit()
            directory.setPlaceholderText('选择导出目录')
            precision=CenteredCombo()
            precision.addItem('原始精度',None)
            precision.addItem('单精度 · 32 位',32)
            precision.addItem('双精度 · 64 位',64)
            digits=CenteredCombo()
            digits.addItem('自动',None)
            for n in range(18):digits.addItem(f'{n} 位',n)
            for i,(title,control) in enumerate((('源文件',source),('导出地址',directory),
                                                ('数据精度',precision),('小数位数',digits))):
                fields.addWidget(label(title),i,0)
                fields.addWidget(control,i,1)
            for i,(key,title) in enumerate((('source','选择源文件'),('directory','选择导出目录'))):
                fields.addWidget(IconButton('folder',title,
                    lambda checked=False,k=kind,field=key:self.select_export_path(k,field)),i,2)
            action=button('导出 '+kind.upper(),lambda checked=False,k=kind:self.export_record(k),'Primary')
            box.addWidget(action)
            self.exports[kind]=dict(source=source,directory=directory,precision=precision,digits=digits,action=action)
            tools.addWidget(frame,1)
        outer.addLayout(tools)
        self.data_status=label("", "Muted")
        self.data_status.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.data_status.setWordWrap(True)
        outer.addWidget(self.data_status)
        return page

    @staticmethod
    def scroll_page(page):
        scroll=W.QScrollArea()
        scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        scroll.viewport().setObjectName('PageViewport')
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    @staticmethod
    def rate_text(rate):
        return f"{rate/1e6:g}M" if rate>=1e6 else f"{rate/1000:g}k"

    @staticmethod
    def _groups(plan):
        if plan is None:return []
        return plan.groups if isinstance(plan,PlanQueue) else [plan]

    def _editor_groups(self):
        # Keep the original grouping and resume hashes until an actual edit.
        if self._acquisition_mode == 'scan' and isinstance(self.plan, PlanQueue):
            shared = self.plan.combined_editor()
            if shared is not None:
                return [shared]
        return self._groups(self.plan)

    def _show_fields(self,mode,empty=False):
        self._acquisition_mode=mode
        importing=mode=='scan'
        self.single_mode_button.setChecked(not importing)
        self.scan_mode_button.setChecked(importing)
        self.import_button.setVisible(importing)
        self.apply_button.setText('应用修改' if importing else '加入队列')
        self.apply_button.setEnabled(not empty)
        self.apply_button.setVisible(not empty)
        self.import_button.setObjectName('Primary' if empty else '')
        self.import_button.style().unpolish(self.import_button)
        self.import_button.style().polish(self.import_button)
        for editor in (self.format_choice,self.rate_input,self.distance_editor):
            editor.setEnabled(not empty)
        for control,suffix in zip(self._numbers,self._suffixes):
            control.setEnabled(not empty)
            control.setSuffix('' if empty else suffix)
            if empty:control.clear()

    def _empty_import(self):
        self._show_fields('scan',True)
        self.format_choice.configure('scan',[])
        self.rate_input.configure('scan',[])
        self.distance_editor.configure('scan',[])

    def _populate_plan(self,p=None,mode=None):
        p=self.plan if p is None else p
        mode=mode or ('scan' if len(p.modulations)>1 or len(p.rates)>1 else 'single')
        self._show_fields(mode)
        self.format_choice.configure(mode,p.modulations)
        self.rate_input.configure(mode,p.rates)
        self.distance_editor.configure(mode,p.distances,p.gains)
        self._custom_plan_name=p.name
        values=(p.repetitions,p.duration,self._default_settle if p.settle_seconds is None else p.settle_seconds,
                p.carrier/1e6,p.sps,p.alpha,p.filter_span,p.pn_order,p.tx_peak)
        for control,value in zip(self._numbers,values):control.setValue(value)

    def _remember_manual(self):
        # Keep even an unfinished draft, including temporarily duplicated distances.
        rows=[{key:r[key].value() for key in ('distance','tx','rx')} for r in self.distance_editor.rows]
        self._manual_draft=(self.format_choice.values(),self.rate_input.single_spin.value(),
                            [c.value() for c in self._numbers],rows,self.distance_editor.calibration.copy())

    def _restore_manual(self):
        formats,rate,values,rows,gains=self._manual_draft
        self._show_fields('single')
        self._custom_plan_name=self.MODE_NAMES['single']
        self.format_choice.configure('single',formats)
        self.rate_input.configure('single',[round(rate*1000)])
        self.distance_editor.configure('single',[],gains)
        for r in rows:self.distance_editor.add_row(distance=r['distance'],gains=r)
        for control,value in zip(self._numbers,values):control.setValue(value)

    def set_acquisition_mode(self,mode):
        if self.is_running():return self.message('请先停止接收。')
        if mode==self._acquisition_mode:return
        if mode=='scan':
            self._remember_manual()
        elif self.plan is not None:
            try:self._commit_import()
            except ValueError as exc:
                self.scan_mode_button.setChecked(True)
                return self.message(str(exc))
        self._queues[self._acquisition_mode]=self.plan
        self.plan=self._queues[mode]
        if mode=='single':self._restore_manual()
        elif self.plan is None:self._empty_import()
        else:
            self._acquisition_mode='scan'
            self._populate_plan(self._editor_groups()[self._import_index],mode)
        self.refresh_plan()
        self.reset_signal_views()

    def read_plan(self):
        if self._acquisition_mode=='scan' and self.plan is None:raise ValueError('请先导入任务。')
        distances=self.distance_editor.values()
        gains=self.distance_editor.gains()
        draft=Plan(name=self._custom_plan_name,rates=self.rate_input.values(),
            modulations=self.format_choice.values(),distances=distances,
            repetitions=self.repetitions.value(),duration=self.duration.value(),carrier=self.carrier.value()*1e6,
            sps=self.sps.value(),alpha=self.alpha.value(),filter_span=self.filter_span.value(),
            pn_order=self.pn_order.value(),tx_peak=self.tx_peak.value(),settle_seconds=self.settle.value(),
            gains={f'{d:g}':gains[f'{d:g}'] for d in distances}).validate()
        if self._acquisition_mode=='scan':
            return draft.retain_overrides(self._editor_groups()[self._import_index])
        return draft

    def _commit_import(self):
        if self._acquisition_mode!='scan' or self.plan is None:return
        groups=list(self._editor_groups())
        edited=self.read_plan()
        original=groups[self._import_index]
        if original.settle_seconds is None and edited.settle_seconds==self._default_settle:
            edited.settle_seconds=None
        # Preserve a legacy file's exact serialized values (and resume hash) until edited.
        visible_gains = {f'{d:g}': original.gains[f'{d:g}'] for d in original.distances}
        if edited == replace(original, gains=visible_gains):
            return
        groups[self._import_index]=edited
        self.plan=PlanQueue(groups).validate() if len(groups)>1 else groups[0]
        if len(groups)>1 and len(self._editor_groups())==1:
            self._import_index=0
            self._populate_plan(self._editor_groups()[0],'scan')

    def apply_plan(self):
        if self.is_running():return self.message("请先停止当前采集。")
        try:
            if self._acquisition_mode=='single':
                group=self.read_plan()
                self.plan=PlanQueue([*self._groups(self.plan),group]).validate() if self.plan else group
            else:self._commit_import()
            self.refresh_plan()
            if self._acquisition_mode=='single':self.settings_table.scrollToBottom()
            self.reset_signal_views()
        except Exception as exc:self.message(str(exc))

    def _load_import(self,plan):
        plan.validate()
        for group in self._groups(plan):
            # Refuse values that would silently change when displayed in a spin box.
            numbers=[('采集时长',group.duration,.01,2),('载频',group.carrier/1e6,50,3),
                     ('滚降系数',group.alpha,.01,2),('发射峰值',group.tx_peak,.05,2),
                     ('稳定等待',group.settle_seconds or 0,0,2)]
            for distance in group.distances:
                gain=group.gains[f'{distance:g}']
                numbers.extend([('距离',distance,.001,3),('发射增益',gain['tx'],0,1),('接收增益',gain['rx'],0,1)])
            for name,value,minimum,decimals in numbers:
                if value<minimum or abs(round(value,decimals)-value)>1e-9:
                    raise ValueError(f'{name}超出编辑器支持的范围或精度。')
        if self._acquisition_mode=='single':
            self._remember_manual()
            self._queues['single']=self.plan
        self.plan=plan
        self._import_index=0
        self._acquisition_mode='scan'
        self._populate_plan(self._editor_groups()[0],'scan')
        self.refresh_plan()
        self.settings_table.scrollToTop()
        self.reset_signal_views()

    def restore_standard(self):
        if self.is_running():return self.message('请先停止当前计划。')
        self._load_import(Plan(gains={**Plan().gains,**self._profile_gains}))

    def _settings_task_clicked(self, index):
        if self.plan is None:
            return
        removing = index.column() == self.REMOVE_COLUMN
        importing = self._acquisition_mode == 'scan'
        if not (importing or removing):
            return
        if self.is_running() or self.stop_button.isEnabled():
            return self.message('请先停止当前采集，再修改任务。')
        row = index.row()
        groups = list(self._editor_groups())
        for position, group in enumerate(groups):
            count = group.task_count()
            if row < count:
                break
            row -= count
        else:
            return

        if not removing:
            if position != self._import_index:
                previous = self.plan
                try:
                    self._commit_import()
                except ValueError as exc:
                    return self.message(str(exc))
                groups = self._editor_groups()
                self._import_index = min(position, len(groups)-1)
                self._populate_plan(groups[self._import_index], 'scan')
                if self.plan is not previous:
                    self.refresh_plan()
                    self.settings_table.selectRow(sum(g.task_count() for g in groups[:self._import_index]))
            return
        current = importing and position == self._import_index
        if current:
            # Structural edits change the meaning of row numbers. Never apply a click
            # to a different condition than the one visible in the table.
            try:
                draft = self.read_plan()
            except ValueError as exc:
                return self.message(str(exc))
            if (draft.distances, draft.rates, draft.modulations, draft.repetitions) != (
                    group.distances, group.rates, group.modulations, group.repetitions):
                return self.message('请先应用修改，再删除任务。')
            if group.settle_seconds is None and draft.settle_seconds == self._default_settle:
                draft.settle_seconds = None
            if draft != group:
                group = draft

        remaining = group.without_row(row)
        if remaining is None:
            groups.pop(position)
            if not groups:
                return self.clear_plan()
            if importing and position < self._import_index:
                self._import_index -= 1
            elif current:
                self._import_index = min(position, len(groups)-1)
        else:
            groups[position] = remaining
        self.plan = PlanQueue(groups) if len(groups)>1 else groups[0]
        if importing:
            editors = self._editor_groups()
            if len(editors) != len(groups):
                self._import_index = 0
                current = True
            if current:
                self._populate_plan(editors[self._import_index], 'scan')
        self.refresh_plan()

    def clear_plan(self):
        if self.is_running() or self.stop_button.isEnabled():
            return self.message('请先停止当前采集，再清空计划。')
        self.plan=None
        if self._acquisition_mode=='scan':
            self._import_index=0
            self._empty_import()
        self.refresh_plan()
        self.reset_signal_views()
        self.log('计划已清空。')

    def refresh_plan(self):
        plan=self.plan
        tasks=plan.tasks() if plan is not None else []
        count=len(tasks)
        groups=self._groups(plan)
        self._reps=[]
        for group in groups:
            for *_, repeats in group.conditions():
                self._reps.extend([repeats]*repeats)
        seconds=sum(t['duration'] for t in tasks)
        self.stat_values[0].setText(str(count))
        self.stat_values[1].setText(str(len({t['modulation'] for t in tasks})))
        self.stat_values[2].setText(f"{seconds/3600:g} 小时" if seconds>=3600 else f"{seconds/60:g} 分钟" if seconds>=60 else f"{seconds:g} 秒")
        rates=dict.fromkeys(t['rate'] for t in tasks)
        self.stat_values[3].setText(" / ".join(self.rate_text(r) for r in rates) or '—')
        for control in (self.start_button,self.clear_plan_button,self.export_button):
            control.setEnabled(plan is not None)
        self.active_index=None
        self.elapsed.setText('00:00')
        self.current_title.setText('待采集' if plan else '未设置计划')
        self.current_detail.clear()
        self.progress_text.setText(f"0 / {count}")
        self.completed_count=0
        self.total_progress.setValue(0)
        self.task_table.setRowCount(count)
        for index,task in enumerate(tasks):
            values=[str(index+1),task['modulation'],self.rate_text(task['rate']),
                    f"{task['distance']:g} m",f"{task['repetition']}/{self._reps[index]}",f"{task['duration']:g} s","待执行","—"]
            for column,value in enumerate(values):
                item=W.QTableWidgetItem(value)
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
                self.task_table.setItem(index,column,item)
            self.task_table.item(index,0).setData(QtCore.Qt.ItemDataRole.UserRole,task['task_hash'])
            action=W.QTableWidgetItem()
            action.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            action.setToolTip(f'删除任务 {index+1}')
            action.setData(QtCore.Qt.ItemDataRole.AccessibleTextRole,action.toolTip())
            self.task_table.setItem(index,self.REMOVE_COLUMN,action)
        self.task_table.clearSelection()
        self.settings_table.clearSelection()
        base_bytes=sum(round(t['duration']*t['rate'])*8 for t in tasks)
        self.plan_summary.setText(f"{count} 项 · {seconds:g} 秒 · {base_bytes/1e9:.2f} GB" if count else "")

    def open_inference(self, path=None, number=None):
        if path is not None:
            self.inference_page.load(path, number)
        self.switch_page(self.inference_index)

    def local_mode(self, enabled):
        if enabled and (self.is_running() or self.stop_button.isEnabled()):
            with QtCore.QSignalBlocker(self.local_button):
                self.local_button.setChecked(False)
            return
        self.preview_source.setVisible(not enabled)
        self.segments.setVisible(enabled)
        self.signal_views.clear()
        self.last_data = None
        self.receive_live = False
        self.receive_frame_label = None
        self.last_receive_update = None
        if enabled:
            self.segments.open_sources(self.capture_directory())
        else:
            self.preview_source.setText("等待接收")

    def show_segment(self, data, row):
        if not self.local_button.isChecked() or self.is_running():
            return
        if row["split"] == "simulation":
            self.last_task = dict(row["task"], local_segment=True, simulation_segment=True)
        else:
            self.last_task = segment_task(row["mod"], row["tx"])
        self.last_data, self.last_rate = data, self.last_task["rate"]
        offset = self.segments.file_index * 1024 / self.last_rate
        power = 10*np.log10(max(float(np.mean(abs(data)**2)), 1e-14))
        self.segments.index.setToolTip(
            f"{self.last_rate/1000:g} kS/s · 1024 点 · {1024000/self.last_rate:g} ms\n片段偏移 {offset:.5f} s · 平均功率 {power:.1f} dB")
        self.signal_views.update_data(data, self.last_rate, self.last_task,
                                      constellation_window=self.segments.constellation_window)

    def segment_error(self, message):
        self.signal_views.clear()
        self.segments.index.setToolTip("")
        self.last_data = None
        self.log("切片加载失败 · " + message)

    def reset_signal_views(self):
        self.local_button.setChecked(False)
        self.signal_views.clear()
        self.last_data = None
        self.receive_frame_count = 0
        self.last_receive_update = None
        self.receive_frame_label = None
        self.receive_live = False
        self.preview_source.setText("等待接收")

    def freeze_signal_views(self, reason):
        self.receive_live = False
        if self.receive_frame_label:
            self.preview_source.setText(f"{reason} · 最后一帧已冻结 · {self.receive_frame_label}")

    def import_plan(self):
        if self.is_running():return self.message("请先停止计划。")
        path,_=W.QFileDialog.getOpenFileName(self,"导入任务",str(app_folder()/"plans"),"JSON (*.json)")
        if not path:return
        try:
            value=json.loads(Path(path).read_text(encoding='utf-8-sig'))
            data=value.get('plan',value)
            data=data.get('configuration',data)
            for group in data.get('groups',[data]):
                if not ('iq_rates_sps' in group or {'rates','modulations','distances'}<=group.keys()):
                    raise ValueError('请选择包含采样率、调制和距离的任务文件。')
            p=Plan.from_dict(data)
            missing=False
            for group in self._groups(p):
                for distance in group.distances:
                    gain=group.gains.setdefault(f'{distance:g}',{})
                    for role in ('tx','rx'):
                        if gain.get(role) is None:
                            gain[role]=0
                            missing=True
            self._load_import(p)
            if missing:self.message("原计划缺少增益，已暂填 0 dB，请核对后应用修改。")
        except Exception as exc:self.message("导入失败："+str(exc))

    def export_plan(self):
        if self.plan is None:return self.message('请先添加或导入任务。')
        try:
            self._commit_import()
            p=self.plan
            if self._acquisition_mode=='scan':self.refresh_plan()
        except Exception as exc:return self.message(str(exc))
        path,_=W.QFileDialog.getSaveFileName(self,"导出任务",str(app_folder()/"acquisition_plan.json"),"JSON (*.json)")
        if path:
            atomic_json(path,p.to_dict())
            self.log("计划已导出："+path)

    def mode_changed(self, *_):
        mode=self.backend.currentData()
        if self.local_run_server and mode!=self.local_run_server.worker.backend:
            if self.is_running():
                blocker=QtCore.QSignalBlocker(self.backend)
                self.backend.setCurrentIndex(self.backend.findData(self.local_run_server.worker.backend))
                del blocker
                mode=self.local_run_server.worker.backend
            else:
                try:self._close_local_run()
                except Exception as exc:
                    blocker=QtCore.QSignalBlocker(self.backend)
                    self.backend.setCurrentIndex(self.backend.findData(self.local_run_server.worker.backend))
                    del blocker
                    mode=self.local_run_server.worker.backend
                    self.log(str(exc))
        if self.server and mode!=self.server.worker.backend:
            blocker=QtCore.QSignalBlocker(self.backend)
            self.backend.setCurrentIndex(self.backend.findData(self.server.worker.backend))
            del blocker
            mode=self.server.worker.backend
            self.log('请先停止发射工作端，再更改运行模式。')

    def topology_changed(self, *_):
        selected=self.topology.currentData()
        if selected!=self._topology_value:
            try:
                if self.is_running() or self.server:
                    raise RuntimeError('请先停止采集和发射工作端，再切换连接方式。')
                self._close_local_run()
            except Exception as exc:
                blocker=QtCore.QSignalBlocker(self.topology)
                self.topology.setCurrentIndex(self.topology.findData(self._topology_value))
                del blocker
                return self.message(str(exc))
        self._topology_value=selected
        local=selected=='single_pc'
        for widget in (self.tx_host,self.tx_port,self.token,self.listen_host,self.listen_port,
                       self.worker_button,self.copy_connection_button):
            widget.setEnabled(not local)
        for index in range(self.device_form.rowCount()):
            self.device_form.setRowVisible(index,not local)
        self.worker_actions.setVisible(not local)
        self.worker_state.setVisible(not local)
        self.worker_button.setText('本机发射随计划自动启动' if local else '启动发射工作端')

    def capture_directory(self):
        return runtime_path(app_folder(), self.output_dir.text().strip())

    def profile_values(self):
        gains=self._profile_gains.copy()
        if self._acquisition_mode=='single':
            try:gains.update(self.distance_editor.gains())
            except ValueError:pass  # An unfinished draft must not block queued captures.
        return {'topology':self.topology.currentData(),'backend':self.backend.currentData(),'tx_host':self.tx_host.text().strip(),
                'tx_port':self.tx_port.value(),'token':self.token.text(),
                'rx_device':self.rx_device.text().strip(),'rx_antenna':self.rx_antenna.currentText(),
                'tx_device':self.tx_device.text().strip(),'tx_antenna':self.tx_antenna.currentText(),
                'listen_host':self.listen_host.text().strip(),'listen_port':self.listen_port.value(),
                'dll_path':self.dll_path.text().strip(),'output_dir':self.capture_directory(),
                'settle_seconds':self.settle.value() if self._acquisition_mode=='single' else self._default_settle,
                'plan_gains':gains}

    def save_profile(self):
        try:
            profile=self.profile_values()
            profile['output_dir']=portable_path(app_folder(),profile['output_dir'])
            if profile['dll_path']==find_ni_driver():
                profile['dll_path']=''
            atomic_json(app_folder()/"connection_profile.json",profile)
            self._profile_gains=profile['plan_gains']
            self._default_settle=profile['settle_seconds']
            self.log("本机连接配置已保存。")
        except Exception as exc:self.message(str(exc))

    def _load_profile(self):
        path=app_folder()/"connection_profile.json"
        if not path.is_file():return
        try:
            p=json.loads(path.read_text(encoding='utf-8'))
            if 'plan_gains' in p and self.plan is not None:
                self.plan=Plan.from_dict({**self.plan.to_dict(),'gains':p['plan_gains']}).validate()
            # Profiles created before the topology selector retain their workflow.
            topology=p.get('topology','single_pc' if p.get('tx_host','127.0.0.1') in ('127.0.0.1','localhost') else 'two_pc')
            index=self.topology.findData(topology)
            if index>=0:self.topology.setCurrentIndex(index)
            for name in ('tx_host','token','rx_device','tx_device','listen_host'):
                if name in p:getattr(self,name).setText(str(p[name]))
            self.dll_path.setText(p.get('dll_path') or find_ni_driver() or '')
            self.output_dir.setText(runtime_path(app_folder(),p.get('output_dir') or 'captures'))
            for name in ('tx_port','listen_port'):
                if name in p:getattr(self,name).setValue(p[name])
            for name in ('backend','rx_antenna','tx_antenna'):
                if name in p:
                    widget=getattr(self,name);index=widget.findData(p[name]) if name=='backend' else widget.findText(p[name])
                    if index>=0:widget.setCurrentIndex(index)
            self.settle.setValue(p.get('settle_seconds',1))
        except Exception as exc:self.log("连接配置读取失败："+str(exc))

    def current_client(self):
        return WorkerClient(self.tx_host.text().strip(),self.tx_port.value(),self.token.text())

    def _device_settings_changed(self,*_):
        self._probe_revision+=1
        self._remote_checked=False
        self._probe_timer.stop()
        if self.is_running():return
        simulation=self.backend.currentData()=='simulation'
        self.header_state.setText('仿真' if simulation else '未检测')
        self.header_state.setToolTip('')
        self.connection_feedback.hide()
        if self._left_result=='devices':
            self.discovery_feedback.hide()
            self._left_result=None
        if not simulation:self._probe_timer.start(450)

    def check_connection(self):
        if self.is_running():return self.message('请在采集停止后检测连接。')
        self._remote_checked=self.topology.currentData()=='two_pc'
        self._manual_probe(self.connection_feedback)

    def find_devices(self):
        if self.is_running():return self.message('请在采集停止后查找设备。')
        self._left_result='devices'
        self._manual_probe(self.discovery_feedback)

    def _manual_probe(self,feedback):
        feedback.begin('正在检测…')
        if self.backend.currentData()!='ni':
            return feedback.update_result('仿真模式下未检测设备',None)
        if self.server:
            return feedback.update_result('请先停止发射工作端',None)
        self._probe_devices(manual=True)

    def _probe_devices(self,manual=False):
        if self.closing or self.backend.currentData()!='ni':return
        if self.is_running() or self.stop_button.isEnabled() or self.server:
            self._probe_timer.start(5000)
            return
        if self._probe_pending:
            if manual:self._probe_revision+=1
            self._probe_timer.start(500)
            return
        self._probe_timer.stop()
        if manual or self.header_state.text()=='未检测':
            self.header_state.setText('检测中')
        local=self.topology.currentData()=='single_pc'
        tx,rx=self.tx_device.text().strip(),self.rx_device.text().strip()
        path=self.dll_path.text().strip() or None
        remote=None
        remote_error=''
        if not local and self._remote_checked:
            try:remote=self.current_client()
            except ValueError as exc:remote_error=str(exc)
        self._probe_pending=True
        revision=self._probe_revision
        def probe():
            found=discover_devices(path)
            addresses={device['address'].strip() for device in found}
            receive=bool(rx and rx in addresses)
            transmit=bool(tx and tx in addresses) if local else None
            note=remote_error
            if remote:
                try:
                    info=remote.call('/device-status')
                    if info.get('backend')=='ni' and info.get('role')=='tx':
                        transmit=info.get('present')
                        note='发射端 '+info['device']
                    else:note='工作端模式不匹配'
                except Exception as exc:
                    note='无法核实发射端，'+str(exc)
            status={ (True,True):'已连接',(False,False):'未连接',
                     (True,False):'仅发射连接',(False,True):'仅接收连接',
                     (None,True):'接收已连接',(None,False):'接收未连接'}[transmit,receive]
            if local and (not tx or not rx or tx==rx):status='配置错误'
            state={True:'已连接',False:'未连接',None:'未检测'}
            detail=f'发射 {state[transmit]} · 接收 {state[receive]}'
            if note:detail+=' · '+note
            if status=='配置错误':detail='请设置两个不同的设备地址'
            if remote_error:status='配置错误'
            return status,detail,found
        self.background('devices',probe,revision=revision)

    def _show_devices(self,result):
        self._probe_pending=False
        if self.closing or self.backend.currentData()!='ni':return
        if result['revision']!=self._probe_revision or self.is_running() or self.stop_button.isEnabled():
            self._probe_timer.start(500)
            return
        if 'error' in result:
            status,detail,found='检测失败',result['error'],[]
        else:
            status,detail,found=result['value']
        self.header_state.setText(status)
        self.header_state.setToolTip(detail)
        self.connection_feedback.update_result(detail,status=='已连接')
        devices=' · '.join(d['address']+(f"（{d['serial']}）" if d.get('serial') else '') for d in found)
        if self._left_result=='devices':
            self.discovery_feedback.update_result(devices or result.get('error') or '未发现本机 USRP',bool(found))
        self._probe_timer.start(5000)

    def show_local_ips(self):
        self._left_result='ips'
        self._ip_revision+=1
        self.discovery_feedback.begin('正在查询…')
        def lookup():
            return sorted({entry[4][0] for entry in socket.getaddrinfo(socket.gethostname(),None,socket.AF_INET,socket.SOCK_STREAM) if not entry[4][0].startswith('127.')})
        self.background('local_ips',lookup,revision=self._ip_revision)

    def toggle_worker(self):
        if self.topology.currentData()=='single_pc':
            return self.message('单电脑模式无需手动启动工作端，请在控制台执行计划。')
        if self.server:
            try:self.server.close()
            except Exception as exc:return self.message(str(exc))
            self.server=None
            self.worker_state.setText("工作端服务已停止")
            self._device_settings_changed()
            self.worker_button.setText("启动发射工作端")
            return
        try:
            worker=TxWorker(backend=self.backend.currentData(),device=self.tx_device.text().strip(),
                antenna=self.tx_antenna.currentText(),dll_path=self.dll_path.text().strip() or None)
            self.server=WorkerServer(worker,self.listen_host.text().strip(),self.listen_port.value(),self.token.text()).start()
            self.worker_state.setText(f"正在监听 {self.listen_host.text()}:{self.server.port}\n等待主控连接；心跳中断后自动停止发射。")
            self.worker_button.setText("停止发射工作端")
            self._probe_revision+=1
            self.header_state.setText('服务已启动')
            self.header_state.setToolTip('')
            self.log("发射工作端服务已启动，尚未发射信号。")
        except Exception as exc:
            if 'worker' in locals():worker.close()
            self.message("启动失败："+str(exc))

    def copy_connection(self):
        value=f"控制端口：{self.listen_port.value()}\n连接密钥：{self.token.text()}\n运行模式：{self.backend.currentText()}\n发射设备：{self.tx_device.text()}"
        W.QApplication.clipboard().setText(value)
        self.worker_state.setText("连接信息已复制；在接收电脑填写本机实际局域网IP。")

    def is_running(self):
        return bool((self.controller and self.controller.thread and self.controller.thread.is_alive())
                    or self.monitor is not None or self.simulation is not None)

    def toggle_simulation(self):
        if self.simulation is not None:
            self.simulation.stop()
            self.simulation_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            return
        if self.is_running() or self.stop_button.isEnabled():
            return
        if self.server:
            return self.message("请先停止发射工作端。")
        output = self.capture_directory()
        if not output:
            return self.message("请选择数据输出目录")
        try:
            # Queued rows are authoritative. A draft is only used for a standalone run.
            plan = self.plan if self.plan is not None else self.read_plan()
            recording = QuickSimulation(output, self.post_event, plan=plan, default_settle=self._default_settle)
        except ValueError as exc:
            return self.message(str(exc))
        self.reset_signal_views()
        self.simulation = recording
        self.set_configuration_enabled(False)
        self.start_button.setEnabled(False)
        self.monitor_button.setEnabled(False)
        self.local_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        labels = [*self.stat_values, self.current_title, self.current_detail, self.progress_text, self.elapsed]
        self._previous_summary = [(label, label.text()) for label in labels]
        self._previous_progress = self.total_progress.value()
        tasks = recording.tasks
        task = tasks[0]
        count = len(tasks)
        recording.total_duration = sum(t['duration'] for t in tasks)
        recording.elapsed_duration = 0.
        recording.completed_samples = 0
        recording.index = 0
        recording.queued = self.plan is not None
        recording.prior_rows = {}
        if recording.queued:
            for i in range(count):
                status, progress = self.task_table.item(i,6), self.task_table.item(i,7)
                if status.text() not in ('待执行','模拟完成','模拟中止','模拟失败'):
                    recording.prior_rows[i] = (status.text(), progress.text())
                status.setText('待执行')
                progress.setText('—')
        else:
            for label, text in zip(self.stat_values, [str(count), '1', f"{recording.total_duration:g} 秒",
                                                       self.rate_text(task['rate'])]):
                label.setText(text)
        self.current_title.setText(f"{task['modulation']} 模拟采集")
        self.current_detail.clear()
        self.elapsed.setText('00:00')
        self.progress_text.setText(f'0 / {count}')
        self.total_progress.setValue(0)
        self._simulation_button_state(True)
        self.preview_source.setText(f"{task['modulation']} · {task['rate']/1000:.3f} kS/s")
        self.log(f"开始模拟采集 · {count} 项 · {recording.total_duration:g} 秒")
        try:
            recording.start()
        except Exception as exc:
            self._simulation_event(dict(kind="finished", state="failed", message=str(exc)))

    def _simulation_button_state(self, active):
        button = self.simulation_button
        button.setText("停止模拟" if active else "模拟采集")
        button.setObjectName("SlicePicker" if active else "Segment")
        button.style().unpolish(button)
        button.style().polish(button)

    def _simulation_event(self, event):
        kind = event['kind']
        run = self.simulation
        count = len(run.tasks)
        if kind == 'task':
            run.index = event['index']
            task = event['task']
            if run.queued:
                total = self._reps[run.index]
                self.task_table.selectRow(run.index)
                self.task_table.scrollToItem(self.task_table.item(run.index,0))
                self.task_table.item(run.index,6).setText('模拟中')
            else:
                total = run.plan.repeat_count(task['distance'], task['rate'], task['modulation'])
            self.current_title.setText(f"{task['modulation']} 模拟采集")
            self.current_detail.setText(f"{run.index+1} / {count} · {task['distance']:g} m · "
                                        f"第 {task['repetition']} / {total} 次 · {task['duration']:g} 秒")
            self.preview_source.setText(f"{task['modulation']} · {task['rate']/1000:.3f} kS/s")
            self.signal_views.clear()
            self.last_data = None
        elif kind == 'preview':
            self.last_data, self.last_rate, self.last_task = event['data'], event['rate'], event['task']
            self.signal_views.update_data(self.last_data, self.last_rate, self.last_task)
            self.receive_frame_count += 1
        elif kind == 'progress':
            if run.queued:
                self.task_table.item(run.index,7).setText(f"{event['fraction']:.0%}")
            elapsed = run.elapsed_duration + event['samples']/run.tasks[run.index]['rate']
            self.total_progress.setValue(round(1000*elapsed/run.total_duration))
            minutes, seconds = divmod(int(elapsed+1e-9), 60)
            self.elapsed.setText(f"{minutes:02d}:{seconds:02d}")
        elif kind == 'completed':
            run.elapsed_duration += event['task']['duration']
            run.completed_samples += event['metadata']['baseband_samples']
            self.progress_text.setText(f"{run.index+1} / {count}")
            if run.queued:
                self.task_table.item(run.index,6).setText('模拟完成')
                self.task_table.item(run.index,7).setText('100%')
            self.latest_output = event['folder']
            # Short tasks can finish while the previous preview still occupies the frame slot.
            if self.last_data is None and run.index == count-1:
                try:
                    data = self._read_preview(Path(event['folder']) / event['metadata']['baseband_filename'])
                    self._simulation_event(dict(kind='preview',data=data,rate=event['task']['rate'],task=event['task']))
                except (ValueError, OSError) as exc:
                    self.log(f'无法预览模拟数据 · {exc}')
            self.simulation_count += 1
            self._result_row(dict(event, display_name=f'模拟 {self.simulation_count}'))
            index = len(self.result_rows)-1
            self.result_table.selectRow(index)
            self.select_record(index, 0)
            if not self.busy:self.data_status.clear()
        elif kind == 'finished':
            self.simulation = None
            completed = event['state']=='completed'
            stopped = event['state']=='stopped'
            if run.queued and not completed:
                self.task_table.item(run.index,6).setText('模拟中止' if stopped else '模拟失败')
            for i, (status, progress) in run.prior_rows.items():
                self.task_table.item(i,6).setText(status)
                self.task_table.item(i,7).setText(progress)
            if not run.queued or run.prior_rows:
                for label, text in self._previous_summary:
                    label.setText(text)
                self.total_progress.setValue(self._previous_progress)
            else:
                self.current_title.setText('模拟采集完成' if completed else ('模拟采集已停止' if stopped else '模拟采集失败'))
                self.current_detail.clear()
            self._simulation_button_state(False)
            self.stop_button.setEnabled(False)
            self._restore_capture_controls()
            if completed:
                message = f"已保存 {count} 条 · 共 {run.completed_samples:,} 点"
                if count == 1:
                    task = run.tasks[0]
                    message = (f"{task['modulation']} · {task['rate']/1000:.3f} kS/s · {task['duration']:g} 秒"
                               f" · 已保存 {run.completed_samples:,} 点")
            else:
                self.reset_signal_views()
                if stopped:
                    message = event['message']
                else:
                    message = '模拟采集失败'
                    self.message(message+' · '+event['message'])
            self.preview_source.setText(message)
            self.log(message)

    def toggle_monitor(self):
        if self.monitor:
            self.monitor.stop()
            self.monitor_button.setText('正在停止监听…')
            self.monitor_button.setEnabled(False)
            return
        if self.is_running():
            return self.message('请先停止采集计划，再启动实时监听。')
        try:
            plan=self.read_plan()
            task=plan.tasks()[0]
            settings=self.profile_values()
            if settings['backend']=='ni' and not settings['rx_device']:
                raise ValueError('请填写接收USRP地址。')
            self.reset_signal_views()
            self.monitor=LiveMonitor(task,settings,self.post_event)
            self.local_button.setEnabled(False)
            self.monitor_button.setText('停止监听')
            self.start_button.setEnabled(False)
            self.set_configuration_enabled(False)
            self.header_state.setText('监听启动中')
            self.preview_source.setText('正在连接接收机 · 仅监听，不保存文件')
            self.monitor.start()
            self.log('启动独立接收监听；不启动发射，不写入采集文件。')
        except Exception as exc:
            self.monitor=None
            self._restore_capture_controls()
            self.message(str(exc))

    def _restore_capture_controls(self):
        self.local_button.setEnabled(True)
        self.monitor_button.setText('预览接收')
        self.monitor_button.setEnabled(True)
        self.start_button.setEnabled(self.plan is not None)
        self.set_configuration_enabled(True)

    def _finish_monitor(self):
        if not self.monitor:return
        if self.monitor.thread and self.monitor.thread.is_alive():
            QtCore.QTimer.singleShot(20,self._finish_monitor)
            return
        if not self.monitor.closed:
            self.header_state.setText('监听关闭未确认')
            self.monitor_button.setText('设备关闭未确认')
            return
        self.monitor=None
        self._restore_capture_controls()

    def _close_local_run(self):
        if self.local_run_server:
            self.local_run_server.close()
            self.local_run_server=None

    def _single_pc_client(self,settings):
        if self.server:
            raise RuntimeError('请先停止手动发射工作端，再使用单电脑自动收发。')
        if settings['backend']=='ni':
            if not settings['tx_device'] or not settings['rx_device']:
                raise ValueError('请填写两台USRP的实际设备地址。')
            if settings['tx_device']==settings['rx_device']:
                raise ValueError('单电脑双USRP模式需要两个不同的设备地址，请核对设备和两个子网。')
            if not (settings.get('dll_path') or find_ni_driver()):
                raise ValueError('未找到NI-USRP驱动，请先安装64位驱动或选择驱动DLL。')
        self._close_local_run()
        secret=secrets.token_urlsafe(24)
        worker=TxWorker(backend=settings['backend'],device=settings['tx_device'],
            antenna=settings['tx_antenna'],dll_path=settings.get('dll_path') or None)
        try:
            self.local_run_server=WorkerServer(worker,'127.0.0.1',0,secret).start()
        except Exception:
            worker.close()
            raise
        self.worker_state.setText('本机发射服务已启动。')
        return WorkerClient('127.0.0.1',self.local_run_server.port,secret)

    def start_plan(self):
        if self.is_running():return
        if self.plan is None:
            return self.message('请先导入任务或加入队列。')
        try:
            self._commit_import()
            self.refresh_plan()
            settings=self.profile_values()
            if not settings['output_dir']:raise ValueError("请选择数据输出目录")
            local=settings['topology']=='single_pc'
            if not local and len(settings['token'])<12:raise ValueError("连接密钥至少12个字符")
            if self.server and self.server.worker.backend!=settings['backend']:
                raise ValueError("请先停止当前工作端，再更改运行模式")
            client=self._single_pc_client(settings) if local else self.current_client()
            self._start_controller(client,settings)
        except Exception as exc:
            if not self.is_running():
                try:self._close_local_run()
                except Exception as close_error:self.log('本机发射服务关闭失败：'+str(close_error))
            self.message(str(exc))

    def run_demo(self):
        if self.is_running():return
        if self.server:return self.message('请先停止发射工作端，再运行本机仿真联调。')
        try:
            self._close_local_run()
            self.topology.setCurrentIndex(self.topology.findData('single_pc'))
            self._load_import(short_demo())
            self.backend.setCurrentIndex(0)
            settings=self.profile_values()
            settings.update(backend='simulation',rx_device='sim-rx',settle_seconds=.05,
                            auto_confirm_simulation=True,output_dir=str(app_folder()/"demo_captures"))
            self.log("启动本机仿真联调：18项，每项0.5秒。原标准计划可通过导入恢复。")
            self._start_controller(self._single_pc_client(settings),settings)
        except Exception as exc:
            if not self.is_running():
                try:self._close_local_run()
                except Exception as close_error:self.log('本机发射服务关闭失败：'+str(close_error))
            self.message(str(exc))

    def _start_controller(self,client,settings):
        if self.monitor:
            raise RuntimeError('请先停止实时监听。')
        self.reset_signal_views()
        self.monitor_button.setEnabled(False)
        # Keep standalone simulations available for export across plan runs.
        simulations=[row for row in self.result_rows if row.get('quick_simulation')]
        self.result_rows=[]
        self.result_table.setRowCount(0)
        for event in simulations:self._result_row(event)
        self.controller=Coordinator(self.plan,client,settings,self.post_event)
        self.local_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.pause_button.setText("暂停")
        self.stop_button.setEnabled(True)
        self.started_at=time.monotonic()
        self.set_configuration_enabled(False)
        self.controller.start()
        self.switch_page(self.dashboard_index)

    def pause_resume(self):
        if not self.controller:return
        if self.controller.state in ('distance','paused'):
            self.controller.resume()
            self.pause_button.setText("暂停")
        else:
            self.controller.pause()
            self.pause_button.setText("本项结束后暂停")
            self.log("将在本项完整保存后暂停。")

    def stop_plan(self):
        if self.simulation is not None:
            return self.toggle_simulation()
        if self.controller:
            self.controller.stop()
            self.log("正在停止采集并请求发射端停止…")

    def post_event(self,event):
        # A slow constellation preview must not queue an unbounded number of
        # frames ahead of acquisition status and stop events.
        if self.closing:
            return
        if event['kind']=='preview' and not self.preview_slot.acquire(blocking=False):
            return
        self.bridge.event.emit(event)

    def handle_posted_event(self,event):
        try:
            self.handle_event(event)
        finally:
            if event['kind']=='preview':
                self.preview_slot.release()

    def handle_event(self,event):
        if event.get('quick_simulation'):
            if self.simulation is not None:
                self._simulation_event(event)
            return
        if 'monitor_id' in event and (self.monitor is None or event['monitor_id']!=self.monitor.identity):
            return
        kind=event['kind']
        if kind=='monitor_status':
            if event['state']=='listening':
                info=event['readback']
                self.header_state.setText('实时监听中')
                self.log(f"接收监听已启动：{info['device']} / {info['antenna']} / 硬件{info['actual_rate']:g}S/s / {info['actual_carrier']/1e6:g}MHz / 增益{info['actual_gain']:g}dB")
            else:
                self.freeze_signal_views('监听已停止')
                if not self.receive_frame_label:
                    self.preview_source.setText('监听失败 · 未收到有效数据' if event['error'] else '监听已停止 · 未收到数据')
                self.header_state.setText('监听失败' if event['error'] else '监听已停止')
                self.log(event['error'] or f"监听已停止，共刷新{event['frames']}帧；未保存数据。")
                self._finish_monitor()
        elif kind=='state':
            state=event['state']
            if state != 'capturing' and self.receive_live:
                self.freeze_signal_views('当前接收已结束')
            names={'connecting':'连接中','verifying':'核对回执','configuring':'配置中','starting':'发射启动',
                   'settling':'稳定等待','capturing':'采集中','saving':'校验保存','distance':'等待距离确认',
                   'paused':'已暂停','completed':'全部完成','stopped':'已停止','failed':'执行失败'}
            self.header_state.setText(names.get(state,state))
            self.log(event['message'])
            if state in ('distance','paused'):
                self.pause_button.setText('确认距离并继续' if state=='distance' else '继续执行')
                self.current_detail.setText(event['message'])
            elif self.controller and self.controller.pause_requested:
                self.pause_button.setText('本项结束后暂停')
            else:
                self.pause_button.setText('暂停')
            stage={'configuring':0,'starting':1,'settling':1,'capturing':2,'saving':3}.get(state,-1)
            for i,widget in enumerate(self.stage_labels):
                widget.setStyleSheet(f"color:{'#baa0dc' if i==stage else '#777777'};background:{'#32293d' if i==stage else '#292929'};font-size:10px;border-radius:6px;padding:5px 10px;")
            if state=='capturing':
                sim=self.controller.settings['backend']=='simulation'
            if state=='failed':
                self.current_detail.setText(event['message'])
                self.current_detail.setStyleSheet('color:#bf656d;font-size:11px;')
            if state in ('failed','stopped') and self.active_index is not None:
                item=self.task_table.item(self.active_index,6)
                item.setText('失败' if state=='failed' else '已中止')
                item.setForeground(QtGui.QColor('#bf656d'))
        elif kind=='task':
            task=event['task'];self.active_index=event['index']
            self.current_title.setText(f"{task['modulation']}   /   {self.rate_text(task['rate'])}S/s   /   {task['distance']:g} m")
            self.current_detail.setStyleSheet('color:#8290a5;font-size:11px;')
            self.current_detail.setText(f"{task['task_id']}    第 {task['repetition']} / {self._reps[event['index']]} 次    {task['duration']:g}秒    载频 {task['carrier']/1e6:g}MHz")
            self.task_table.selectRow(event['index'])
            self.task_table.scrollToItem(self.task_table.item(event['index'],0))
            self.task_table.item(event['index'],6).setText('处理中')
        elif kind=='progress':
            index=getattr(self,'active_index',0)
            self.task_table.item(index,7).setText(f"{event['fraction']:.0%}")
            self.task_table.item(index,6).setText('采集中')
            self.total_progress.setValue(round(1000*(self.completed_count+event['fraction'])/self.task_table.rowCount()))
        elif kind=='preview':
            self.last_data,self.last_rate,self.last_task=event['data'],event['rate'],event['task']
            self.signal_views.update_data(self.last_data,self.last_rate,self.last_task)
            self.receive_frame_count += 1
            self.last_receive_update = time.monotonic()
            self.receive_live = True
            self.receive_frame_label = (f"{event['source']} · {event['task']['task_id']} {event['task']['modulation']}"
                f" · 第{self.receive_frame_count}帧 · {datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
            self.preview_source.setText(self.receive_frame_label)
        elif kind=='completed':
            index=event['index'];self.completed_count+=1
            self.task_table.item(index,6).setText('校验后跳过' if event['skipped'] else '已保存')
            self.task_table.item(index,6).setForeground(QtGui.QColor('#159d8e'))
            self.task_table.item(index,7).setText('100%')
            total=event['total']
            self.total_progress.setValue(round(1000*self.completed_count/total))
            self.progress_text.setText(f"{self.completed_count} / {total}")
            self._result_row(event)
        elif kind=='output':
            self.latest_output=event['path']
        elif kind=='log':self.log(event['message'])
        elif kind=='finished':
            self.local_button.setEnabled(True)
            self.freeze_signal_views('接收已停止')
            self.monitor_button.setEnabled(True)
            if self.local_run_server:
                try:
                    self._close_local_run()
                    self.worker_state.setText('本机自动收发已停止。')
                except Exception as exc:
                    self.worker_state.setText('本机工作端关闭未确认：'+str(exc))
                    self.log(self.worker_state.text())
            self.set_configuration_enabled(True)
            self.start_button.setEnabled(self.plan is not None)
            self.pause_button.setEnabled(False)
            self.stop_button.setEnabled(False)
            if event['state']=='completed':
                self.current_title.setText('本次计划已完成')
                self.current_detail.setText(f"{self.completed_count}项任务完成，回执及数据保存在输出目录。")

    def _result_row(self,event):
        task,meta=event['task'],event['metadata']
        index=self.result_table.rowCount()
        self.result_table.insertRow(index)
        task_name=task['task_id']
        if event.get('quick_simulation'):
            task_name=event['display_name']
        values=[task_name,task['modulation'],self.rate_text(task['rate']),f"{meta['baseband_samples']:,}",
                f"{meta['mean_power_dbfs']:.2f}",'仿真' if meta['simulated'] else '硬件']
        for column,value in enumerate(values):
            item=W.QTableWidgetItem(value)
            item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            self.result_table.setItem(index,column,item)
        self.result_rows.append(event)

    def _record_changed(self,index,column,previous,_previous_column):
        if index!=previous and 0<=index<len(self.result_rows):
            self.select_record(index,column)

    def select_record(self,index,_column):
        event=self.result_rows[index]
        path=Path(event['folder'])/event['metadata']['baseband_filename']
        for panel in self.exports.values():
            panel['source'].setText(str(path))

    def open_result(self,index,_column):
        self.select_record(index,_column)
        self.preview_file(task=self.result_rows[index]['task'])

    def _record_task(self, path):
        for row in reversed(self.result_rows):
            if Path(row['folder']) / row['metadata']['baseband_filename'] == path:
                return row['task']
        return None

    @staticmethod
    def _read_preview(path):
        array=np.load(path,mmap_mode='r',allow_pickle=False)
        try:
            if array.ndim!=1 or not np.iscomplexobj(array):
                raise ValueError('请选择一维复数NPY文件')
            return np.array(array[:32768])
        finally:
            array._mmap.close()

    def preview_file(self,checked=False,task=None,*,path=None):
        if self.is_running():
            return self.message('请先停止采集后再预览文件。')
        try:
            if path is None:
                path=Path(self.exports['npy']['source'].text().strip())
            if task is None:
                task=self._record_task(path)
            if task is None:
                raise ValueError('缺少此文件的采集参数。')
            data=self._read_preview(path)
            rate=task['rate']
            self.local_button.setChecked(False)
            self.signal_views.update_data(data,rate,task)
            self.last_data,self.last_rate,self.last_task=data,rate,task
            self.receive_live=False
            self.receive_frame_label=None
            self.last_receive_update=None
            self.task_table.clearSelection()
            index = int(task['task_id'].split('_')[-1])-1
            item = self.task_table.item(index,0)
            if item and item.data(QtCore.Qt.ItemDataRole.UserRole)==task['task_hash']:
                self.task_table.selectRow(index)
                self.task_table.scrollToItem(item)
            self.preview_source.setText(f"文件预览 · {task['modulation']} · {self.rate_text(rate)}S/s")
            self.switch_page(self.dashboard_index)
        except Exception as exc:self.message('加载失败：'+str(exc))

    def select_export_path(self,kind,field):
        editor=self.exports[kind][field]
        if field=='source':
            path,_=W.QFileDialog.getOpenFileName(self,'选择源文件',editor.text() or self.output_dir.text(),'NumPy (*.npy)')
        else:
            path=W.QFileDialog.getExistingDirectory(self,'选择导出目录',editor.text() or self.output_dir.text())
        if path:editor.setText(path)

    def export_record(self,kind):
        if self.busy:return
        panel=self.exports[kind]
        source=panel['source'].text().strip()
        directory=runtime_path(app_folder(),panel['directory'].text().strip())
        bits=panel['precision'].currentData()
        digits=panel['digits'].currentData()
        if not source or not directory:
            self._show_export_notice('导出失败', '请选择源文件和导出目录')
            return
        if self.export_notice is not None:
            self.export_notice.close()
        self.busy=True
        for fields in self.exports.values():fields['action'].setEnabled(False)
        self.data_status.setText(f'正在导出 {kind.upper()}…')
        task=self._record_task(Path(source)) if kind=='npy' else None
        self.background('export',lambda:export_iq(source,directory,kind,bits,digits),preview_task=task)

    def _show_export_notice(self, title, detail, output=None, preview_task=None):
        if self.export_notice is not None:
            self.export_notice.close()
        path = Path(output).absolute() if output else None
        self.data_status.setText(f"{detail} · {path}" if path else f"{title} · {detail}")
        self.log(self.data_status.text())
        dialog = W.QDialog(self)
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle(title)
        dialog.setFixedWidth(480)
        box = W.QVBoxLayout(dialog)
        box.setContentsMargins(20,18,20,18)
        box.setSpacing(12)
        box.addWidget(label(title,'TaskTitle'))
        # Long Windows paths must wrap even when they contain no spaces.
        content = W.QTextEdit()
        content.setReadOnly(True)
        content.setStyleSheet("background: transparent; color: #dedde1; border: none; padding: 0;")
        content.setWordWrapMode(QtGui.QTextOption.WrapMode.WrapAnywhere)
        content.setPlainText(f"{detail}\n\n{path}" if path else detail)
        content.document().setDocumentMargin(0)
        bounds = content.fontMetrics().boundingRect(0, 0, 430, 0, QtCore.Qt.TextFlag.TextWrapAnywhere, content.toPlainText())
        content.setFixedHeight(min(240, bounds.height() + 8))
        box.addWidget(content)
        actions = W.QHBoxLayout()
        actions.addStretch()
        if path and preview_task is not None:
            def preview_export():
                dialog.accept()
                self.preview_file(task=preview_task, path=path)
            actions.addWidget(button('预览信号',preview_export,'Segment'))
        if path:
            def show_folder():
                if QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.parent))):
                    dialog.accept()
                else:
                    self.message("无法打开文件夹，请复制保存路径。")
            actions.addWidget(button('打开文件夹',show_folder,'Segment'))
        close = button('确定',dialog.accept,'Primary')
        close.setDefault(True)
        actions.addWidget(close)
        box.addLayout(actions)
        self.export_notice = dialog
        dialog.finished.connect(self._export_notice_closed)
        dialog.show()

    def _export_notice_closed(self):
        if self.sender() is self.export_notice:
            self.export_notice = None

    def background(self,kind,function,**context):
        def run():
            try:value={'job':kind,'value':function()}
            except Exception as exc:value={'job':kind,'error':str(exc)}
            if not self.closing:self.bridge.result.emit({**value,**context})
        threading.Thread(target=run,daemon=True,name='ui-'+kind).start()

    def handle_job(self,result):
        if result['job']=='devices':
            self._show_devices(result)
        elif result['job']=='export':
            self.busy=False
            for fields in self.exports.values():fields['action'].setEnabled(True)
            if 'error' in result:
                self._show_export_notice('导出失败', result['error'])
            else:
                value=result['value']
                kind=Path(value['output']).suffix[1:].upper()
                self._show_export_notice('导出成功', f"{kind} · 已导出 {value['samples']:,} 点",
                                         value['output'],result.get('preview_task'))
        elif (result['job']=='local_ips' and self._left_result=='ips'
              and result['revision']==self._ip_revision):
            ips=result.get('value',[])
            self.discovery_feedback.update_result(' · '.join(ips) or result.get('error') or '未找到本机 IPv4 地址',bool(ips))

    def update_clock(self):
        if self.receive_live and self.last_receive_update is not None and time.monotonic()-self.last_receive_update > 1:
            self.preview_source.setText('暂未收到新数据 · 保留最后一帧 · '+self.receive_frame_label)
        if self.started_at and self.controller and self.controller.thread and self.controller.thread.is_alive():
            elapsed=round(time.monotonic()-self.started_at)
            self.elapsed.setText(f"{elapsed//3600:02d}:{elapsed//60%60:02d}:{elapsed%60:02d}")
        active_server=self.local_run_server or self.server
        if active_server:
            state=active_server.worker.status()
            text={'idle':'等待任务','prepared':'参数已配置','transmitting':'正在发射','starting':'启动中','stopped':'已停止','failed':'失败','preparing':'配置中'}.get(state['state'],state['state'])
            self.worker_state.setText(f"{'本机自动收发' if self.local_run_server else '监听端口 '+str(active_server.port)} · {text}"+(f"\n{state['error']}" if state['error'] else ''))

    def log(self,text):
        self.log_view.append_entry(datetime.now().strftime('%H:%M:%S'),text)

    def message(self,text):
        W.QMessageBox.information(self,'USRP Studio',str(text))

    def select_output(self):
        path=W.QFileDialog.getExistingDirectory(self,'选择数据目录',self.output_dir.text())
        if path:self.output_dir.setText(path)

    def select_dll(self):
        path,_=W.QFileDialog.getOpenFileName(self,'选择64位NI驱动','','DLL (*.dll)')
        if path:self.dll_path.setText(path)

    def open_output(self):
        path=self.latest_output or self.capture_directory()
        if Path(path).is_dir():QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(Path(path).resolve())))
        else:self.message('输出目录尚未创建。')

    def closeEvent(self,event):
        if self.busy:
            event.ignore()
            self.message('正在导出数据，请在导出完成后关闭窗口。')
            return
        if self.simulation is not None:
            self.simulation.stop()
            self.simulation.thread.join(3)
            if self.simulation.thread.is_alive():
                event.ignore()
                self.message("模拟采集正在结束，请稍后关闭。")
                return
        self.closing=True
        if self.monitor:
            try:self.monitor.close()
            except Exception as exc:
                self.closing=False
                event.ignore()
                self.message(str(exc))
                return
            self.monitor=None
        if self.controller:
            self.controller.stop()
            if self.controller.thread:self.controller.thread.join(3)
        for server in (self.local_run_server,self.server):
            if server:
                try:server.close()
                except Exception:pass
        event.accept()
