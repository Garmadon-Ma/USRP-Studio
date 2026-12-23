"""Soft charcoal workstation theme, built on MIT-licensed PyQtDarkTheme."""
import qdarktheme
from functools import lru_cache

STYLE = """
QWidget {font-family:'Microsoft YaHei UI';font-size:14px;font-weight:400;color:#dedee1;}
QWidget#Row,QWidget#BrandNames,QWidget#ChoiceSurface,QWidget#SignalViews {background:transparent;border:0;padding:0;}
QLabel {background:transparent;}
QMainWindow, QWidget#Workspace, QWidget#PageContent {background:#191919;}
QStackedWidget {background:transparent;border:0;padding:0;margin:0;}
QStackedWidget#Pages {background:#191919;border:0;padding:0;margin:0;}
QFrame#Sidebar {background:#202020;border:0;border-right:1px solid #353535;}
QFrame#Sidebar QLabel {background:transparent;color:#b0b0b0;}
QLabel#Brand {font-family:'Segoe UI';font-size:20px;font-weight:650;color:#e5e5e5;}
QLabel#BrandSub {font-size:10px;color:#b0b0b0;letter-spacing:2px;}
QLabel#SideSection {color:#8c8c8c;font-size:10px;letter-spacing:1px;}
QPushButton#Nav {background:transparent;border:0;padding:0;border-radius:11px;}
QPushButton#Nav:hover {background:#303030;color:#e5e5e5;}
QPushButton#Nav:checked {background:#303030;color:#d0b9ef;font-weight:600;}
QLabel#Title {font-size:22px;font-weight:600;color:#e5e5e5;}
QLabel#Subtitle {font-size:12px;color:#8c8c8c;}
QLabel#Eyebrow {font-size:10px;color:#8c8c8c;letter-spacing:1px;}
QFrame#Card {background:#242424;border:1px solid #353535;border-radius:14px;padding:0;}
QFrame#Inset {background:#292929;border:1px solid #353535;border-radius:10px;}
QLabel#CardTitle {font-size:14px;font-weight:600;color:#e5e5e5;}
QLabel#StatValue {font-size:22px;font-weight:500;color:#e5e5e5;}
QLabel#StatLabel {font-size:13px;color:#a4a4ab;}
QLabel#Muted {font-size:12px;color:#b0b0b0;}
QLabel#TaskTitle {font-size:17px;font-weight:500;color:#e5e5e5;}
QLabel#Pill {background:#332b3f;color:#d0b9ef;border:0;border-radius:12px;padding:6px 13px;font-size:11px;}
QLabel#Mode {background:#292929;color:#b0b0b0;border:0;border-radius:12px;padding:6px 13px;font-size:11px;}
QPushButton {background:#292929;border:1px solid #353535;border-radius:8px;padding:8px 14px;color:#b0b0b0;font-size:12px;}
QPushButton:hover {background:#303030;border-color:#484848;color:#e5e5e5;}
QPushButton:pressed {background:#303030;}
QPushButton:disabled {background:#292929;color:#777777;border-color:#353535;}
QPushButton#SlicePicker {background:#3c3347;color:#d0b9ef;border:0;border-radius:8px;font-size:14px;padding:9px 15px;}
QPushButton#SlicePicker:hover {background:#493b58;}
QPushButton#Primary, QPushButton#Teal {background:#8064b7;color:#fff;border:1px solid #8064b7;font-weight:600;padding:9px 18px;}
QPushButton#Primary:hover, QPushButton#Teal:hover {background:#9275c9;border-color:#9275c9;}
QPushButton#Primary:disabled, QPushButton#Teal:disabled {background:#3c3347;border-color:#3c3347;color:#292929;}
QPushButton#Danger {background:#35282c;border-color:#48373c;color:#c18e94;}
QPushButton#Danger:hover {background:#35282c;}
QPushButton#Segment {background:#292929;border:0;border-radius:8px;padding:9px 16px;color:#b0b0b0;font-size:14px;}
QPushButton#IconButton {background:transparent;border:0;border-radius:9px;padding:0;}
QPushButton#IconButton:hover {background:#303030;}
QPushButton#IconButton[primary=true] {background:#3c3347;}
QPushButton#Segment:checked {background:#3c3347;color:#d0b9ef;font-weight:600;}
QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox {background:#292929;border:1px solid #353535;border-radius:8px;padding:7px 10px;min-height:20px;selection-background-color:#3c3347;}
QLineEdit:focus,QSpinBox:focus,QDoubleSpinBox:focus,QComboBox:focus {border-color:#9275c9;background:#2d2932;color:#e5e5e5;}
QAbstractSpinBox QLineEdit,QAbstractSpinBox QLineEdit:focus,QComboBox QLineEdit,QComboBox QLineEdit:focus {background:transparent;border:0;padding:0;}
QComboBox QAbstractItemView {background:#292929;color:#e5e5e5;selection-background-color:#3c3347;selection-color:#e5e5e5;border:1px solid #484848;padding:5px;}
QComboBox QAbstractItemView::item {background:#292929;min-height:26px;}
QComboBox QAbstractItemView::item:selected {background:#3c3347;color:#e5e5e5;}
QCheckBox,QRadioButton {background:transparent;spacing:8px;padding:7px 2px;color:#b0b0b0;}
QCheckBox#ModulationOption {padding:1px 2px;}
QCheckBox::indicator,QRadioButton::indicator {width:18px;height:18px;}
QCheckBox:disabled,QRadioButton:disabled {color:#777777;}
QProgressBar {background:#292929;border:0;border-radius:4px;min-height:6px;max-height:6px;}
QProgressBar::chunk {background:#8064b7;border-radius:4px;}
QTableView {border:0;background:#242424;alternate-background-color:#292929;gridline-color:#353535;selection-background-color:#332b3f;selection-color:#e5e5e5;outline:0;}
QTableView::item {background:#242424;padding:7px 9px;border-bottom:1px solid #353535;}
QTableView::item:alternate {background:#272727;}
QTableView::item:selected {background:#3b304c;color:#eeeeee;}
QHeaderView::section {background:#242424;color:#b0b0b0;border:0;padding:9px 8px;font-size:11px;font-weight:500;}
QTableView QHeaderView::section {background:#242424;color:#b0b0b0;border:0;padding:9px 8px;font-size:11px;}
QTableView#TaskTable {gridline-color:#3a3a3a;}
QTableView#TaskTable::item {border:0;}
QTableView#TaskTable QHeaderView::section {margin:0;border:0;border-right:1px solid #3a3a3a;border-bottom:1px solid #3a3a3a;}
QTableCornerButton::section {background:#242424;border:0;}
QTextEdit#ActivityLog {background:transparent;border:0;color:#8e8e96;font-size:12px;padding:0;}
QScrollArea {border:0;background:transparent;padding:0;margin:0;}
QScrollArea > QWidget#PageViewport {background:#191919;border:0;}
QScrollBar:vertical {width:7px;background:transparent;margin:3px;}
QScrollBar::handle:vertical {background:#484848;border-radius:3px;min-height:25px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QTabWidget::pane {border:0;}
QTabBar::tab {background:transparent;color:#b0b0b0;padding:10px 19px;}
QTabBar::tab:selected {color:#d0b9ef;border-bottom:2px solid #8064b7;}
QToolTip {background:#242424;color:#e5e5e5;border:1px solid #353535;padding:7px;}
QMessageBox {background:#1e1e1e;}
"""


@lru_cache(maxsize=1)
def stylesheet():
    return qdarktheme.load_stylesheet('dark',custom_colors={'primary':'#8064b7'})+'\n'+STYLE


def apply_palette(application):
    application.setPalette(qdarktheme.load_palette('dark',custom_colors={'primary':'#8064b7'}))
