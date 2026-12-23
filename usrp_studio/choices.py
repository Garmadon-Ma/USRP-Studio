"""Distinct controls for one active condition and a batch sweep."""
import math
import re
from PySide6 import QtCore, QtWidgets as W


class ConditionChoice(W.QStackedWidget):
    def __init__(self, items, columns=3):
        super().__init__()
        self.single={}
        self.multiple={}
        self.radio_group=W.QButtonGroup(self)
        self.radio_group.setExclusive(True)
        for kind in ('single','multiple'):
            page=W.QWidget()
            page.setObjectName('ChoiceSurface')
            layout=W.QGridLayout(page)
            layout.setContentsMargins(0,0,0,0)
            layout.setHorizontalSpacing(18)
            layout.setVerticalSpacing(2)
            target=self.single if kind=='single' else self.multiple
            for i,(value,text) in enumerate(items):
                control=W.QRadioButton(text) if kind=='single' else W.QCheckBox(text)
                control.setAccessibleName(text+('，单选' if kind=='single' else '，扫描条件，可多选'))
                if kind=='single':self.radio_group.addButton(control)
                target[value]=control
                layout.addWidget(control,i//columns,i%columns)
            self.addWidget(page)
        first=next(iter(self.single))
        self.single[first].setChecked(True)
        self.multiple[first].setChecked(True)

    @property
    def buttons(self):
        return self.single if self.currentIndex()==0 else self.multiple

    def values(self):
        return [value for value,button in self.buttons.items() if button.isChecked()]

    def configure(self, mode, values):
        self.setCurrentIndex(0 if mode=='single' else 1)
        selected=[value for value in values if value in self.buttons]
        if mode=='single':
            self.single[selected[0] if selected else next(iter(self.single))].setChecked(True)
        else:
            for value,button in self.multiple.items():button.setChecked(value in selected)


class DistanceChoice(W.QStackedWidget):
    edited=QtCore.Signal()

    def __init__(self):
        super().__init__()
        single=W.QWidget()
        single.setObjectName('ChoiceSurface')
        layout=W.QHBoxLayout(single);layout.setContentsMargins(0,0,0,0)
        self.single_spin=W.QDoubleSpinBox()
        self.single_spin.setRange(.001,10000)
        self.single_spin.setDecimals(3)
        self.single_spin.setSingleStep(.5)
        self.single_spin.setSuffix(' 米')
        self.single_spin.setValue(1)
        self.single_spin.setAccessibleName('收发距离，米，可输入')
        self.single_spin.editingFinished.connect(self.edited)
        layout.addWidget(self.single_spin,1)
        for distance in (1,5):
            button=W.QPushButton(f'{distance}米')
            button.setToolTip('快捷填入距离，仍可直接输入其他数值')
            button.clicked.connect(lambda checked=False,d=distance:self._preset(d))
            layout.addWidget(button)
        self.addWidget(single)
        multiple=W.QWidget()
        multiple.setObjectName('ChoiceSurface')
        layout=W.QHBoxLayout(multiple);layout.setContentsMargins(0,0,0,0)
        self.multiple_edit=W.QLineEdit('1, 5')
        self.multiple_edit.setPlaceholderText('多个距离，例如：1, 2.5, 5（米）')
        self.multiple_edit.setAccessibleName('扫描距离列表，米，用逗号分隔')
        self.multiple_edit.editingFinished.connect(self.edited)
        layout.addWidget(self.multiple_edit)
        self.addWidget(multiple)

    def _preset(self,distance):
        self.single_spin.setValue(distance)
        self.edited.emit()

    def values(self):
        if self.currentIndex()==0:
            values=[self.single_spin.value()]
        else:
            pieces=[p for p in re.split(r'[,，;；\s]+',self.multiple_edit.text().strip()) if p]
            if not pieces:raise ValueError('请输入至少一个扫描距离，单位为米。')
            try:values=[float(p) for p in pieces]
            except ValueError:raise ValueError('距离请输入数字，多个距离用逗号分隔，例如 1, 2.5, 5。') from None
        if any(not math.isfinite(v) or not .001<=v<=10000 for v in values):
            raise ValueError('距离须在0.001到10000米之间。')
        if len(set(values))!=len(values):raise ValueError('扫描距离不能重复。')
        return [int(v) if v.is_integer() else v for v in values]

    def configure(self,mode,values):
        self.setCurrentIndex(0 if mode=='single' else 1)
        if mode=='single':self.single_spin.setValue(values[0] if values else 1)
        else:self.multiple_edit.setText(', '.join(f'{v:g}' for v in values))
