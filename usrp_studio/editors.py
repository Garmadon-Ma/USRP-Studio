"""Compact condition editors for single captures and scans."""
import math
import re
from PySide6 import QtCore, QtWidgets as W
from .icons import IconButton
from .plan import hardware_rate


class CenteredDelegate(W.QStyledItemDelegate):
    def initStyleOption(self,option,index):
        super().initStyleOption(option,index)
        option.displayAlignment=QtCore.Qt.AlignmentFlag.AlignCenter


class CenteredCombo(W.QComboBox):
    """Use native non-editable combo behaviour and center the current value."""
    def __init__(self):
        super().__init__()
        self.setItemDelegate(CenteredDelegate(self))

    def paintEvent(self,event):
        opt=W.QStyleOptionComboBox()
        self.initStyleOption(opt)
        painter=W.QStylePainter(self)
        painter.drawComplexControl(W.QStyle.ComplexControl.CC_ComboBox,opt)
        field=self.style().subControlRect(W.QStyle.ComplexControl.CC_ComboBox,opt,
                                          W.QStyle.SubControl.SC_ComboBoxEditField,self)
        centered=field.adjusted(max(0,self.width()-field.right()-1-field.left()),0,0,0)
        if opt.fontMetrics.horizontalAdvance(opt.currentText)<=centered.width():field=centered
        text=opt.fontMetrics.elidedText(opt.currentText,QtCore.Qt.TextElideMode.ElideRight,field.width())
        painter.drawItemText(field,QtCore.Qt.AlignmentFlag.AlignCenter,opt.palette,self.isEnabled(),text,
                             opt.palette.ColorRole.Text)
        painter.end()


class ConditionChoice(W.QStackedWidget):
    def __init__(self,items,columns=3):
        super().__init__()
        self.single_combo=CenteredCombo()
        for value,text in items:self.single_combo.addItem(text,value)
        single=W.QWidget()
        single.setObjectName("ChoiceSurface")
        column=W.QVBoxLayout(single)
        column.setContentsMargins(0,0,0,0)
        self.single_combo.setFixedHeight(40)
        column.addWidget(self.single_combo)
        column.addStretch()
        self.addWidget(single)
        page=W.QWidget();page.setObjectName('ChoiceSurface')
        layout=W.QGridLayout(page);layout.setContentsMargins(0,0,0,0)
        layout.setHorizontalSpacing(16);layout.setVerticalSpacing(2)
        self.order=[]
        self.multiple={}
        for i,(value,text) in enumerate(items):
            control=W.QCheckBox(text)
            control.setObjectName("ModulationOption")
            self.multiple[value]=control
            layout.addWidget(control,i//columns,i%columns)
        self.addWidget(page)

    def values(self):
        if self.currentIndex()==0:return [self.single_combo.currentData()]
        order = dict.fromkeys([*self.order, *self.multiple])
        return [value for value in order if self.multiple[value].isChecked()]

    def configure(self,mode,values):
        self.order = list(values)
        self.setCurrentIndex(0 if mode=='single' else 1)
        # Reserve the larger editor height in both modes so the rate row stays put.
        self.setFixedHeight(max(self.single_combo.height(), self.widget(1).sizeHint().height()))
        if mode=='single':
            index=self.single_combo.findData(values[0] if values else None)
            if index>=0:self.single_combo.setCurrentIndex(index)
        else:
            for value,control in self.multiple.items():control.setChecked(value in values)


class RateInput(W.QStackedWidget):
    def __init__(self):
        super().__init__()
        self.single_spin=W.QDoubleSpinBox()
        self.single_spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.single_spin.setRange(.001,25000);self.single_spin.setDecimals(3)
        self.single_spin.setValue(400);self.single_spin.setSuffix(' kS/s')
        self.single_spin.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.single_spin.setAccessibleName('采样率，kS/s')
        self.addWidget(self.single_spin)
        self.multiple_edit=W.QLineEdit()
        self.multiple_edit.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.multiple_edit.setPlaceholderText('kS/s')
        self.multiple_edit.setAccessibleName('导入采样率，kS/s')
        self.multiple_edit.editingFinished.connect(self._format_rates)
        self.addWidget(self.multiple_edit)
        self.setFixedHeight(40)

    def values(self):
        if self.currentIndex()==0:values=[round(self.single_spin.value()*1000)]
        else:
            # Keep accepting existing bare S/s values and short inputs such as 20k, 1M.
            text=re.sub(r'(?<=\d)\s*([km]?)s/s\b',r'\1',self.multiple_edit.text(),flags=re.I)
            parts=[p for p in re.split(r'[,，;；\s]+',text.strip()) if p]
            values=[]
            for part in parts:
                match=re.fullmatch(r'(\d+(?:\.\d+)?)([kKmM]?)',part)
                if not match:raise ValueError('请输入采样率，如 20 kS/s、400k 或 1M。')
                number=float(match[1])*{'':1,'k':1000,'m':1000000}[match[2].lower()]
                if not number.is_integer():raise ValueError('采样率须为整数S/s。')
                values.append(int(number))
        if not values or len(set(values))!=len(values):raise ValueError('采样率不能为空或重复。')
        for value in values:hardware_rate(value)
        return values

    def configure(self,mode,values):
        self.setCurrentIndex(0 if mode=='single' else 1)
        if mode=='single':self.single_spin.setValue((values[0] if values else 400000)/1000)
        else:self._display_rates(values)

    def _display_rates(self,values):
        self.multiple_edit.setText(', '.join(f'{value/1000:.3f} kS/s' for value in values))
        self.multiple_edit.setCursorPosition(0)

    def _format_rates(self):
        if self.currentIndex()!=1:return
        try:values=self.values()
        except ValueError:return  # Keep invalid edits visible for correction.
        self._display_rates(values)


def number(value,minimum,maximum,decimals,suffix):
    widget=W.QDoubleSpinBox();widget.setDecimals(decimals)
    widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
    widget.setRange(minimum,maximum);widget.setValue(value);widget.setSuffix(suffix)
    widget.setButtonSymbols(W.QAbstractSpinBox.ButtonSymbols.NoButtons)
    widget.setMinimumWidth(82)
    return widget


class DistanceGainEditor(W.QWidget):
    def __init__(self):
        super().__init__();self.setObjectName('ChoiceSurface')
        self.mode='single';self.rows=[];self.calibration={}
        self.layout_box=W.QVBoxLayout(self);self.layout_box.setContentsMargins(0,0,0,0)
        self.layout_box.setSpacing(10)
        heading=W.QWidget();heading.setObjectName('Row');grid=W.QHBoxLayout(heading)
        grid.setContentsMargins(0,0,0,0);grid.setSpacing(10)
        for text in ('距离','发射增益','接收增益'):
            label=W.QLabel(text);label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(label,1)
        self.delete_heading=W.QWidget();self.delete_heading.setObjectName('Row');self.delete_heading.setFixedWidth(36)
        grid.addWidget(self.delete_heading);self.layout_box.addWidget(heading)
        self.add_button=IconButton('plus','添加距离',self._append_row)
        # Reserve two visible rows without letting longer plans resize the waveform card.
        body=W.QWidget()
        body.setObjectName('ChoiceSurface')
        self.rows_box=W.QVBoxLayout(body)
        self.rows_box.setContentsMargins(0,0,0,0)
        self.rows_box.setSizeConstraint(W.QLayout.SizeConstraint.SetMinAndMaxSize)
        self.rows_box.setSpacing(9)
        self.rows_box.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.scroll=W.QScrollArea()
        self.scroll.setFrameShape(W.QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFixedHeight(2*self.add_button.height()+self.rows_box.spacing())
        self.scroll.setWidget(body)
        self.layout_box.addWidget(self.scroll)
        self.layout_box.addWidget(self.add_button,0,QtCore.Qt.AlignmentFlag.AlignRight)
        self.configure('single',[1],{'1':{'tx':0,'rx':0}})

    def add_row(self,checked=False,*,distance=None,gains=None):
        if distance is None:distance=self.rows[-1]['distance'].value()+1 if self.rows else 1
        if gains is None:
            gains={role:self.rows[-1][role].value() if self.rows else 0 for role in ('tx','rx')}
        frame=W.QWidget();frame.setObjectName('Row');layout=W.QHBoxLayout(frame)
        layout.setContentsMargins(0,0,0,0);layout.setSpacing(10)
        controls={'distance':number(distance,.001,10000,3,' m'),
            'tx':number(gains.get('tx') or 0,0,30,1,' dB'),
            'rx':number(gains.get('rx') or 0,0,30,1,' dB'),'frame':frame}
        for key,name in (('distance','距离，米'),('tx','发射增益，dB'),('rx','接收增益，dB')):
            controls[key].setAccessibleName(name);layout.addWidget(controls[key],1)
        remove=IconButton('close','移除距离',lambda:self.remove_row(controls))
        controls['remove']=remove;layout.addWidget(remove)
        frame.setFixedHeight(remove.height())
        self.rows.append(controls);self.rows_box.addWidget(frame)

    def _append_row(self):
        self.add_row()
        frame=self.rows[-1]['frame']
        frame.show()
        self.rows_box.activate()
        self.scroll.ensureWidgetVisible(frame,0,0)

    def remove_row(self,controls):
        self.rows.remove(controls);self.rows_box.removeWidget(controls['frame']);controls['frame'].hide();controls['frame'].deleteLater()

    def values(self):
        values=[r['distance'].value() for r in self.rows]
        if not values:raise ValueError('请先添加距离与增益。')
        if any(not math.isfinite(v) or not .001<=v<=10000 for v in values):
            raise ValueError('距离须在0.001到10000米之间。')
        if len(set(values))!=len(values):raise ValueError('距离不能重复。')
        return [int(v) if v.is_integer() else v for v in values]

    def gains(self):
        for distance,controls in zip(self.values(),self.rows):
            self.calibration[f'{distance:g}']={role:controls[role].value() for role in ('tx','rx')}
        return dict(self.calibration)

    def configure(self,mode,distances,gains=None):
        self.calibration=dict(gains or {})
        self.mode=mode
        self.scroll.verticalScrollBar().setValue(0)
        for controls in self.rows:
            self.rows_box.removeWidget(controls['frame']);controls['frame'].hide();controls['frame'].deleteLater()
        self.rows=[]
        defaults=next(iter(self.calibration.values()),{'tx':0,'rx':0})
        for distance in distances:
            self.add_row(distance=distance,gains=self.calibration.get(f'{distance:g}',defaults))
