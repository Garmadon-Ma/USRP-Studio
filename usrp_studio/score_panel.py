"""Score display shared by both open-set tasks."""
import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets as W
from scipy.ndimage import gaussian_filter1d


def score_text(value):
    """Show small differences near 1 without implying certainty after rounding."""
    if .999999 < value < 1:
        return ">0.999999"
    return f"{value:.6f}"


def smooth_density(values):
    """Gaussian KDE with reflection at both boundaries of the probability axis."""
    xs=np.asarray(values,dtype=np.float64)
    bins,edges=np.histogram(xs,bins=768,range=(0.,1.))
    dx=edges[1]-edges[0]
    width=max(float(np.std(xs))*1.35*len(xs)**(-.2),.012)
    density=gaussian_filter1d(bins.astype(float),width/dx,mode='reflect')
    return (edges[:-1]+edges[1:])/2, density/(density.sum()*dx)


class ScorePanel(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("Row")
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.setSpacing(5)
        line = W.QHBoxLayout()
        line.addStretch()
        self.id_label = W.QLabel("已知类")
        self.id_label.setStyleSheet("color:#bca2e5;font-size:12px;")
        self.current = W.QLabel()
        self.current.setStyleSheet("color:#ff8185;font-size:12px;")
        self.cutoff = W.QLabel()
        self.cutoff.setObjectName("Muted")
        line.setSpacing(12)
        for w in (self.id_label, self.current, self.cutoff):
            line.addWidget(w)
        line.addStretch()
        layout.addLayout(line)
        self.plot = pg.PlotWidget(background="#242424")
        self.plot.setStyleSheet("QGraphicsView {border:0;padding:0;}")
        self.plot.setMinimumSize(160,105)
        self.plot.setMenuEnabled(False)
        self.plot.hideButtons()
        self.plot.setMouseEnabled(x=False,y=False)
        self.plot.hideAxis("left")
        axis = self.plot.getAxis("bottom")
        axis.setPen("#454545")
        axis.setTextPen("#b9b9bf")
        axis.enableAutoSIPrefix(False)
        layout.addWidget(self.plot,1)
        self.clear()

    def clear(self):
        self.plot.clear()
        self.plot.hideAxis("bottom")
        self.curve=None
        self.current.setText("当前 —")
        self.cutoff.setText("阈值 —")
        self.plot.setToolTip("")
        self.marker=None

    def draw(self, reference, score, cutoff):
        self.clear()
        self.plot.showAxis("bottom")
        grid,density=smooth_density(reference)
        peak=float(density.max())
        fill=QtGui.QLinearGradient(0,0,0,peak)
        fill.setColorAt(0,QtGui.QColor(128,100,183,16))
        fill.setColorAt(.45,QtGui.QColor(128,100,183,92))
        fill.setColorAt(1,QtGui.QColor(150,115,210,165))
        self.curve=self.plot.plot(grid,density,pen=pg.mkPen("#b69ade",width=2),
                                  fillLevel=0,brush=QtGui.QBrush(fill),antialias=True)
        self.plot.addItem(pg.InfiniteLine(cutoff,angle=90,pen=pg.mkPen("#bbbbc2",width=1,
            style=QtCore.Qt.PenStyle.DashLine)))
        self.marker=pg.InfiniteLine(score,angle=90,pen=pg.mkPen("#ff646b",width=2))
        self.plot.addItem(self.marker)
        self.plot.setXRange(-.032,1.032,padding=0)
        self.plot.setYRange(0,peak*1.11,padding=0)
        axis=self.plot.getAxis("bottom")
        axis.setTicks([[(i/5,f"{i/5:.1f}") for i in range(6)]])
        self.current.setText("当前 " + score_text(score))
        self.cutoff.setText("阈值 " + score_text(cutoff))
        self.plot.setToolTip(f"已知类验证集 {len(reference):,} 段 · 置信度 {score:.12g} · 阈值 {cutoff:.12g}")
        return score_text(score)
