"""Small native vector icons; no icon font or external assets required."""
from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

PATHS={
    'prev':'<path d="m15 5-7 7 7 7"/>',
    'next':'<path d="m9 5 7 7-7 7"/>',
    'recognition':'<path d="M3 8V5a2 2 0 0 1 2-2h3m8 0h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M5 12h3l2-5 4 10 2-5h3"/>',
    'dashboard':'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    'settings':'<path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="2" fill="{bg}"/><circle cx="16" cy="12" r="2" fill="{bg}"/><circle cx="10" cy="18" r="2" fill="{bg}"/>',
    'plug':'<path d="M8 3v5m8-5v5M6 8h12v3a6 6 0 0 1-12 0V8zm6 9v4"/>',
    'folder':'<path d="M3 7V5a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V7z"/>',
    'play':'<path d="m8 4 12 8-12 8z"/>',
    'pause':'<path d="M8 5v14M16 5v14"/>',
    'stop':'<rect x="6" y="6" width="12" height="12" rx="2"/>',
    'eye':'<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    'import':'<path d="M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5"/>',
    'export':'<path d="M12 15V3m-5 5 5-5 5 5M4 16v5h16v-5"/>',
    'trash':'<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5m4-5v5"/>',
    'save':'<path d="M5 3h11l5 5v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2zM7 3v6h9V3M7 21v-8h10v8"/>',
    'success':'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    'failure':'<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6m0-6-6 6"/>',
    'check':'<path d="m5 12 4 4L19 6"/>',
    'plus':'<path d="M12 5v14M5 12h14"/>',
    'close':'<path d="m6 6 12 12M6 18 18 6"/>',
}


def icon(name):
    result=QtGui.QIcon()
    for state,color in ((QtGui.QIcon.State.Off,'#b8b8bd'),(QtGui.QIcon.State.On,'#d2c1f1')):
        color={'success':'#78c7a4','failure':'#dc8585'}.get(name,color)
        body=PATHS[name].replace('{bg}','#252525')
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
        pixmap=QtGui.QPixmap(48,48);pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter=QtGui.QPainter(pixmap)
        QtSvg.QSvgRenderer(svg.encode()).render(painter)
        painter.end()
        result.addPixmap(pixmap,QtGui.QIcon.Mode.Normal,state)
    return result


class IconButton(QtWidgets.QPushButton):
    def __init__(self,name,text,slot=None):
        super().__init__()
        self.base_icon=name
        self.setObjectName('IconButton')
        self.setFixedSize(36,36)
        self.setIconSize(QtCore.QSize(19,19))
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setText(text)
        if slot:self.clicked.connect(slot)

    def setText(self,text):
        self.setAccessibleName(text)
        self.setToolTip(text)
        name=self.base_icon
        if name=='pause' and ('继续' in text):name='play'
        if name=='eye' and ('停止' in text or '关闭未确认' in text):name='stop'
        self.setIcon(icon(name))
