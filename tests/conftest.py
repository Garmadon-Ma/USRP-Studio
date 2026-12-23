"""Load Qt before Anaconda's optional scientific DLLs during test collection."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from usrp_studio import qt_compat
from PySide6 import QtCore, QtGui, QtWidgets
