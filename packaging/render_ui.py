"""Render the real Qt views without opening radio sessions."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import sys,json,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from usrp_studio import qt_compat
from PySide6 import QtWidgets,QtGui
from usrp_studio.gui import MainWindow
app=QtWidgets.QApplication([]);qt_compat.configure_fonts();app.setStyle('Fusion')
app.setFont(QtGui.QFont('Microsoft YaHei',9))
window=MainWindow();window.resize(1480,960);window.show()
output=root/'previews'/'soft-ui';output.mkdir(exist_ok=True)
def save(name):
 for i in range(5):app.processEvents();time.sleep(.02)
 assert window.grab().save(str(output/name))
report=root/'verification_exe_capture_native.json'
if report.is_file():
 receipt_path=Path(json.loads(report.read_text(encoding='utf-8'))['capture_receipt'])
 receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
 window.npy_path.setText(str(receipt_path.parent/receipt['metadata']['baseband_filename']))
 window.analysis_rate.setValue(receipt['task']['rate']/1000)
 window.preview_file(task=receipt['task'])
save('dashboard.png')
window.switch_page(window.settings_index);save('single.png')
window.activateWindow()
window.carrier.setFocus();save('single-focused-carrier.png')
window.carrier.clearFocus()
window.distance_editor.rows[0]['distance'].setValue(2.5);save('single-custom-distance.png')
window.restore_standard();save('scan.png')
window.switch_page(window.devices_index);save('devices.png')
window.switch_page(window.data_index);save('data.png')
window.switch_page(window.dashboard_index)
window.close();print(str(output))
