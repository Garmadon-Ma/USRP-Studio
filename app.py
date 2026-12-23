"""Desktop application and headless transmitter worker entry point."""
import argparse
import json
from pathlib import Path
import signal
import threading
import sys
import traceback
import os


def startup_trace(message):
    if os.environ.get('USRP_STUDIO_TRACE')=='1':
        location=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
        with (location/'boot_trace.log').open('a',encoding='utf-8') as stream:
            stream.write(message+'\n')


def main():
    startup_trace('application entry')
    parser=argparse.ArgumentParser(description='USRP Studio')
    parser.add_argument('--agent',action='store_true',help='Run a headless transmitter worker')
    parser.add_argument('--backend',choices=['ni','simulation'],default='simulation')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--device',default='192.168.10.10')
    parser.add_argument('--antenna',default='TX1')
    parser.add_argument('--profile',type=Path,help='Connection profile; avoids putting the connection key in command history')
    parser.add_argument('--demo',action='store_true',help='Run an explicit local simulation sweep')
    parser.add_argument('--preview-receipt',type=Path,help='Open a saved capture receipt in the GUI without starting RF')
    parser.add_argument('--local-segments',type=Path,help='Browse a folder containing manifest.json')
    parser.add_argument('--infer-npy',type=Path,help='Open a local IQ file and run inference')
    parser.add_argument('--task',choices=['modulation','emitter','modulation_open','emitter_open'],default='modulation')
    parser.add_argument('--segment',type=int,help='One-based block number (default: middle)')
    parser.add_argument('--screenshot',type=Path)
    parser.add_argument('--quit-after',type=int,default=0,help='Quit GUI after this many milliseconds (verification only)')
    args=parser.parse_args()
    if (args.local_segments or args.infer_npy) and (args.agent or args.demo or args.preview_receipt):
        parser.error('Use offline IQ options separately from other run modes')
    if args.agent:
        from usrp_studio.network import TxWorker,WorkerServer
        if not args.profile:
            parser.error('--agent requires --profile with token, backend and device settings')
        profile=json.loads(args.profile.read_text(encoding='utf-8'))
        worker=TxWorker(backend=profile.get('backend',args.backend),device=profile.get('tx_device',args.device),
                        antenna=profile.get('tx_antenna',args.antenna),dll_path=profile.get('dll_path') or None)
        server=WorkerServer(worker,profile.get('listen_host',args.host),profile.get('listen_port',args.port),profile['token']).start()
        stopped=threading.Event()
        signal.signal(signal.SIGINT,lambda *_:stopped.set())
        signal.signal(signal.SIGTERM,lambda *_:stopped.set())
        print(json.dumps({'listening':server.port,'backend':worker.backend,'device':worker.device}))
        try:stopped.wait()
        finally:server.close()
        return
    from usrp_studio import qt_compat
    from PySide6 import QtCore,QtGui,QtWidgets
    startup_trace('Qt modules imported')
    from usrp_studio.gui import MainWindow
    startup_trace('GUI imported')
    app=QtWidgets.QApplication([])
    startup_trace('QApplication created')
    qt_compat.configure_fonts()
    app.setApplicationName('USRP Studio')
    app.setOrganizationName('USRP Studio')
    app.setStyle('Fusion')
    app.setFont(QtGui.QFont('Microsoft YaHei',9))
    window=MainWindow()
    if args.preview_receipt:
        receipt=json.loads(args.preview_receipt.read_text(encoding='utf-8-sig'))
        if receipt.get('status')!='success':
            raise ValueError('Only a successful capture receipt can be previewed')
        name=receipt['metadata']['baseband_filename']
        if Path(name).name!=name:
            raise ValueError('Invalid capture filename')
        for panel in window.exports.values():
            panel['source'].setText(str(args.preview_receipt.resolve().parent/name))
        window.preview_file(task=receipt['task'])
    startup_trace('MainWindow created')
    if app.platformName()!='offscreen':
        area=app.primaryScreen().availableGeometry()
        window.setMinimumSize(min(1080,area.width()-40),min(700,area.height()-60))
        window.resize(min(1480,area.width()-60),min(970,area.height()-70))
    window.showMaximized()
    if args.local_segments:
        folder=args.local_segments.resolve()
        if not (folder/'manifest.json').is_file():
            parser.error('Expected a directory containing manifest.json')
        window.segments.root=folder
        window.local_button.click()
        if args.segment is not None:
            if not 1 <= args.segment <= window.segments.index.maximum():
                parser.error('Block number out of range')
            window.segments.index.setValue(args.segment)
    if args.infer_npy:
        window.open_inference(args.infer_npy.resolve(),args.segment)
        page=window.inference_page
        page.task.setCurrentIndex(page.task.findData(args.task))
        if page.run.isEnabled():
            page.classify()
    startup_trace('MainWindow shown')
    if args.demo:
        QtCore.QTimer.singleShot(250,window.run_demo)
    if args.screenshot:
        def save():
            args.screenshot.parent.mkdir(parents=True,exist_ok=True)
            if not window.grab().save(str(args.screenshot)):
                raise RuntimeError('Screenshot save failed')
        QtCore.QTimer.singleShot(3500 if args.demo else 900,save)
    if args.quit_after:
        QtCore.QTimer.singleShot(args.quit_after,window.close)
    raise SystemExit(app.exec())


if __name__=='__main__':
    try:
        main()
    except Exception:
        location=Path(sys.executable).parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
        (location/'startup_error.log').write_text(traceback.format_exc(),encoding='utf-8')
        raise
