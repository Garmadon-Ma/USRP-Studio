"""Windows font discovery fallback for offscreen verification."""
import os
from pathlib import Path

def configure_fonts():
    # Qt's offscreen platform does not discover Windows fonts in this runtime.
    # Load installed OS fonts without bundling or copying their font files.
    from PySide6.QtGui import QFontDatabase
    if not QFontDatabase.families() and os.name == 'nt':
        folder=Path(os.environ.get('WINDIR',r'C:\Windows'))/'Fonts'
        for name in ('msyh.ttc','msyhbd.ttc','segoeui.ttf','segoeuib.ttf','consola.ttf'):
            path=folder/name
            if path.is_file():QFontDatabase.addApplicationFont(str(path))
