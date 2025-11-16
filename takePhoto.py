import sys

from PIL import Image
import threading
import keyboard  # global hotkey
from manga_ocr import MangaOcr
from PyQt5 import QtCore, QtGui, QtWidgets

class SnipOverlay(QtWidgets.QWidget):
    captured = QtCore.pyqtSignal(QtGui.QPixmap)

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.Tool
        )
        self.setWindowState(QtCore.Qt.WindowFullScreen)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)

        self.begin = QtCore.QPoint()
        self.end = QtCore.QPoint()
        self.rubber_band = QtCore.QRect()

        # Ensure overlay grabs keyboard focus for ESC to work
        self.activateWindow()
        self.setFocus()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(0, 0, 0, 80))  # dim background

        if not self.rubber_band.isNull():
            pen = QtGui.QPen(QtCore.Qt.red, 2)
            painter.setPen(pen)
            painter.setBrush(QtCore.Qt.transparent)
            painter.drawRect(self.rubber_band)

    def mousePressEvent(self, event):
        self.begin = event.pos()
        self.end = event.pos()
        self.update()

    def mouseMoveEvent(self, event):
        self.end = event.pos()
        self.rubber_band = QtCore.QRect(self.begin, self.end).normalized()
        self.update()

    def mouseReleaseEvent(self, event):
        self.end = event.pos()
        self.rubber_band = QtCore.QRect(self.begin, self.end).normalized()

        screen = QtWidgets.QApplication.primaryScreen()
        if screen and not self.rubber_band.isNull():
            geo = screen.geometry()
            x = geo.x() + self.rubber_band.x()
            y = geo.y() + self.rubber_band.y()
            w = self.rubber_band.width()
            h = self.rubber_band.height()
            screenshot = screen.grabWindow(0, x, y, w, h)
            self.captured.emit(screenshot)

        self.close()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.close()


class SnipperApp(QtWidgets.QWidget):
    trigger_screenshot = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Screen Snipper")
        self.resize(200, 100)

        layout = QtWidgets.QVBoxLayout(self)
        btn = QtWidgets.QPushButton("Take Screenshot")
        btn.clicked.connect(self.launch_overlay)
        layout.addWidget(btn)

        # Remove the non-global QShortcut
        # self.shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+S"), self)
        # self.shortcut.activated.connect(self.launch_overlay)

        self.label = QtWidgets.QLabel("No capture yet")
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.label)

        self.ocr = MangaOcr()
        

        # Connect custom signal for thread-safe Qt slot triggering
        self.trigger_screenshot.connect(self.launch_overlay)

        # Start global hotkey listener in a thread
        threading.Thread(target=self._start_hotkey_listener, daemon=True).start()

    def launch_overlay(self):
        self.overlay = SnipOverlay()
        self.overlay.captured.connect(self.save_capture)
        self.overlay.show()

    def save_capture(self, pixmap: QtGui.QPixmap):
        import uuid, os
        os.makedirs('tmp', exist_ok=True)
        tmp_name = os.path.join('tmp', f'snip_{uuid.uuid4().hex}.png')
        pixmap.save(tmp_name)
        self.label.setText(f"Saved to: {tmp_name}")

        # OCR and print
        try:
            from PIL import Image
            image = Image.open(tmp_name)
            result = self.ocr(image)
            print("OCR Result:\n" + result)
            # Copy to clipboard
            QtWidgets.QApplication.clipboard().setText(result)
            self.label.setText(result + "\n(Text copied to clipboard)")
        except Exception as e:
            result = f"OCR ERROR: {e}"
            print(result)
            self.label.setText(result)
        
        # Delete image
        try:
            os.remove(tmp_name)
        except Exception as e:
            print(f"Error deleting tmp image: {e}")

    def _start_hotkey_listener(self):
        # This runs outside Qt thread, must use signal
        keyboard.add_hotkey('ctrl+shift+s', self.trigger_screenshot.emit)
        keyboard.wait()  # keep thread alive



if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    snipper = SnipperApp()
    snipper.show()
    sys.exit(app.exec_())