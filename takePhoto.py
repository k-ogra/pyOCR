import sys
from PyQt5 import QtCore, QtGui, QtWidgets
import jaconv
import numpy as np
import re

from onnxruntime import InferenceSession
from PIL import Image
# import ctypes
# ctypes.WinDLL(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.0\bin\cublas64_12.dll") # should load without error
import threading
import keyboard  # global hotkey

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

        self.ocr = MangaOCR("C:/Users/kogur/Desktop/model.onnx", "C:/Users/kogur/Desktop/extensionTest/extension/vocab/vocab.txt")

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


class MangaOCR():
    def __init__(self, model_path: str, vocab_path: str):
        self.session = InferenceSession(model_path)

        self.vocab = self._load_vocab(vocab_path)

    def __call__(self, image: Image.Image) -> str:
        image = self._preprocess(image)
        token_ids = self._generate(image)
        text = self._decode(token_ids)
        # text = self._postprocess(text)

        return text

    def _load_vocab(self, vocab_file: str) -> list[str]:
        with open(vocab_file, "r", encoding="utf-8") as f:
            vocab = f.read().splitlines()

        return vocab

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        # convert to grayscale
        image = image.convert("L").convert("RGB")
        # resize
        image = image.resize((224, 224), resample=2)
        # rescale
        image = np.array(image, dtype=np.float32)
        image /= 255
        # normalize
        image = (image - 0.5) / 0.5
        # reshape from (224, 224, 3) to (3, 224, 224)
        image = image.transpose((2, 0, 1))
        # add batch size
        image = image[None]

        return image

    def _generate(self, image: np.ndarray) -> np.ndarray:
        token_ids = [2]

        for _ in range(300):
            [logits] = self.session.run(
                output_names=["logits"],
                input_feed={
                    "image": image,
                    "token_ids": np.array([token_ids]),
                },
            )

            token_id = logits[0, -1, :].argmax()
            token_ids.append(int(token_id))

            if token_id == 3:
                break

        return token_ids

    def _decode(self, token_ids: list[int]) -> str:
        text = ""

        for token_id in token_ids:
            if token_id < 5:
                continue

            text += self.vocab[token_id]

        return text

    def _postprocess(self, text: str) -> str:
        text = "".join(text.split())
        text = text.replace("…", "...")
        text = re.sub("[・.]{2,}", lambda x: (x.end() - x.start()) * ".", text)
        text = jaconv.h2z(text, ascii=True, digit=True)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    snipper = SnipperApp()
    snipper.show()
    sys.exit(app.exec_())