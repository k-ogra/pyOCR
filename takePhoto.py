import sys
import os
import json
import time
import ctypes
import torch
import threading
import requests
from ctypes import wintypes
from transformers import AutoTokenizer, AutoImageProcessor, AutoModelForImageTextToText
from PyQt5 import QtCore, QtGui, QtWidgets

ANKI_CONNECT_URL = "http://localhost:8765"

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
CONFIG_PATH = os.path.join(CONFIG_DIR, "settings.json")


def _load_config():
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _save_config(cfg):
    os.makedirs(CONFIG_DIR, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def _anki_call(action, timeout=5, **params):
    r = requests.post(
        ANKI_CONNECT_URL,
        json={"action": action, "version": 6, "params": params},
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data.get("result")


# --- Win32 global hotkey (replaces the `keyboard` library) ---
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
WM_HOTKEY = 0x0312
HOTKEY_ID = 1
VK_S = 0x53

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
_user32.RegisterHotKey.restype = wintypes.BOOL
_user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
_user32.UnregisterHotKey.restype = wintypes.BOOL


class HotkeyFilter(QtCore.QAbstractNativeEventFilter):
    def __init__(self, on_hotkey):
        super().__init__()
        self._on_hotkey = on_hotkey

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                self._on_hotkey()
                return True, 0
        return False, 0


class SnipOverlay(QtWidgets.QWidget):
    captured = QtCore.pyqtSignal(QtGui.QPixmap)
    preview_ready = QtCore.pyqtSignal(QtGui.QPixmap)

    def __init__(self, clean_full: QtGui.QPixmap):
        super().__init__()
        self.clean_full = clean_full
        self.setWindowFlags(
            QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.Tool
        )
        self.setWindowState(QtCore.Qt.WindowFullScreen)
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)

        self.begin = QtCore.QPoint()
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

        screenshot = None
        preview = None
        screen = QtWidgets.QApplication.primaryScreen()
        if screen and not self.rubber_band.isNull():
            geo = screen.geometry()
            x = geo.x() + self.rubber_band.x()
            y = geo.y() + self.rubber_band.y()
            w = self.rubber_band.width()
            h = self.rubber_band.height()
            screenshot = screen.grabWindow(0, x, y, w, h)

            if not self.clean_full.isNull():
                preview = QtGui.QPixmap(self.clean_full)
                painter = QtGui.QPainter(preview)
                painter.setPen(QtGui.QPen(QtCore.Qt.red, 4))
                painter.setBrush(QtCore.Qt.transparent)
                painter.drawRect(self.rubber_band)
                painter.end()
                img = preview.toImage().scaled(
                    640, 360,
                    QtCore.Qt.IgnoreAspectRatio,
                    QtCore.Qt.SmoothTransformation,
                )
                preview = QtGui.QPixmap.fromImage(img)

        # Close the dim overlay BEFORE firing the heavy work, so the user
        # immediately sees their desktop again while OCR runs in the background.
        self.close()
        QtWidgets.QApplication.processEvents()

        if preview is not None:
            self.preview_ready.emit(preview)
        if screenshot is not None:
            self.captured.emit(screenshot)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape:
            self.close()


class SnipperApp(QtWidgets.QWidget):
    trigger_screenshot = QtCore.pyqtSignal()
    _ocr_status = QtCore.pyqtSignal(str)
    _ocr_done = QtCore.pyqtSignal(str, bool)  # text, success
    _anki_status = QtCore.pyqtSignal(str, str)  # text, stylesheet
    _decks_loaded = QtCore.pyqtSignal(list)
    _models_loaded = QtCore.pyqtSignal(list)
    _fields_loaded = QtCore.pyqtSignal(list)
    _add_done = QtCore.pyqtSignal(str, str, bool)  # status text, stylesheet, success

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Screen Snipper")
        self.resize(600, 500)

        layout = QtWidgets.QVBoxLayout(self)
        btn = QtWidgets.QPushButton("Take Screenshot")
        btn.clicked.connect(self.launch_overlay)
        layout.addWidget(btn)

        # Remove the non-global QShortcut
        # self.shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Shift+S"), self)
        # self.shortcut.activated.connect(self.launch_overlay)

        self.label = QtWidgets.QLabel("No capture yet")
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)

        self.anki_label = QtWidgets.QLabel("")
        self.anki_label.setAlignment(QtCore.Qt.AlignCenter)
        self.anki_label.setWordWrap(True)
        layout.addWidget(self.anki_label)

        # --- Add Card to Anki panel ---
        self.add_group = QtWidgets.QGroupBox("Add Card to Anki")
        group_layout = QtWidgets.QVBoxLayout(self.add_group)

        # Row 1: deck + note type
        row1 = QtWidgets.QHBoxLayout()
        row1.addWidget(QtWidgets.QLabel("Deck:"))
        self.deck_combo = QtWidgets.QComboBox()
        row1.addWidget(self.deck_combo, stretch=1)
        row1.addWidget(QtWidgets.QLabel("Note type:"))
        self.model_combo = QtWidgets.QComboBox()
        row1.addWidget(self.model_combo, stretch=1)
        group_layout.addLayout(row1)

        # Row 2: auto-populate selectors
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("OCR → field:"))
        self.ocr_field_combo = QtWidgets.QComboBox()
        row2.addWidget(self.ocr_field_combo, stretch=1)
        row2.addWidget(QtWidgets.QLabel("Image → field:"))
        self.image_field_combo = QtWidgets.QComboBox()
        row2.addWidget(self.image_field_combo, stretch=1)
        group_layout.addLayout(row2)

        # Field inputs (rebuilt when note type changes)
        self.fields_form = QtWidgets.QFormLayout()
        self.field_inputs: dict = {}
        group_layout.addLayout(self.fields_form)

        self.add_button = QtWidgets.QPushButton("Add to Anki")
        self.add_button.clicked.connect(self._on_add_to_anki)
        group_layout.addWidget(self.add_button)

        self.add_status_label = QtWidgets.QLabel("")
        self.add_status_label.setAlignment(QtCore.Qt.AlignCenter)
        self.add_status_label.setWordWrap(True)
        group_layout.addWidget(self.add_status_label)

        layout.addWidget(self.add_group)

        self.preview_label = QtWidgets.QLabel()
        self.preview_label.setAlignment(QtCore.Qt.AlignCenter)

        self.preview_scroll = QtWidgets.QScrollArea()
        self.preview_scroll.setWidget(self.preview_label)
        self.preview_scroll.setWidgetResizable(False)
        self.preview_scroll.setAlignment(QtCore.Qt.AlignCenter)
        self.preview_scroll.setMinimumHeight(200)
        layout.addWidget(self.preview_scroll, stretch=1)
        self._preview_pixmap = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained("kha-white/manga-ocr-base")
        self.image_processor = AutoImageProcessor.from_pretrained("kha-white/manga-ocr-base", use_fast=True)
        self.model = AutoModelForImageTextToText.from_pretrained("kha-white/manga-ocr-base").to(self.device)
        

        # Connect custom signal for thread-safe Qt slot triggering
        self.trigger_screenshot.connect(self.launch_overlay)
        self._ocr_status.connect(self.label.setText)
        self._ocr_done.connect(self._on_ocr_done)
        self._anki_status.connect(self._set_anki_status)
        self._decks_loaded.connect(self._on_decks_loaded)
        self._models_loaded.connect(self._on_models_loaded)
        self._fields_loaded.connect(self._on_fields_loaded)
        self._add_done.connect(self._on_add_done)
        self.model_combo.currentTextChanged.connect(self._on_model_changed)

        self._config = _load_config()
        self._suspend_save = False
        self.deck_combo.currentTextChanged.connect(self._on_deck_changed)
        self.ocr_field_combo.currentTextChanged.connect(self._on_ocr_field_changed)
        self.image_field_combo.currentTextChanged.connect(self._on_image_field_changed)

        # Kick off background loading of deck + note-type lists.
        threading.Thread(target=self._load_decks_and_models, daemon=True).start()

        # Register Shift+S as a global hotkey via Win32 RegisterHotKey.
        # WM_HOTKEY arrives on the Qt main thread, no listener thread needed.
        self._hotkey_filter = HotkeyFilter(self.trigger_screenshot.emit)
        QtWidgets.QApplication.instance().installNativeEventFilter(self._hotkey_filter)
        if not _user32.RegisterHotKey(None, HOTKEY_ID, MOD_SHIFT, VK_S):
            err = ctypes.get_last_error()
            print(f"RegisterHotKey failed (error {err}); Shift+S hotkey unavailable")

    def closeEvent(self, event):
        _user32.UnregisterHotKey(None, HOTKEY_ID)
        super().closeEvent(event)

    def launch_overlay(self):
        screen = QtWidgets.QApplication.primaryScreen()
        clean_full = screen.grabWindow(0) if screen else QtGui.QPixmap()
        self.overlay = SnipOverlay(clean_full)
        self.overlay.captured.connect(self.save_capture)
        self.overlay.preview_ready.connect(self.show_preview)
        self.overlay.show()

    def show_preview(self, pixmap: QtGui.QPixmap):
        self._preview_pixmap = pixmap
        self.preview_label.setPixmap(pixmap)
        self.preview_label.adjustSize()

    def save_capture(self, pixmap: QtGui.QPixmap):
        import uuid, os
        os.makedirs('tmp', exist_ok=True)
        tmp_name = os.path.join('tmp', f'snip_{uuid.uuid4().hex}.png')
        pixmap.save(tmp_name)

        # Update GUI immediately, then run OCR + Anki in a background thread
        # so the UI stays responsive and the dim overlay isn't held on screen.
        self.label.setText("Running OCR...")
        self.anki_label.setText("")
        self.anki_label.setStyleSheet("color: gray;")
        threading.Thread(target=self._process_capture, args=(tmp_name,), daemon=True).start()

    def _process_capture(self, tmp_name: str):
        import os
        try:
            from PIL import Image
            image = Image.open(tmp_name).convert("RGB")
            pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values.to(self.device)
            generated_ids = self.model.generate(pixel_values)
            result = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            result = "".join(result.split())
            print("OCR Result:\n" + result)
            self._ocr_done.emit(result, True)
            self._check_anki(result)
        except Exception as e:
            err = f"OCR ERROR: {e}"
            print(err)
            self._ocr_done.emit(err, False)
            self._anki_status.emit("", "")
        finally:
            try:
                os.remove(tmp_name)
            except Exception as e:
                print(f"Error deleting tmp image: {e}")

    def _on_ocr_done(self, text: str, success: bool):
        if success:
            QtWidgets.QApplication.clipboard().setText(text)
            self.label.setText(text + "\n(Text copied to clipboard)")
            ocr_target = self.ocr_field_combo.currentText()
            if ocr_target and ocr_target in self.field_inputs:
                self.field_inputs[ocr_target].setText(text)
        else:
            self.label.setText(text)

    def _set_anki_status(self, text: str, stylesheet: str):
        self.anki_label.setText(text)
        self.anki_label.setStyleSheet(stylesheet)

    def _check_anki(self, text: str):
        text = "".join((text or "").split())
        if not text:
            self._anki_status.emit("", "")
            return

        # Escape Anki search special characters, then build a field-restricted query.
        escaped = text.replace("\\", "\\\\").replace('"', '\\"')
        fields = ["SentKanji", "Sentence", "Vocabulary-Kanji", "Vocabulary-Kana", "Front", "Back", "Target Word"]
        query = " OR ".join(f'"{f}:*{escaped}*"' for f in fields)

        self._anki_status.emit("Searching Anki...", "color: gray;")

        start = time.perf_counter()
        try:
            response = requests.post(
                ANKI_CONNECT_URL,
                json={"action": "findNotes", "version": 6, "params": {"query": query}},
                timeout=3,
            ).json()
        except requests.RequestException as e:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self._anki_status.emit(f"Anki not reachable: {e}  ({elapsed_ms:.0f} ms)", "color: gray;")
            return
        elapsed_ms = (time.perf_counter() - start) * 1000

        if response.get("error"):
            self._anki_status.emit(f"Anki error: {response['error']}  ({elapsed_ms:.0f} ms)", "color: gray;")
            return

        notes = response.get("result") or []
        if notes:
            self._anki_status.emit(
                f"FOUND in Anki ({len(notes)} card(s))  ({elapsed_ms:.0f} ms)",
                "color: green; font-weight: bold;",
            )
        else:
            self._anki_status.emit(
                f"NOT in Anki  ({elapsed_ms:.0f} ms)",
                "color: red; font-weight: bold;",
            )

    # --- Anki card creation ---

    def _load_decks_and_models(self):
        try:
            decks = _anki_call("deckNames") or []
            models = _anki_call("modelNames") or []
            self._decks_loaded.emit(sorted(decks))
            self._models_loaded.emit(sorted(models))
        except Exception as e:
            self._add_done.emit(f"Anki not reachable: {e}", "color: gray;", False)

    def _on_decks_loaded(self, decks: list):
        self._suspend_save = True
        try:
            self.deck_combo.clear()
            self.deck_combo.addItems(decks)
            saved = self._config.get("deck")
            if saved and saved in decks:
                self.deck_combo.setCurrentText(saved)
        finally:
            self._suspend_save = False

    def _on_models_loaded(self, models: list):
        self._suspend_save = True
        try:
            self.model_combo.clear()
            self.model_combo.addItems(models)
            saved = self._config.get("model")
            if saved and saved in models:
                self.model_combo.setCurrentText(saved)
        finally:
            self._suspend_save = False
        # Start exactly one field-load for the final selection.
        current = self.model_combo.currentText()
        if current:
            threading.Thread(target=self._load_fields, args=(current,), daemon=True).start()

    def _on_model_changed(self, model_name: str):
        if not model_name or self._suspend_save:
            return
        self._config["model"] = model_name
        _save_config(self._config)
        threading.Thread(target=self._load_fields, args=(model_name,), daemon=True).start()

    def _on_deck_changed(self, text: str):
        if self._suspend_save or not text:
            return
        self._config["deck"] = text
        _save_config(self._config)

    def _on_ocr_field_changed(self, text: str):
        self._save_fields_for_current_model()

    def _on_image_field_changed(self, text: str):
        self._save_fields_for_current_model()

    def _save_fields_for_current_model(self):
        if self._suspend_save:
            return
        model = self.model_combo.currentText()
        if not model:
            return
        ocr = self.ocr_field_combo.currentText()
        image = self.image_field_combo.currentText()
        by_model = self._config.setdefault("fields_by_model", {})
        by_model[model] = {"ocr": ocr, "image": image}
        _save_config(self._config)

    def _load_fields(self, model_name: str):
        try:
            fields = _anki_call("modelFieldNames", modelName=model_name) or []
            self._fields_loaded.emit(fields)
        except Exception as e:
            self._add_done.emit(f"Field load failed: {e}", "color: gray;", False)

    def _on_fields_loaded(self, fields: list):
        self._suspend_save = True
        try:
            # Clear existing field inputs.
            while self.fields_form.rowCount() > 0:
                self.fields_form.removeRow(0)
            self.field_inputs = {}

            for name in fields:
                line_edit = QtWidgets.QLineEdit()
                self.fields_form.addRow(name + ":", line_edit)
                self.field_inputs[name] = line_edit

            # Repopulate auto-populate dropdowns.
            prev_ocr = self.ocr_field_combo.currentText()
            prev_img = self.image_field_combo.currentText()
            self.ocr_field_combo.clear()
            self.image_field_combo.clear()
            self.ocr_field_combo.addItems(fields)
            self.image_field_combo.addItems(fields)

            # Saved per-note-type values win; then prior selection; then heuristic.
            model = self.model_combo.currentText()
            saved = (self._config.get("fields_by_model") or {}).get(model, {})
            saved_ocr = saved.get("ocr")
            saved_img = saved.get("image")

            ocr_pick = (saved_ocr if saved_ocr in fields else
                        prev_ocr if prev_ocr in fields else
                        self._first_match(fields, ["Sentence", "SentKanji", "Expression", "Front"]))
            img_pick = (saved_img if saved_img in fields else
                        prev_img if prev_img in fields else
                        self._first_match(fields, ["Image", "Picture", "Screenshot", "SentenceImage"]))
            if ocr_pick:
                self.ocr_field_combo.setCurrentText(ocr_pick)
            if img_pick:
                self.image_field_combo.setCurrentText(img_pick)
        finally:
            self._suspend_save = False

    @staticmethod
    def _first_match(fields: list, preferred: list):
        for p in preferred:
            if p in fields:
                return p
        return fields[0] if fields else ""

    def _on_add_to_anki(self):
        deck = self.deck_combo.currentText()
        model = self.model_combo.currentText()
        if not deck or not model:
            self.add_status_label.setText("Pick a deck and note type first.")
            self.add_status_label.setStyleSheet("color: gray;")
            return

        image_field = self.image_field_combo.currentText()
        fields_data = {name: w.text() for name, w in self.field_inputs.items()}
        preview = self._preview_pixmap

        self.add_button.setEnabled(False)
        self.add_status_label.setText("Adding...")
        self.add_status_label.setStyleSheet("color: gray;")

        threading.Thread(
            target=self._submit_card,
            args=(deck, model, fields_data, image_field, preview),
            daemon=True,
        ).start()

    def _submit_card(self, deck, model, fields_data, image_field, preview):
        try:
            if image_field and preview is not None and not preview.isNull():
                import uuid, base64
                buf = QtCore.QBuffer()
                buf.open(QtCore.QIODevice.WriteOnly)
                preview.save(buf, "PNG")
                png_bytes = bytes(buf.data())
                buf.close()
                b64 = base64.b64encode(png_bytes).decode("ascii")
                filename = f"snip_{uuid.uuid4().hex}.png"
                _anki_call("storeMediaFile", filename=filename, data=b64)
                existing = fields_data.get(image_field, "")
                fields_data[image_field] = (existing + f'<img src="{filename}">').strip()

            note_id = _anki_call(
                "addNote",
                note={
                    "deckName": deck,
                    "modelName": model,
                    "fields": fields_data,
                    "options": {"allowDuplicate": False},
                },
            )
            if note_id is None:
                self._add_done.emit("Add failed (duplicate or empty required field)", "color: red; font-weight: bold;", False)
            else:
                self._add_done.emit(f"Added! (note ID {note_id})", "color: green; font-weight: bold;", True)
        except Exception as e:
            self._add_done.emit(f"Add failed: {e}", "color: red; font-weight: bold;", False)

    def _on_add_done(self, status_text: str, stylesheet: str, success: bool):
        self.add_status_label.setText(status_text)
        self.add_status_label.setStyleSheet(stylesheet)
        self.add_button.setEnabled(True)
        if success:
            for w in self.field_inputs.values():
                w.clear()



if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    snipper = SnipperApp()
    snipper.show()
    sys.exit(app.exec_())