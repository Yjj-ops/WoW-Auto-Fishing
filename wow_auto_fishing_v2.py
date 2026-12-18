# -*- coding: utf-8 -*-
"""WoW Auto Fishing - adaptive visual monitor.

DXcam desktop capture or OBS Virtual Camera (DirectShow) + OpenCV.
The user selects a broad fishing-water search region. The detector ranks
localized motion anomalies against surrounding water motion and tracks the
strongest candidate. Automatic key presses are OFF by default.
"""
import sys
import time
import ctypes
from collections import deque

import cv2
import dxcam
import numpy as np
import pyautogui

from PySide6.QtCore import Qt, QTimer, QRect
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFormLayout, QDoubleSpinBox, QSpinBox, QGroupBox,
    QMessageBox, QComboBox, QCheckBox
)

APP_NAME = "WoW Auto Fishing - Adaptive Visual"
CAPTURE_FPS = 30
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


class FramePreview(QLabel):
    """Aspect-preserving preview with broad search-region selection."""
    def __init__(self):
        super().__init__("启动画面预览后，框选鱼漂可能出现的整片水面区域")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background:#15191f;color:#d7dde5;border:1px solid #46505d;")
        self.frame_size = None
        self.pixmap_frame = None
        self.roi = None
        self.target = None
        self.selecting = False
        self.drag_start = None
        self.drag_end = None
        self.roi_callback = None

    def image_rect(self):
        if not self.frame_size:
            return QRect()
        fw, fh = self.frame_size
        scale = min(self.width() / fw, self.height() / fh)
        dw, dh = int(fw * scale), int(fh * scale)
        return QRect((self.width() - dw) // 2, (self.height() - dh) // 2, dw, dh)

    def set_frame(self, frame):
        h, w = frame.shape[:2]
        self.frame_size = (w, h)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.pixmap_frame = QPixmap.fromImage(qimg)
        self.setPixmap(self.pixmap_frame.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation))
        self.update()

    def _scaled_rect(self, box):
        bounds = self.image_rect()
        if not self.frame_size or bounds.width() <= 0:
            return QRect()
        fw, fh = self.frame_size
        x, y, w, h = box
        return QRect(bounds.x() + round(x * bounds.width() / fw),
                     bounds.y() + round(y * bounds.height() / fh),
                     max(1, round(w * bounds.width() / fw)),
                     max(1, round(h * bounds.height() / fh)))

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        if self.roi:
            p.setPen(QPen(QColor(40, 210, 130), 2))
            p.drawRect(self._scaled_rect(self.roi))
        if self.target:
            p.setPen(QPen(QColor(255, 190, 30), 2))
            p.drawRect(self._scaled_rect(self.target))
        if self.selecting and self.drag_start and self.drag_end:
            p.setPen(QPen(QColor(255, 190, 30), 2, Qt.PenStyle.DashLine))
            p.drawRect(QRect(self.drag_start, self.drag_end).normalized())
        p.end()

    def begin_selection(self):
        self.selecting = True
        self.drag_start = self.drag_end = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, event):
        if self.selecting and event.button() == Qt.MouseButton.LeftButton:
            self.drag_start = event.position().toPoint()
            self.drag_end = self.drag_start
            self.update()

    def mouseMoveEvent(self, event):
        if self.selecting and self.drag_start:
            self.drag_end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if not (self.selecting and self.drag_start and self.drag_end and self.frame_size):
            return
        bounds = self.image_rect()
        rect = QRect(self.drag_start, self.drag_end).normalized().intersected(bounds)
        if rect.width() >= 30 and rect.height() >= 30 and bounds.width() > 0:
            fw, fh = self.frame_size
            x = max(0, round((rect.x() - bounds.x()) * fw / bounds.width()))
            y = max(0, round((rect.y() - bounds.y()) * fh / bounds.height()))
            w = min(fw - x, round(rect.width() * fw / bounds.width()))
            h = min(fh - y, round(rect.height() * fh / bounds.height()))
            if w > 0 and h > 0 and self.roi_callback:
                self.roi_callback((x, y, w, h))
        self.selecting = False
        self.drag_start = self.drag_end = None
        self.unsetCursor()
        self.update()


class CaptureSource:
    def __init__(self):
        self.backend = "DXcam"
        self.camera = None
        self.obs = None
        self.obs_first_frame = None

    def start_dxcam(self):
        self.stop()
        self.camera = dxcam.create(output_idx=0, output_color="BGR")
        if self.camera is None:
            raise RuntimeError("DXcam 初始化失败。")
        self.camera.start(target_fps=CAPTURE_FPS, video_mode=True)
        self.backend = "DXcam"

    def start_obs(self, index, api_name):
        self.stop()
        api = cv2.CAP_DSHOW if api_name == "DirectShow" else cv2.CAP_MSMF
        cap = cv2.VideoCapture(int(index), api)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"无法打开摄像头设备 {index}（{api_name}）。"
                "请确认 OBS 虚拟摄像头已启动，且未被其他程序占用。")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1440)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # Read once immediately so a failed/black source is reported early.
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(
                f"设备 {index}（{api_name}）已打开，但没有输出视频帧。"
                "请检查 OBS 虚拟摄像头是否正在运行。")
        self.obs = cap
        self.backend = "OBS"
        self.obs_first_frame = frame

    def read(self):
        if self.backend == "DXcam" and self.camera is not None:
            return self.camera.get_latest_frame()
        if self.backend == "OBS" and self.obs is not None:
            if self.obs_first_frame is not None:
                frame = self.obs_first_frame
                self.obs_first_frame = None
                return frame
            ok, frame = self.obs.read()
            return frame if ok else None
        return None

    def stop(self):
        if self.camera is not None:
            try:
                self.camera.stop()
                self.camera.release()
            except Exception:
                pass
            self.camera = None
        if self.obs is not None:
            try:
                self.obs.release()
            except Exception:
                pass
            self.obs = None


class AdaptiveBobberDetector:
    """Find localized motion bursts inside a broad ROI and follow the candidate.

    This is a training-free heuristic, not a universal bobber classifier.
    It compares each local tile with the median motion of nearby water.
    """
    def __init__(self):
        self.roi = None
        self.previous = None
        self.noise_history = deque(maxlen=100)
        self.hit_history = deque(maxlen=6)
        self.target_box = None
        self.target_center = None
        self.last_score = 0.0
        self.last_threshold = 0.0
        self.last_motion = 0.0
        self.last_state = "等待画面"

    def set_roi(self, roi):
        self.roi = roi
        self.reset()

    def reset(self):
        self.previous = None
        self.noise_history.clear()
        self.hit_history.clear()
        self.target_box = None
        self.target_center = None
        self.last_score = self.last_threshold = self.last_motion = 0.0
        self.last_state = "建立水面基线"

    def process(self, frame, sensitivity, confirm_count):
        if frame is None or self.roi is None:
            return False
        x, y, w, h = self.roi
        fh, fw = frame.shape[:2]
        x, y = max(0, min(x, fw - 1)), max(0, min(y, fh - 1))
        w, h = max(1, min(w, fw - x)), max(1, min(h, fh - y))
        crop = frame[y:y+h, x:x+w]
        # Fixed processing size makes scoring independent of 2K/1080p input.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if self.previous is None:
            self.previous = gray
            self.last_state = "采集水面动态基线"
            return False

        diff = cv2.absdiff(gray, self.previous)
        _, mask = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
        # 10x10 tiles: small localized events remain visible without treating
        # the entire animated water surface as one large trigger region.
        tile_h, tile_w = 18, 32
        scores = []
        for gy in range(10):
            for gx in range(10):
                tile = mask[gy*tile_h:(gy+1)*tile_h, gx*tile_w:(gx+1)*tile_w]
                scores.append(float(np.mean(tile > 0)))
        arr = np.asarray(scores, dtype=np.float32)
        ambient = float(np.median(arr))
        spread = float(np.median(np.abs(arr - ambient))) + 0.001
        local_peak = float(np.max(arr))
        idx = int(np.argmax(arr))
        gy, gx = divmod(idx, 10)
        local_score = max(0.0, local_peak - ambient)
        threshold = max(0.045, ambient + max(0.025, 3.0 * spread))
        threshold *= (1.25 - 0.75 * float(sensitivity))
        self.last_score = local_score
        self.last_threshold = threshold
        self.last_motion = ambient
        candidate = local_peak >= threshold and local_score >= 0.035

        if candidate:
            # Convert the winning tile into source-frame coordinates.
            sx = x + int(gx * tile_w * w / 320)
            sy = y + int(gy * tile_h * h / 180)
            sw = max(18, int(tile_w * w / 320))
            sh = max(18, int(tile_h * h / 180))
            cx, cy = sx + sw // 2, sy + sh // 2
            if self.target_center is not None:
                # Prefer continuity; a distant unrelated splash is less likely
                # to replace a currently tracked bobber.
                oldx, oldy = self.target_center
                distance = ((cx-oldx)**2 + (cy-oldy)**2) ** 0.5
                if distance > max(100, min(w, h) * 0.35):
                    candidate = False
            if candidate:
                if self.target_center is not None:
                    oldx, oldy = self.target_center
                    cx, cy = int(0.65*oldx + 0.35*cx), int(0.65*oldy + 0.35*cy)
                self.target_center = (cx, cy)
                self.target_box = (max(x, cx-sw), max(y, cy-sh), min(sw*2, x+w-cx+sw), min(sh*2, y+h-cy+sh))
        self.hit_history.append(1 if candidate else 0)
        self.previous = gray

        if len(self.noise_history) < 12:
            self.noise_history.append(local_peak)
            self.last_state = "建立水面基线"
            return False
        if not candidate:
            self.noise_history.append(local_peak)
        needed = max(2, min(6, int(confirm_count)))
        confirmed = sum(self.hit_history) >= needed
        self.last_state = "疑似鱼漂动态" if candidate else ("追踪候选位置" if self.target_center else "搜索鱼漂")
        return confirmed

    def get_target_box(self):
        return self.target_box


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("魔兽世界自动钓鱼 - 自适应视觉版")
        self.resize(1020, 850)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.capture = CaptureSource()
        self.detector = AdaptiveBobberDetector()
        self.latest_frame = None
        self.roi = None
        self.previewing = False
        self.running = False
        self.cycle_busy = False
        self.next_arm_at = 0.0
        self.last_bite_at = 0.0
        self.f8_down = False

        root_widget = QWidget()
        self.setCentralWidget(root_widget)
        root = QVBoxLayout(root_widget)
        self.preview = FramePreview()
        self.preview.roi_callback = self.on_roi_selected
        root.addWidget(self.preview, 1)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("画面来源："))
        self.source_combo = QComboBox()
        self.source_combo.addItems(["DXcam 屏幕捕获", "OBS 虚拟摄像头"])
        source_row.addWidget(self.source_combo)
        source_row.addWidget(QLabel("摄像头设备："))
        self.obs_device_combo = QComboBox()
        self.obs_device_combo.addItem("先点击扫描摄像头", None)
        source_row.addWidget(self.obs_device_combo, 1)
        self.scan_camera_button = QPushButton("扫描摄像头")
        self.scan_camera_button.clicked.connect(self.scan_cameras)
        source_row.addWidget(self.scan_camera_button)
        root.addLayout(source_row)

        buttons = QHBoxLayout()
        self.preview_button = QPushButton("启动画面预览")
        self.select_button = QPushButton("框选水面搜索区域")
        self.select_button.setEnabled(False)
        self.start_button = QPushButton("开始监测")
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        for b in (self.preview_button, self.select_button, self.start_button, self.stop_button):
            b.setMinimumHeight(36)
            buttons.addWidget(b)
        root.addLayout(buttons)

        group = QGroupBox("识别与操作设置")
        form = QFormLayout(group)
        self.sensitivity = QDoubleSpinBox()
        self.sensitivity.setRange(0.10, 1.00)
        self.sensitivity.setSingleStep(0.05)
        self.sensitivity.setValue(0.55)
        self.confirm_frames = QSpinBox()
        self.confirm_frames.setRange(2, 6)
        self.confirm_frames.setValue(3)
        self.recast_delay = QDoubleSpinBox()
        self.recast_delay.setRange(0.5, 8.0)
        self.recast_delay.setSingleStep(0.1)
        self.recast_delay.setValue(2.0)
        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(3.0, 30.0)
        self.cooldown.setSingleStep(0.5)
        self.cooldown.setValue(6.0)
        self.cast_settle = QDoubleSpinBox()
        self.cast_settle.setRange(0.5, 10.0)
        self.cast_settle.setSingleStep(0.5)
        self.cast_settle.setValue(2.5)
        self.auto_key = QCheckBox("允许自动按空格起杆和重新抛竿（默认关闭，仅监测更安全）")
        self.auto_key.setChecked(False)
        form.addRow("灵敏度（越高越敏感）", self.sensitivity)
        form.addRow("连续确认帧数", self.confirm_frames)
        form.addRow("起杆后重新抛竿等待（秒）", self.recast_delay)
        form.addRow("每轮最短冷却（秒）", self.cooldown)
        form.addRow("抛竿后等待鱼漂稳定（秒）", self.cast_settle)
        form.addRow(self.auto_key)
        root.addWidget(group)

        self.status = QLabel("状态：待机。先启动预览，确认能看到游戏画面。")
        self.roi_status = QLabel("搜索区域：未设置")
        self.metrics = QLabel("局部变化分数：—    阈值：—    水面背景运动：—")
        self.hint = QLabel(
            "建议：框选鱼漂可能出现的整片水面（不要只框鱼漂）。先手动抛竿并观察预览；"
            "黄色框是算法当前锁定的动态候选，不代表已准确识别鱼漂。F8 开始/停止监测。"
            "OBS 模式需先在 OBS 启动虚拟摄像头，再点击“扫描摄像头”选择有画面的设备。"
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#7d8794;")
        root.addWidget(self.status)
        root.addWidget(self.roi_status)
        root.addWidget(self.metrics)
        root.addWidget(self.hint)

        self.preview_button.clicked.connect(self.toggle_preview)
        self.select_button.clicked.connect(self.begin_roi)
        self.start_button.clicked.connect(self.start_monitoring)
        self.stop_button.clicked.connect(self.stop_monitoring)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(max(20, int(1000 / CAPTURE_FPS)))
        self.hotkey_timer = QTimer(self)
        self.hotkey_timer.timeout.connect(self.check_hotkey)
        self.hotkey_timer.start(80)

    def ensure_capture(self):
        if self.capture.camera is not None or self.capture.obs is not None:
            return
        if self.source_combo.currentIndex() == 0:
            self.capture.start_dxcam()
        else:
            item = self.obs_device_combo.currentData()
            if not item:
                raise RuntimeError("请先点击“扫描摄像头”，再选择 OBS Virtual Camera 对应的设备。")
            index, api_name = item
            self.capture.start_obs(index, api_name)

    def scan_cameras(self):
        self.obs_device_combo.clear()
        self.obs_device_combo.addItem("正在扫描，请稍候…", None)
        QApplication.processEvents()
        found = []
        apis = [("DirectShow", cv2.CAP_DSHOW), ("Media Foundation", cv2.CAP_MSMF)]
        for api_name, api in apis:
            for index in range(10):
                cap = cv2.VideoCapture(index, api)
                if not cap.isOpened():
                    cap.release()
                    continue
                ok, frame = cap.read()
                if ok and frame is not None:
                    brightness = float(np.mean(frame))
                    note = "有画面" if brightness > 2.0 else "已打开但画面全黑"
                    found.append((index, api_name, note))
                else:
                    found.append((index, api_name, "已打开但未读到画面"))
                cap.release()
        self.obs_device_combo.clear()
        if not found:
            self.obs_device_combo.addItem("未发现可读取的摄像头", None)
            QMessageBox.warning(
                self, "扫描结果",
                "没有发现可读取的摄像头设备。请确认 OBS 虚拟摄像头已启动。"
                "如果仍无设备，可能是 OBS 虚拟摄像头驱动未正确注册。")
            return
        for index, api_name, note in found:
            self.obs_device_combo.addItem(
                f"设备 {index} / {api_name}（{note}）",
                (index, api_name))
        QMessageBox.information(
            self, "扫描完成",
            "扫描到以下设备。优先选择标注“有画面”的项目；"
            "如果同一编号出现两次，优先尝试 DirectShow。")

    def toggle_preview(self):
        if not self.previewing:
            try:
                self.ensure_capture()
                self.previewing = True
                self.preview_button.setText("停止画面预览")
                self.select_button.setEnabled(True)
                self.status.setText("状态：预览已启动，请确认画面清晰且不是黑屏。")
            except Exception as exc:
                QMessageBox.critical(self, "画面采集失败", str(exc))
        elif not self.running:
            self.previewing = False
            self.preview_button.setText("启动画面预览")
            self.select_button.setEnabled(False)
            self.capture.stop()
            self.status.setText("状态：预览已停止。")

    def tick(self):
        if self.capture.camera is None and self.capture.obs is None:
            return
        frame = self.capture.read()
        if frame is None:
            return
        self.latest_frame = frame
        if self.previewing and self.isVisible():
            self.preview.roi = self.roi
            self.preview.target = self.detector.get_target_box()
            self.preview.set_frame(frame)
        if self.running and not self.cycle_busy and time.monotonic() >= self.next_arm_at:
            fired = self.detector.process(frame, self.sensitivity.value(), self.confirm_frames.value())
            self.metrics.setText(
                f"局部变化分数：{self.detector.last_score:.3f}    "
                f"阈值：{self.detector.last_threshold:.3f}    "
                f"水面背景运动：{self.detector.last_motion:.3f}    "
                f"状态：{self.detector.last_state}"
            )
            if fired:
                if self.auto_key.isChecked():
                    self.begin_reel_cycle()
                else:
                    self.status.setText("状态：检测到连续动态候选（仅监测，未发送按键）。")

    def begin_roi(self):
        if self.latest_frame is None:
            QMessageBox.information(self, "提示", "先启动预览并等待画面出现。")
            return
        self.preview.begin_selection()
        self.status.setText("状态：请框选鱼漂可能出现的整片水面区域。")

    def on_roi_selected(self, roi):
        self.roi = roi
        self.detector.set_roi(roi)
        self.roi_status.setText(f"搜索区域：x={roi[0]}, y={roi[1]}, 宽={roi[2]}, 高={roi[3]}")
        self.status.setText("状态：搜索区域已设置。先观察鱼漂正常漂浮时的动态分数。")

    def start_monitoring(self):
        if self.roi is None:
            QMessageBox.warning(self, "尚未设置区域", "请先启动预览并框选水面搜索区域。")
            return
        try:
            self.ensure_capture()
        except Exception as exc:
            QMessageBox.critical(self, "画面采集失败", str(exc))
            return
        self.running = True
        self.previewing = True
        self.detector.set_roi(self.roi)
        self.next_arm_at = time.monotonic() + self.cast_settle.value()
        self.cycle_busy = False
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.preview_button.setText("停止画面预览")
        mode = "自动按键已启用" if self.auto_key.isChecked() else "仅监测模式"
        self.status.setText(f"状态：已启动（{mode}），正在建立水面基线。")

    def stop_monitoring(self):
        self.running = False
        self.cycle_busy = False
        self.detector.reset()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.status.setText("状态：已停止。")
        if not self.previewing:
            self.capture.stop()

    def begin_reel_cycle(self):
        now = time.monotonic()
        if now - self.last_bite_at < self.cooldown.value():
            return
        self.last_bite_at = now
        self.cycle_busy = True
        self.status.setText("状态：检测到候选动态，正在起杆……")
        try:
            pyautogui.press("space")
        except Exception as exc:
            self.cycle_busy = False
            self.status.setText(f"按键失败：{exc}")
            return
        QTimer.singleShot(int(self.recast_delay.value() * 1000), self.cast_again)

    def cast_again(self):
        if not self.running:
            self.cycle_busy = False
            return
        try:
            pyautogui.press("space")
            self.detector.reset()
            self.next_arm_at = time.monotonic() + self.cast_settle.value()
            self.status.setText("状态：已重新抛竿，等待鱼漂稳定。")
        except Exception as exc:
            self.status.setText(f"重新抛竿失败：{exc}")
        self.cycle_busy = False

    def check_hotkey(self):
        try:
            down = bool(ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000)
            if down and not self.f8_down:
                if self.running:
                    self.stop_monitoring()
                elif self.roi is not None:
                    self.start_monitoring()
            self.f8_down = down
        except Exception:
            pass

    def closeEvent(self, event):
        self.running = False
        self.timer.stop()
        self.hotkey_timer.stop()
        self.capture.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
