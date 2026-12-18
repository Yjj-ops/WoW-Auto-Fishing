# -*- coding: utf-8 -*-
"""WoW Auto Fishing - visual bobber detector (Windows).

Uses DXcam/Desktop Duplication for screen capture and OpenCV for motion analysis.
The user selects a region around the bobber. F8 toggles monitoring.
"""
import sys
import time
import ctypes
from collections import deque
from pathlib import Path

import cv2
import dxcam
import numpy as np
import pyautogui

from PySide6.QtCore import Qt, QTimer, QRect
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QFormLayout, QDoubleSpinBox, QSpinBox, QGroupBox,
    QMessageBox
)

APP_NAME = "WoW Auto Fishing - Visual"
CAPTURE_FPS = 30
PREVIEW_W = 900
PREVIEW_H = 506
pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True


class FramePreview(QLabel):
    """Aspect-preserving preview with drag-to-select ROI."""
    def __init__(self):
        super().__init__("启动画面预览后，在此处框选鱼漂和周围少量水面")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setStyleSheet("background:#15191f;color:#d7dde5;border:1px solid #46505d;")
        self.frame_size = None
        self.pixmap_frame = None
        self.roi = None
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
        scaled = self.pixmap_frame.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation
        )
        self.setPixmap(scaled)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        bounds = self.image_rect()
        if self.roi and self.frame_size and bounds.width() > 0:
            fw, fh = self.frame_size
            x, y, w, h = self.roi
            r = QRect(
                bounds.x() + round(x * bounds.width() / fw),
                bounds.y() + round(y * bounds.height() / fh),
                round(w * bounds.width() / fw),
                round(h * bounds.height() / fh)
            )
            p.setPen(QPen(QColor(40, 230, 130), 2))
            p.drawRect(r)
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
        if rect.width() >= 10 and rect.height() >= 10 and bounds.width() > 0:
            fw, fh = self.frame_size
            x = round((rect.x() - bounds.x()) * fw / bounds.width())
            y = round((rect.y() - bounds.y()) * fh / bounds.height())
            w = round(rect.width() * fw / bounds.width())
            h = round(rect.height() * fh / bounds.height())
            roi = (max(0, x), max(0, y), min(w, fw - x), min(h, fh - y))
            if roi[2] > 0 and roi[3] > 0:
                self.roi = roi
                if self.roi_callback:
                    self.roi_callback(roi)
        self.selecting = False
        self.drag_start = self.drag_end = None
        self.unsetCursor()
        self.update()


class DXGICapture:
    def __init__(self):
        self.camera = None

    def start(self):
        if self.camera is not None:
            return
        self.camera = dxcam.create(output_idx=0, output_color="BGR")
        if self.camera is None:
            raise RuntimeError("DXcam 初始化失败。请检查显卡驱动和屏幕捕获权限。")
        self.camera.start(target_fps=CAPTURE_FPS, video_mode=True)

    def read(self):
        if self.camera is None:
            return None
        return self.camera.get_latest_frame()

    def stop(self):
        if self.camera is not None:
            try:
                self.camera.stop()
                self.camera.release()
            except Exception:
                pass
            self.camera = None


class BobberMotionDetector:
    """Detect abrupt local visual changes against recent ambient-water motion."""
    def __init__(self):
        self.roi = None
        self.previous = None
        self.reference = None
        self.recent_scores = deque(maxlen=90)
        self.recent_hits = deque(maxlen=5)
        self.last_score = 0.0
        self.last_threshold = 0.0
        self.last_motion = 0.0

    def set_roi(self, roi):
        self.roi = roi
        self.reset()

    def reset(self):
        self.previous = None
        self.reference = None
        self.recent_scores.clear()
        self.recent_hits.clear()
        self.last_score = self.last_threshold = self.last_motion = 0.0

    def process(self, frame, sensitivity, confirm_count):
        if frame is None or self.roi is None:
            return False
        x, y, w, h = self.roi
        fh, fw = frame.shape[:2]
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))
        crop = frame[y:y+h, x:x+w]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (160, 100), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        if self.previous is None:
            self.previous = gray
            self.reference = gray.astype(np.float32)
            return False

        diff = cv2.absdiff(gray, self.previous)
        ref_u8 = np.clip(self.reference, 0, 255).astype(np.uint8)
        ref_diff = cv2.absdiff(gray, ref_u8)
        motion = float(np.mean(diff > 16))
        scene_change = float(np.mean(ref_diff > 22))
        mean_delta = float(np.mean(diff)) / 255.0
        score = 0.62 * motion + 0.25 * scene_change + 0.13 * mean_delta

        # Estimate normal water animation noise from recent observations.
        if len(self.recent_scores) >= 12:
            values = np.asarray(self.recent_scores, dtype=np.float32)
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median))) + 0.0005
            threshold = max(0.035, median + max(0.018, 3.0 * mad))
        else:
            threshold = 0.055
        # Lower sensitivity reduces the trigger threshold.
        threshold *= (0.65 + sensitivity * 0.9)

        self.last_score = score
        self.last_threshold = threshold
        self.last_motion = motion
        hit = score >= threshold and motion >= 0.025
        self.recent_hits.append(1 if hit else 0)

        # Slowly adapt the reference only during relatively calm frames.
        if motion < 0.035:
            self.reference = 0.992 * self.reference + 0.008 * gray.astype(np.float32)
        # Do not let a bite spike immediately raise its own baseline.
        if not hit:
            self.recent_scores.append(score)
        self.previous = gray

        needed = max(2, min(5, int(confirm_count)))
        return sum(self.recent_hits) >= needed


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("魔兽世界自动钓鱼 - 视觉识别版")
        self.resize(980, 790)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)

        self.capture = DXGICapture()
        self.detector = BobberMotionDetector()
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

        buttons = QHBoxLayout()
        self.preview_button = QPushButton("启动画面预览")
        self.select_button = QPushButton("框选鱼漂区域")
        self.select_button.setEnabled(False)
        self.start_button = QPushButton("开始自动钓鱼")
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        for b in (self.preview_button, self.select_button, self.start_button, self.stop_button):
            b.setMinimumHeight(34)
            buttons.addWidget(b)
        root.addLayout(buttons)

        group = QGroupBox("识别和抛竿设置")
        form = QFormLayout(group)
        self.sensitivity = QDoubleSpinBox()
        self.sensitivity.setRange(0.10, 1.00)
        self.sensitivity.setSingleStep(0.05)
        self.sensitivity.setValue(0.40)
        self.confirm_frames = QSpinBox()
        self.confirm_frames.setRange(2, 5)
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
        form.addRow("灵敏度（低一些更敏感）", self.sensitivity)
        form.addRow("连续确认次数", self.confirm_frames)
        form.addRow("起杆后重新抛竿等待（秒）", self.recast_delay)
        form.addRow("每轮最短冷却（秒）", self.cooldown)
        form.addRow("抛竿后等待鱼漂稳定（秒）", self.cast_settle)
        root.addWidget(group)

        self.status = QLabel("状态：待机。先启动预览并确认能看到游戏画面。")
        self.roi_status = QLabel("鱼漂区域：未设置")
        self.metrics = QLabel("变化分数：—    动态阈值：—    区域运动：—")
        self.hint = QLabel(
            "使用方法：游戏中先手动抛竿 → 启动画面预览 → 框选鱼漂及周围少量水面 → "
            "先观察识别分数 → 开始监测。F8 可开始/停止。独占全屏下本窗口可能被游戏遮挡。"
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#7d8794;")
        root.addWidget(self.status)
        root.addWidget(self.roi_status)
        root.addWidget(self.metrics)
        root.addWidget(self.hint)

        self.preview_button.clicked.connect(self.toggle_preview)
        self.select_button.clicked.connect(self.begin_roi)
        self.start_button.clicked.connect(self.start_fishing)
        self.stop_button.clicked.connect(self.stop_fishing)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(max(15, int(1000 / CAPTURE_FPS)))

        self.hotkey_timer = QTimer(self)
        self.hotkey_timer.timeout.connect(self.check_hotkey)
        self.hotkey_timer.start(80)

    def ensure_capture(self):
        if self.capture.camera is None:
            self.capture.start()

    def toggle_preview(self):
        if not self.previewing:
            try:
                self.ensure_capture()
                self.previewing = True
                self.preview_button.setText("停止画面预览")
                self.select_button.setEnabled(True)
                self.status.setText("状态：画面预览已启动。请确认不是黑屏。")
            except Exception as exc:
                QMessageBox.critical(self, "屏幕捕获失败", str(exc))
        elif not self.running:
            self.previewing = False
            self.preview_button.setText("启动画面预览")
            self.select_button.setEnabled(False)
            self.capture.stop()
            self.status.setText("状态：预览已停止。")

    def tick(self):
        if self.capture.camera is None:
            return
        frame = self.capture.read()
        if frame is None:
            return
        self.latest_frame = frame
        if self.previewing and self.isVisible():
            self.preview.set_frame(frame)
        if self.running and not self.cycle_busy and time.monotonic() >= self.next_arm_at:
            fired = self.detector.process(
                frame, self.sensitivity.value(), self.confirm_frames.value()
            )
            self.metrics.setText(
                f"变化分数：{self.detector.last_score:.3f}    "
                f"动态阈值：{self.detector.last_threshold:.3f}    "
                f"区域运动：{self.detector.last_motion:.3f}"
            )
            if fired:
                self.begin_reel_cycle()

    def begin_roi(self):
        if self.latest_frame is None:
            QMessageBox.information(self, "提示", "先启动预览并等待画面出现。")
            return
        self.preview.begin_selection()
        self.status.setText("状态：请在预览图上拖动鼠标，框选鱼漂和附近少量水面。")

    def on_roi_selected(self, roi):
        self.roi = roi
        self.detector.set_roi(roi)
        self.roi_status.setText(
            f"鱼漂区域：x={roi[0]}, y={roi[1]}, 宽={roi[2]}, 高={roi[3]}"
        )
        self.status.setText("状态：区域已设置。建议先观察鱼漂正常漂浮时的变化分数。")

    def start_fishing(self):
        if self.roi is None:
            QMessageBox.warning(self, "尚未框选鱼漂", "请先启动预览并框选鱼漂区域。")
            return
        try:
            self.ensure_capture()
        except Exception as exc:
            QMessageBox.critical(self, "屏幕捕获失败", str(exc))
            return
        self.running = True
        self.previewing = True
        self.detector.set_roi(self.roi)
        self.next_arm_at = time.monotonic() + self.cast_settle.value()
        self.cycle_busy = False
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.preview_button.setText("停止画面预览")
        self.status.setText("状态：已启动，等待鱼漂稳定后开始检测。")

    def stop_fishing(self):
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
        self.status.setText("状态：检测到鱼漂动态变化，正在起杆……")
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
                    self.stop_fishing()
                elif self.roi is not None:
                    self.start_fishing()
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
