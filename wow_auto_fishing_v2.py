
import sys
import time
import threading
import ctypes
from collections import deque
from pathlib import Path

import numpy as np
import soundcard as sc

from PySide6.QtCore import Qt, Signal, QThread, QPoint, QTimer
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QDoubleSpinBox, QMessageBox,
    QGroupBox, QFrame, QCheckBox
)

import pyautogui


# ============================================================
# 1. 基础配置
# ============================================================

APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)

TARGET_SR = 16000
AUDIO_SAMPLE_RATE = 48000
BLOCK_FRAMES = 2048


# ============================================================
# 2. 音频设备
# ============================================================

def get_loopback():
    """获取默认播放设备的系统回环录音设备。"""

    speaker = sc.default_speaker()

    if speaker is None:
        raise RuntimeError(
            "没有找到默认播放设备，请先连接并启用扬声器或耳机。"
        )

    mic = sc.get_microphone(
        id=str(speaker.name),
        include_loopback=True
    )

    if mic is None:
        raise RuntimeError("无法打开系统回环音频设备。")

    return mic


# ============================================================
# 3. 自适应音频突发检测
# ============================================================

class AudioWorker(QThread):
    status = Signal(str)
    level = Signal(float)
    detected = Signal(float)
    failed = Signal(str)

    def __init__(self, sensitivity, sound_threshold_db, cooldown, second_delay, monitor_only):
        super().__init__()
        self.sensitivity = int(sensitivity)
        self.sound_threshold_db = float(sound_threshold_db)
        self.cooldown = float(cooldown)
        self.second_delay = float(second_delay)
        self.monitor_only = bool(monitor_only)
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    @staticmethod
    def _features(chunk, previous_spectrum):
        x = np.asarray(chunk, dtype=np.float32)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        db = 20.0 * np.log10(rms + 1e-8)
        spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)).astype(np.float32)))
        spectrum = np.log1p(spectrum)
        if previous_spectrum is None or len(previous_spectrum) != len(spectrum):
            flux = 0.0
        else:
            flux = float(np.sum(np.maximum(spectrum - previous_spectrum, 0.0)) /
                         (np.sum(previous_spectrum) + 1e-6))
        return rms, float(db), flux, spectrum

    def run(self):
        try:
            mic = get_loopback()
            speaker = sc.default_speaker()
            self.status.emit(f"正在监听系统声音：{speaker.name}；正在建立环境音基线…")
            baseline_db = deque(maxlen=60)
            baseline_flux = deque(maxlen=60)
            previous_spectrum = None
            recent_candidates = deque(maxlen=3)
            last_trigger = 0.0
            calibrated = False

            with mic.recorder(samplerate=AUDIO_SAMPLE_RATE, channels=2) as recorder:
                while not self._stop_event.is_set():
                    raw = recorder.record(numframes=BLOCK_FRAMES)
                    if self._stop_event.is_set():
                        break
                    mono = np.asarray(raw, dtype=np.float32)
                    if mono.ndim == 2:
                        mono = mono.mean(axis=1)
                    if mono.size == 0:
                        continue

                    rms, db, flux, previous_spectrum = self._features(mono, previous_spectrum)
                    self.level.emit(rms)
                    now = time.monotonic()

                    if len(baseline_db) < 24:
                        baseline_db.append(db)
                        baseline_flux.append(flux)
                        if len(baseline_db) >= 20:
                            calibrated = True
                            self.status.emit("环境音基线已建立，正在监听上鱼音效…")
                        continue
                    if not calibrated:
                        calibrated = True
                        self.status.emit("环境音基线已建立，正在监听上鱼音效…")

                    floor_db = float(np.median(np.asarray(baseline_db)))
                    floor_flux = float(np.median(np.asarray(baseline_flux)))
                    db_rise = db - floor_db
                    flux_ratio = flux / max(floor_flux, 0.025)

                    db_gate = 13.0 - self.sensitivity * 0.75
                    flux_gate = 0.42 - self.sensitivity * 0.025

                    # 绝对音量门槛：过滤低于用户设定 dBFS 的环境声音
                    sound_gate = db >= self.sound_threshold_db
                    candidate = sound_gate and (
                        (db_rise >= db_gate and flux >= flux_gate)
                        or (db_rise >= db_gate + 5.0 and flux_ratio >= 1.25)
                        or (db_rise >= 3.5 and flux_ratio >= 2.8)
                    )
                    strong = candidate and db_rise >= db_gate + 8.0 and flux_ratio >= 1.8
                    recent_candidates.append(bool(candidate))
                    confirmed = sum(recent_candidates) >= 2 or (candidate and strong)

                    if not candidate:
                        baseline_db.append(db)
                        baseline_flux.append(flux)

                    score = max(db_rise / max(db_gate, 1.0), flux_ratio / 2.0)
                    if confirmed and now - last_trigger >= self.cooldown:
                        last_trigger = now
                        recent_candidates.clear()
                        self.detected.emit(float(score))
                        if self.monitor_only:
                            self.status.emit(
                                f"检测到疑似上鱼声音（分数 {score:.2f}），仅监测模式未按键"
                            )
                            continue
                        try:
                            if self._stop_event.is_set():
                                break
                            pyautogui.press("space")
                            self.status.emit("检测到疑似上鱼声音，已发送收鱼空格…")
                            if self._stop_event.wait(self.second_delay):
                                break
                            pyautogui.press("space")
                            self.status.emit("已重新抛竿，继续监听…")
                        except Exception as exc:
                            self.failed.emit(f"发送空格键失败：{exc}")
                            break
            self.status.emit("监听已停止")
        except Exception as exc:
            self.failed.emit(str(exc))


# ============================================================
# 6. 悬浮控制面板
# ============================================================

class FloatingPanel(QWidget):

    def __init__(self, main_window):

        super().__init__()

        self.main_window = main_window

        self.drag_position = None

        self.expanded = False

        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )

        self.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground
        )

        self.setWindowTitle("钓鱼辅助悬浮窗")

        self.setFixedSize(76, 76)

        self.setStyleSheet("""
            QWidget {
                color: white;
                font-family: Microsoft YaHei;
            }

            QFrame#panel {
                background-color: #252a34;
                border: 1px solid #596273;
                border-radius: 12px;
            }

            QPushButton {
                background-color: #39465b;
                border: none;
                border-radius: 7px;
                padding: 7px;
                color: white;
            }

            QPushButton:hover {
                background-color: #50617c;
            }

            QPushButton:disabled {
                background-color: #555555;
                color: #aaaaaa;
            }

            QLabel {
                color: white;
            }
        """)

        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(0, 0, 0, 0)

        self.panel = QFrame()
        self.panel.setObjectName("panel")

        self.panel_layout = QVBoxLayout(self.panel)

        self.panel_layout.setContentsMargins(
            10, 10, 10, 10
        )

        self.panel_layout.setSpacing(7)

        # 标题栏
        title_row = QHBoxLayout()

        title = QLabel("🎣 自动钓鱼")

        title.setStyleSheet(
            "font-weight: bold; font-size: 13px;"
        )

        self.collapse_btn = QPushButton("－")
        self.collapse_btn.setFixedWidth(30)

        self.collapse_btn.clicked.connect(
            self.collapse
        )

        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(self.collapse_btn)

        self.panel_layout.addLayout(title_row)

        # 状态
        self.status_label = QLabel("状态：待机")
        self.status_label.setWordWrap(True)

        self.panel_layout.addWidget(
            self.status_label
        )

        # 音量
        self.level_label = QLabel("音量：—")

        self.panel_layout.addWidget(
            self.level_label
        )

        # 匹配度
        self.match_label = QLabel("检测分数：—")

        self.panel_layout.addWidget(
            self.match_label
        )

        # 开始和停止
        button_row = QHBoxLayout()

        self.start_btn = QPushButton("开始")
        self.stop_btn = QPushButton("停止")

        self.start_btn.clicked.connect(
            self.main_window.start_listening
        )

        self.stop_btn.clicked.connect(
            self.main_window.stop_listening
        )

        self.stop_btn.setEnabled(False)

        button_row.addWidget(self.start_btn)
        button_row.addWidget(self.stop_btn)

        self.panel_layout.addLayout(
            button_row
        )

        # 打开主窗口
        self.open_main_btn = QPushButton(
            "打开完整设置"
        )

        self.open_main_btn.clicked.connect(
            self.show_main_window
        )

        self.panel_layout.addWidget(
            self.open_main_btn
        )

        self.root.addWidget(self.panel)

        # 迷你按钮
        self.mini_btn = QPushButton("🎣")

        self.mini_btn.setFixedSize(76, 76)

        self.mini_btn.setStyleSheet("""
            QPushButton {
                background-color: #263b59;
                border: 2px solid #6b91c7;
                border-radius: 38px;
                color: white;
                font-size: 29px;
            }

            QPushButton:hover {
                background-color: #3d5b83;
            }
        """)

        self.mini_btn.clicked.connect(
            self.expand
        )

        self.root.addWidget(
            self.mini_btn
        )

        self.panel.hide()

        self.move(100, 200)

    def expand(self):

        if self.expanded:
            return

        self.expanded = True

        self.mini_btn.hide()
        self.panel.show()

        self.setFixedSize(235, 205)

    def collapse(self):

        if not self.expanded:
            return

        self.expanded = False

        self.panel.hide()
        self.mini_btn.show()

        self.setFixedSize(76, 76)

    def show_main_window(self):

        self.main_window.showNormal()
        self.main_window.raise_()
        self.main_window.activateWindow()

    def update_status(self, text):

        self.status_label.setText(
            "状态：" + text
        )

    def update_level(self, value):

        self.level_label.setText(
            f"音量：{value:.4f}"
        )

    def update_match(self, score):

        self.match_label.setText(
            f"检测分数：{score:.2f}"
        )

    def set_running(self, running):

        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)

    # 拖动悬浮窗
    def mousePressEvent(self, event):

        if event.button() == Qt.MouseButton.LeftButton:

            self.drag_position = (
                event.globalPosition().toPoint()
                - self.frameGeometry().topLeft()
            )

            event.accept()

    def mouseMoveEvent(self, event):

        if (
            self.drag_position is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):

            self.move(
                event.globalPosition().toPoint()
                - self.drag_position
            )

            event.accept()

    def mouseReleaseEvent(self, event):

        self.drag_position = None


# ============================================================
# 7. 主窗口
# ============================================================

class MainWindow(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "WoW Auto Fishing - 声音识别辅助"
        )

        self.setMinimumWidth(500)

        self.worker = None

        root = QVBoxLayout(self)

        intro = QLabel(
            "魔兽世界钓鱼声音检测辅助\n"
            "不再匹配固定录音模板，改为分析系统声音的突发音量变化和频谱变化。"
            "启动后先采集环境音建立基线。"
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        # 识别设置
        settings = QGroupBox("声音检测设置")

        sl = QVBoxLayout(settings)

        row1 = QHBoxLayout()

        row1.addWidget(
            QLabel("声音灵敏度（越高越容易触发）：")
        )

        self.threshold = QDoubleSpinBox()

        self.threshold.setRange(
            1,
            10
        )

        self.threshold.setSingleStep(
            1
        )

        self.threshold.setValue(
            6
        )

        row1.addWidget(
            self.threshold
        )

        sl.addLayout(row1)

        # 绝对声音阈值
        row_sound = QHBoxLayout()
        row_sound.addWidget(QLabel("声音阈值（dB，越接近 0 越不敏感）："))

        self.sound_threshold = QDoubleSpinBox()
        self.sound_threshold.setRange(-60.0, -5.0)
        self.sound_threshold.setSingleStep(1.0)
        self.sound_threshold.setSuffix(" dBFS")
        self.sound_threshold.setValue(-35.0)
        row_sound.addWidget(self.sound_threshold)
        sl.addLayout(row_sound)

        row2 = QHBoxLayout()

        row2.addWidget(
            QLabel("触发冷却时间（秒）：")
        )

        self.cooldown = QDoubleSpinBox()

        self.cooldown.setRange(
            2.0,
            20.0
        )

        self.cooldown.setSingleStep(
            0.5
        )

        self.cooldown.setValue(
            7.0
        )

        row2.addWidget(
            self.cooldown
        )

        sl.addLayout(row2)

        row3 = QHBoxLayout()

        row3.addWidget(
            QLabel("收鱼后再次按空格的等待时间（秒）：")
        )

        self.second_delay = QDoubleSpinBox()

        self.second_delay.setRange(
            0.3,
            5.0
        )

        self.second_delay.setSingleStep(
            0.1
        )

        self.second_delay.setValue(
            1.2
        )

        row3.addWidget(
            self.second_delay
        )

        sl.addLayout(row3)

        self.monitor_only = QCheckBox("仅监测，不自动按空格（建议先勾选测试）")
        self.monitor_only.setChecked(True)
        sl.addWidget(self.monitor_only)

        root.addWidget(settings)

        # 主窗口控制按钮
        actions = QHBoxLayout()

        self.start_btn = QPushButton(
            "开始监听并自动按空格"
        )

        self.start_btn.clicked.connect(
            self.start_listening
        )

        self.stop_btn = QPushButton(
            "停止"
        )

        self.stop_btn.clicked.connect(
            self.stop_listening
        )

        self.stop_btn.setEnabled(False)

        actions.addWidget(
            self.start_btn
        )

        actions.addWidget(
            self.stop_btn
        )

        root.addLayout(actions)

        # 状态信息
        self.status_label = QLabel(
            "状态：待机"
        )

        self.level_label = QLabel(
            "输入音量：—"
        )

        self.match_label = QLabel(
            "检测分数：—"
        )

        root.addWidget(
            self.status_label
        )

        root.addWidget(
            self.level_label
        )

        root.addWidget(
            self.match_label
        )

        # 使用说明
        note = QLabel(
            "检测原理：实时分析系统声音的音量突增与频谱变化，并要求声音达到设定的绝对音量阈值。"
            "不要求每次上鱼音效完全相同。启动后先建立环境音基线。\n"
            "建议先勾选“仅监测”，观察真正上鱼时是否出现检测提示，再取消勾选启用自动按键。\n"
            "F8：开始/停止监听。"
        )
        note.setWordWrap(True)
        root.addWidget(note)

        # 创建悬浮窗
        self.floating = FloatingPanel(self)
        self.floating.show()

        self.hotkey_timer = QTimer(self)
        self.hotkey_timer.timeout.connect(self.poll_hotkey)
        self.hotkey_timer.start(100)
        self._f8_was_down = False

    # --------------------------------------------------------
    # 开始监听
    # --------------------------------------------------------

    def start_listening(self):

        if self.worker and self.worker.isRunning():
            return

        self.worker = AudioWorker(
            self.threshold.value(),
            self.sound_threshold.value(),
            self.cooldown.value(),
            self.second_delay.value(),
            self.monitor_only.isChecked()
        )

        self.worker.status.connect(
            self.on_status
        )

        self.worker.level.connect(
            self.on_level
        )

        self.worker.detected.connect(
            self.on_detected
        )

        self.worker.failed.connect(
            self.on_failed
        )

        self.worker.finished.connect(
            self.on_worker_finished
        )

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

        self.floating.set_running(True)

        self.status_label.setText(
            "状态：正在启动监听……"
        )

        self.worker.start()

    # --------------------------------------------------------
    # 停止监听
    # --------------------------------------------------------

    def stop_listening(self):

        if self.worker and self.worker.isRunning():

            self.worker.stop()

            self.status_label.setText(
                "状态：正在停止……"
            )

            # 不阻塞界面等待；线程退出后会更新按钮状态

        else:

            self.set_idle()

    def on_worker_finished(self):

        self.set_idle()

    def set_idle(self):

        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

        self.floating.set_running(False)

        if self.status_label.text() == "状态：正在停止……":
            self.status_label.setText(
                "状态：已停止"
            )

    # --------------------------------------------------------
    # 状态同步
    # --------------------------------------------------------

    def on_status(self, message):

        self.status_label.setText(
            "状态：" + message
        )

        self.floating.update_status(
            message
        )

    def on_level(self, value):

        self.level_label.setText(
            f"系统音量 RMS：{value:.4f}"
        )

        self.floating.update_level(
            value
        )

    def on_detected(self, score):

        self.match_label.setText(
            f"检测分数：{score:.2f}"
        )

        self.floating.update_match(
            score
        )

    def on_failed(self, message):

        self.status_label.setText(
            "状态：发生错误"
        )

        self.floating.update_status(
            "发生错误"
        )

        QMessageBox.critical(
            self,
            "运行错误",
            message
        )

    def poll_hotkey(self):
        try:
            down = bool(ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000)
        except Exception:
            down = False
        if down and not self._f8_was_down:
            if self.worker and self.worker.isRunning():
                self.stop_listening()
            else:
                self.start_listening()
        self._f8_was_down = down

    # --------------------------------------------------------
    # 关闭程序
    # --------------------------------------------------------

    def closeEvent(self, event):

        if self.worker and self.worker.isRunning():

            self.worker.stop()
            self.worker.wait()

        self.floating.close()

        event.accept()


# ============================================================
# 8. 程序入口
# ============================================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = MainWindow()

    window.show()

    sys.exit(app.exec())
