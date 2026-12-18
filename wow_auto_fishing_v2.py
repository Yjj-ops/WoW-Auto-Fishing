
import sys
import time
import threading
import shutil
from math import gcd
from pathlib import Path

import numpy as np
import soundcard as sc
import soundfile as sf
from scipy.signal import resample_poly, correlate

from PySide6.QtCore import Qt, Signal, QThread, QPoint
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QDoubleSpinBox, QMessageBox,
    QGroupBox, QFrame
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

RESOURCE_DIR = Path(getattr(sys, "_MEIPASS", APP_DIR))

TEMPLATE_PATH = APP_DIR / "wow_fishing_template.wav"
BUNDLED_TEMPLATE_PATH = RESOURCE_DIR / "wow_fishing_template.wav"

if not TEMPLATE_PATH.exists() and BUNDLED_TEMPLATE_PATH.exists():
    try:
        shutil.copy2(BUNDLED_TEMPLATE_PATH, TEMPLATE_PATH)
    except Exception:
        TEMPLATE_PATH = BUNDLED_TEMPLATE_PATH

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


def to_mono_16k(audio, source_sr):
    """转换成 16kHz 单声道音频。"""

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    if int(source_sr) != TARGET_SR:
        g = gcd(int(source_sr), TARGET_SR)

        audio = resample_poly(
            audio,
            TARGET_SR // g,
            int(source_sr) // g
        ).astype(np.float32)

    return audio


# ============================================================
# 3. 声音匹配
# ============================================================

def normalized_match(buffer, template):
    """计算模板与当前音频之间的最大归一化相关度。"""

    if len(buffer) < len(template):
        return 0.0

    x = buffer.astype(np.float32, copy=False)
    t = template.astype(np.float32, copy=False)

    t = t - np.mean(t)

    t_norm = np.linalg.norm(t) + 1e-9

    scores = correlate(
        x,
        t,
        mode="valid",
        method="fft"
    )

    sq = np.concatenate((
        [0.0],
        np.cumsum(x * x, dtype=np.float64)
    ))

    win_energy = sq[len(t):] - sq[:-len(t)]

    denom = np.sqrt(
        np.maximum(win_energy, 1e-12)
    ) * t_norm

    return float(np.max(np.abs(scores) / denom))


# ============================================================
# 4. 音频监听线程
# ============================================================

class AudioWorker(QThread):

    status = Signal(str)
    level = Signal(float)
    detected = Signal(float)
    failed = Signal(str)

    def __init__(
        self,
        template,
        threshold,
        cooldown,
        second_delay
    ):
        super().__init__()

        self.template = template
        self.threshold = threshold
        self.cooldown = cooldown
        self.second_delay = second_delay

        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):

        try:
            mic = get_loopback()

            # 统一使用固定采样率
            sr = AUDIO_SAMPLE_RATE

            keep = len(self.template) + int(TARGET_SR * 0.35)

            history = np.zeros(0, dtype=np.float32)

            last_trigger = 0.0

            speaker = sc.default_speaker()

            self.status.emit(
                f"正在监听系统声音：{speaker.name}"
            )

            with mic.recorder(
                samplerate=sr,
                channels=2
            ) as recorder:

                while not self._stop_event.is_set():

                    raw = recorder.record(
                        numframes=BLOCK_FRAMES
                    )

                    if self._stop_event.is_set():
                        break

                    chunk = to_mono_16k(raw, sr)

                    if chunk.size == 0:
                        continue

                    rms = float(
                        np.sqrt(
                            np.mean(chunk * chunk) + 1e-12
                        )
                    )

                    self.level.emit(rms)

                    history = np.concatenate(
                        (history, chunk)
                    )[-keep:]

                    if len(history) >= len(self.template):

                        score = normalized_match(
                            history,
                            self.template
                        )

                        now = time.monotonic()

                        if (
                            score >= self.threshold
                            and now - last_trigger >= self.cooldown
                        ):

                            last_trigger = now

                            self.detected.emit(score)

                            try:

                                if self._stop_event.is_set():
                                    break

                                # 第一次空格：收鱼
                                pyautogui.press("space")

                                self.status.emit(
                                    "检测到上鱼声音，正在收鱼……"
                                )

                                # 等待后再次抛竿
                                if self._stop_event.wait(
                                    self.second_delay
                                ):
                                    break

                                pyautogui.press("space")

                                self.status.emit(
                                    "已收鱼并重新抛竿，继续监听……"
                                )

                            except Exception as e:

                                self.failed.emit(
                                    f"发送空格键失败：{e}"
                                )

                                break

            self.status.emit("监听已停止")

        except Exception as e:

            self.failed.emit(str(e))


# ============================================================
# 5. 声音模板录制线程
# ============================================================

class RecorderWorker(QThread):

    finished_recording = Signal(object, str)
    failed = Signal(str)

    def run(self):

        try:

            mic = get_loopback()

            sr = AUDIO_SAMPLE_RATE

            speaker = sc.default_speaker()

            self.finished_recording.emit(
                None,
                f"准备录制；当前设备：{speaker.name}"
            )

            with mic.recorder(
                samplerate=sr,
                channels=2
            ) as recorder:

                raw = recorder.record(
                    numframes=int(sr * 3.0)
                )

            audio = to_mono_16k(raw, sr)

            # 自动选择音量较明显的 0.45 秒
            win = max(
                1,
                int(TARGET_SR * 0.45)
            )

            if len(audio) < win:
                raise RuntimeError(
                    "录音长度不足，请重试。"
                )

            energy = np.convolve(
                audio * audio,
                np.ones(win, dtype=np.float32) / win,
                mode="valid"
            )

            center = int(np.argmax(energy)) + win // 2

            start = max(
                0,
                center - win // 2
            )

            end = min(
                len(audio),
                start + win
            )

            start = max(
                0,
                end - win
            )

            sample = audio[start:end].astype(
                np.float32
            )

            peak = float(
                np.max(np.abs(sample))
            )

            if peak < 0.003:

                raise RuntimeError(
                    "录音音量太低。请确认游戏声音正在从默认播放设备输出，然后重试。"
                )

            sample /= max(peak, 1e-6)

            sf.write(
                str(TEMPLATE_PATH),
                sample,
                TARGET_SR
            )

            self.finished_recording.emit(
                sample,
                "声音模板已保存。"
            )

        except Exception as e:

            self.failed.emit(str(e))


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
        self.match_label = QLabel("匹配度：—")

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
            f"匹配度：{score:.3f}"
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
        self.recorder = None
        self.template = None

        root = QVBoxLayout(self)

        intro = QLabel(
            "正式服声音识别钓鱼辅助\n"
            "先录制鱼漂上钩音效，再启动监听。"
            "检测到相似声音时会发送空格键。"
        )

        intro.setWordWrap(True)

        root.addWidget(intro)

        # 模板设置
        group = QGroupBox("1. 声音模板")

        gl = QVBoxLayout(group)

        self.template_label = QLabel(
            "尚未录制模板"
        )

        gl.addWidget(
            self.template_label
        )

        self.record_btn = QPushButton(
            "录制上鱼声音（3 秒）"
        )

        self.record_btn.clicked.connect(
            self.record_template
        )

        gl.addWidget(
            self.record_btn
        )

        root.addWidget(group)

        # 识别设置
        settings = QGroupBox("2. 识别设置")

        sl = QVBoxLayout(settings)

        row1 = QHBoxLayout()

        row1.addWidget(
            QLabel("匹配阈值（越高越严格）：")
        )

        self.threshold = QDoubleSpinBox()

        self.threshold.setRange(
            0.30,
            0.99
        )

        self.threshold.setSingleStep(
            0.02
        )

        self.threshold.setValue(
            0.78
        )

        row1.addWidget(
            self.threshold
        )

        sl.addLayout(row1)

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
            "匹配度：—"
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
            "录制方法：点击录制后，在 3 秒内让游戏播放一次上鱼声音。"
            "程序会自动截取其中较明显的 0.45 秒片段。"
            "录制时尽量不要有其他音效。\n\n"
            "悬浮窗：点击桌面上的 🎣 按钮展开控制面板。"
            "主窗口最小化后，监听仍然继续。"
        )

        note.setWordWrap(True)

        root.addWidget(note)

        # 加载已有模板
        if TEMPLATE_PATH.exists():

            try:

                self.template, _ = sf.read(
                    str(TEMPLATE_PATH),
                    dtype="float32"
                )

                if self.template.ndim == 2:
                    self.template = self.template.mean(
                        axis=1
                    )

                self.template_label.setText(
                    f"已加载模板：{TEMPLATE_PATH.name}"
                )

            except Exception:

                self.template = None

        # 创建悬浮窗
        self.floating = FloatingPanel(self)

        self.floating.show()

    # --------------------------------------------------------
    # 模板录制
    # --------------------------------------------------------

    def record_template(self):

        if self.worker and self.worker.isRunning():

            QMessageBox.warning(
                self,
                "提示",
                "请先停止监听再录制模板。"
            )

            return

        if self.recorder and self.recorder.isRunning():
            return

        self.record_btn.setEnabled(False)

        self.status_label.setText(
            "状态：正在录制，请在 3 秒内触发一次上鱼声音……"
        )

        self.recorder = RecorderWorker()

        self.recorder.finished_recording.connect(
            self.record_done
        )

        self.recorder.failed.connect(
            self.record_failed
        )

        self.recorder.finished.connect(
            self.record_thread_finished
        )

        self.recorder.start()

    def record_done(self, sample, message):

        if sample is not None:

            self.template = sample

            self.template_label.setText(
                f"模板已保存：{TEMPLATE_PATH.name}"
                f"（{len(sample) / TARGET_SR:.2f} 秒）"
            )

        self.status_label.setText(
            "状态：" + message
        )

    def record_failed(self, message):

        self.status_label.setText(
            "状态：录制失败"
        )

        QMessageBox.critical(
            self,
            "录制失败",
            message
        )

    def record_thread_finished(self):

        self.record_btn.setEnabled(True)

    # --------------------------------------------------------
    # 开始监听
    # --------------------------------------------------------

    def start_listening(self):

        if self.template is None:

            QMessageBox.warning(
                self,
                "缺少模板",
                "请先录制鱼漂上鱼声音。"
            )

            return

        if self.worker and self.worker.isRunning():
            return

        self.worker = AudioWorker(
            self.template.copy(),
            self.threshold.value(),
            self.cooldown.value(),
            self.second_delay.value()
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
            f"输入音量：{value:.4f}"
        )

        self.floating.update_level(
            value
        )

    def on_detected(self, score):

        self.match_label.setText(
            f"匹配度：{score:.3f} — 已发送空格键"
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

    # --------------------------------------------------------
    # 关闭程序
    # --------------------------------------------------------

    def closeEvent(self, event):

        if self.worker and self.worker.isRunning():

            self.worker.stop()
            self.worker.wait()

        if self.recorder and self.recorder.isRunning():

            self.recorder.wait()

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
