import sys
import time
import threading
import shutil
from pathlib import Path

import numpy as np
import soundcard as sc
import soundfile as sf
from scipy.signal import resample_poly, correlate
from PySide6.QtCore import QObject, Signal, QThread
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QDoubleSpinBox, QSpinBox, QMessageBox, QGroupBox
)
import pyautogui


APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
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


def get_loopback():
    """Return the default Windows playback device's loopback recorder source."""
    speaker = sc.default_speaker()
    if speaker is None:
        raise RuntimeError("没有找到默认播放设备。请先连接并启用扬声器或耳机。")
    mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
    if mic is None:
        raise RuntimeError("无法打开系统回环音频设备。")
    return mic


def to_mono_16k(audio, source_sr):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if source_sr != TARGET_SR:
        from math import gcd
        g = gcd(int(source_sr), TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, int(source_sr) // g).astype(np.float32)
    return audio


def normalized_match(buffer, template):
    """Maximum normalized cross-correlation of template against rolling audio."""
    if len(buffer) < len(template):
        return 0.0
    x = buffer.astype(np.float32, copy=False)
    t = template.astype(np.float32, copy=False)
    t = t - np.mean(t)
    t_norm = np.linalg.norm(t) + 1e-9
    scores = correlate(x, t, mode="valid", method="fft")
    # Sliding-window energy normalization
    sq = np.concatenate(([0.0], np.cumsum(x * x, dtype=np.float64)))
    win_energy = sq[len(t):] - sq[:-len(t)]
    denom = np.sqrt(np.maximum(win_energy, 1e-12)) * t_norm
    return float(np.max(np.abs(scores) / denom))


class AudioWorker(QThread):
    status = Signal(str)
    level = Signal(float)
    detected = Signal(float)
    failed = Signal(str)

    def __init__(self, template, threshold, cooldown, second_delay):
        super().__init__()
        self.template = template
        self.threshold = threshold
        self.cooldown = cooldown
        self.second_delay = second_delay
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        try:
            mic = get_loopback()
            sr = AUDIO_SAMPLE_RATE
            keep = len(self.template) + int(TARGET_SR * 0.35)
            history = np.zeros(0, dtype=np.float32)
            last_trigger = 0.0
            self.status.emit(f"正在监听系统声音：{sc.default_speaker().name}")
            with mic.recorder(samplerate=sr, channels=2) as recorder:
                while not self._stop.is_set():
                    raw = recorder.record(numframes=BLOCK_FRAMES)
                    chunk = to_mono_16k(raw, sr)
                    if chunk.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
                    self.level.emit(rms)
                    history = np.concatenate((history, chunk))[-keep:]
                    if len(history) >= len(self.template):
                        score = normalized_match(history, self.template)
                        now = time.monotonic()
                        if score >= self.threshold and now - last_trigger >= self.cooldown:
                            last_trigger = now
                            self.detected.emit(score)
                            try:
                                # First space: reel in / catch the fish.
                                pyautogui.press("space")
                                # Second space: cast again after the catch animation.
                                if self._stop.wait(self.second_delay):
                                    break
                                pyautogui.press("space")
                                self.status.emit("已收鱼并重新抛竿，继续监听……")
                            except Exception as e:
                                self.failed.emit(f"发送空格键失败：{e}")
            self.status.emit("监听已停止")
        except Exception as e:
            self.failed.emit(str(e))


class RecorderWorker(QThread):
    finished_recording = Signal(object, str)
    failed = Signal(str)

    def run(self):
        try:
            mic = get_loopback()
            sr = AUDIO_SAMPLE_RATE
            self.finished_recording.emit(None, f"准备录制；当前设备：{sc.default_speaker().name}")
            with mic.recorder(samplerate=sr, channels=2) as recorder:
                # Capture a short window; user should cause the bobber sound once during it.
                raw = recorder.record(numframes=int(sr * 3.0))
            audio = to_mono_16k(raw, sr)
            # Find the loudest 0.45-second region to avoid recording long silence.
            win = max(1, int(TARGET_SR * 0.45))
            if len(audio) < win:
                raise RuntimeError("录音长度不足，请重试。")
            energy = np.convolve(audio * audio, np.ones(win, dtype=np.float32) / win, mode="valid")
            center = int(np.argmax(energy)) + win // 2
            start = max(0, center - win // 2)
            end = min(len(audio), start + win)
            start = max(0, end - win)
            sample = audio[start:end].astype(np.float32)
            peak = float(np.max(np.abs(sample)))
            if peak < 0.003:
                raise RuntimeError("录音音量太低。请确认游戏声音正在从默认播放设备输出，然后重试。")
            sample /= max(peak, 1e-6)
            sf.write(str(TEMPLATE_PATH), sample, TARGET_SR)
            self.finished_recording.emit(sample, "声音模板已保存。")
        except Exception as e:
            self.failed.emit(str(e))


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WoW Auto Fishing - 声音识别辅助")
        self.setMinimumWidth(500)
        self.worker = None
        self.recorder = None
        self.template = None

        root = QVBoxLayout(self)
        intro = QLabel(
            "正式服声音识别钓鱼辅助\n"
            "先录制鱼漂上钩音效，再启动监听。检测到相似声音时会发送空格键。"
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        group = QGroupBox("1. 声音模板")
        gl = QVBoxLayout(group)
        self.template_label = QLabel("尚未录制模板")
        gl.addWidget(self.template_label)
        self.record_btn = QPushButton("录制上鱼声音（3 秒）")
        self.record_btn.clicked.connect(self.record_template)
        gl.addWidget(self.record_btn)
        root.addWidget(group)

        settings = QGroupBox("2. 识别设置")
        sl = QVBoxLayout(settings)
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("匹配阈值（越高越严格）："))
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0.30, 0.99)
        self.threshold.setSingleStep(0.02)
        self.threshold.setValue(0.78)
        row1.addWidget(self.threshold)
        sl.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("触发冷却时间（秒）："))
        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(2.0, 20.0)
        self.cooldown.setSingleStep(0.5)
        self.cooldown.setValue(7.0)
        row2.addWidget(self.cooldown)
        sl.addLayout(row2)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("收鱼后再次按空格的等待时间（秒）："))
        self.second_delay = QDoubleSpinBox()
        self.second_delay.setRange(0.3, 5.0)
        self.second_delay.setSingleStep(0.1)
        self.second_delay.setValue(1.2)
        row3.addWidget(self.second_delay)
        sl.addLayout(row3)
        root.addWidget(settings)

        actions = QHBoxLayout()
        self.start_btn = QPushButton("开始监听并自动按空格")
        self.start_btn.clicked.connect(self.start_listening)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop_listening)
        self.stop_btn.setEnabled(False)
        actions.addWidget(self.start_btn)
        actions.addWidget(self.stop_btn)
        root.addLayout(actions)

        self.status_label = QLabel("状态：待机")
        self.level_label = QLabel("输入音量：—")
        self.match_label = QLabel("匹配度：—")
        root.addWidget(self.status_label)
        root.addWidget(self.level_label)
        root.addWidget(self.match_label)

        note = QLabel(
            "录制方法：点击录制后，在 3 秒内让游戏播放一次鱼漂上鱼声音。"
            "程序会自动截取其中较明显的 0.45 秒片段。录制时尽量不要有其他音效。"
        )
        note.setWordWrap(True)
        root.addWidget(note)

        if TEMPLATE_PATH.exists():
            try:
                self.template, _ = sf.read(str(TEMPLATE_PATH), dtype="float32")
                self.template_label.setText(f"已加载模板：{TEMPLATE_PATH.name}")
            except Exception:
                self.template = None

    def record_template(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.warning(self, "提示", "请先停止监听再录制模板。")
            return
        self.record_btn.setEnabled(False)
        self.status_label.setText("状态：正在录制，请在 3 秒内触发一次上鱼声音……")
        self.recorder = RecorderWorker()
        self.recorder.finished_recording.connect(self.record_done)
        self.recorder.failed.connect(self.record_failed)
        self.recorder.start()

    def record_done(self, sample, message):
        self.record_btn.setEnabled(True)
        if sample is not None:
            self.template = sample
            self.template_label.setText(f"模板已保存：{TEMPLATE_PATH.name}（{len(sample)/TARGET_SR:.2f} 秒）")
        self.status_label.setText("状态：" + message)

    def record_failed(self, message):
        self.record_btn.setEnabled(True)
        self.status_label.setText("状态：录制失败")
        QMessageBox.critical(self, "录制失败", message)

    def start_listening(self):
        if self.template is None:
            QMessageBox.warning(self, "缺少模板", "请先录制鱼漂上鱼声音。")
            return
        if self.worker and self.worker.isRunning():
            return
        self.worker = AudioWorker(
            self.template.copy(),
            self.threshold.value(),
            self.cooldown.value(),
            self.second_delay.value()
        )
        self.worker.status.connect(lambda s: self.status_label.setText("状态：" + s))
        self.worker.level.connect(lambda v: self.level_label.setText(f"输入音量：{v:.4f}"))
        self.worker.detected.connect(self.on_detected)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)

    def on_detected(self, score):
        self.match_label.setText(f"匹配度：{score:.3f} — 已发送空格键")

    def on_failed(self, message):
        self.status_label.setText("状态：发生错误")
        QMessageBox.critical(self, "运行错误", message)

    def stop_listening(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(3000)
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("状态：已停止")

    def closeEvent(self, event):
        self.stop_listening()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
