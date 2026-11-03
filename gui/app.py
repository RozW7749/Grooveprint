"""Grooveprint 桌面界面（PRD F5 / M9，PySide6）。

本机启动器：界面本身不含处理代码，处理时在后台进程中运行本机环境的 `python -m grooveprint`，
结果与命令行完全一致。打包：python gui/build.py → dist/Grooveprint.exe。
设置保存在 %APPDATA%/Grooveprint/settings.json（Python 环境、项目目录、输出目录、模式）；
旧版（drumscribe）的设置首次启动时自动迁移。
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QIcon
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QVBoxLayout, QWidget)

APP = "Grooveprint"
VERSION = "0.9"
AUDIO_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
SETTINGS = Path(os.environ.get("APPDATA", Path.home())) / APP / "settings.json"
OLD_SETTINGS = Path(os.environ.get("APPDATA", Path.home())) / "drumscribe" / "settings.json"
DEFAULT_PYTHON = next((str(p) for r in ("anaconda3", "miniconda3")
                       if (p := Path.home() / r / "envs" / "myenv" / "python.exe").exists()),
                      r"C:\Users\Think\anaconda3\envs\myenv\python.exe")
MUSESCORE = [r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"]

# 阶段：(名称, 触发的日志行特征)
STAGES = [("分轨", "[1/4]"), ("转写", "[2/4]"), ("节拍", "[3/4]"), ("量化", "[4/4]"),
          ("后处理", "后处理 "), ("细分", "细分："), ("输出", "写 MIDI")]
# 各阶段耗时占比（用于进度条估算）：精确模式分轨最慢
WEIGHTS = {"combo": [0.70, 0.08, 0.05, 0.02, 0.02, 0.10, 0.03],
           "htdemucs": [0.30, 0.20, 0.15, 0.03, 0.03, 0.22, 0.07]}
# 每秒音频的预计处理秒数（RTX 2050 实测：test 281 秒，combo 分轨 166 秒，htdemucs 27 秒，其余约 20 秒）
SECONDS_PER_AUDIO_SECOND = {"combo": 0.68, "htdemucs": 0.17}


# ---------------- 设置 ----------------
def find_project(start: Path) -> Path | None:
    for p in [start, *start.parents]:
        if (p / "grooveprint" / "__main__.py").exists():
            return p
    return None


def load_settings() -> dict:
    s = {}
    src = SETTINGS if SETTINGS.exists() else OLD_SETTINGS
    if src.exists():
        try:
            s = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            s = {}
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
    if not s.get("project") or not find_project(Path(s["project"])):
        proj = find_project(here)
        s["project"] = str(proj) if proj else ""
    if not s.get("python") or not Path(s["python"]).exists():
        s["python"] = sys.executable if not getattr(sys, "frozen", False) else DEFAULT_PYTHON
    s.setdefault("output", str(Path(s["project"]) / "output") if s["project"] else str(Path.home() / "Grooveprint"))
    s.setdefault("mode", "combo")
    return s


def save_settings(s: dict):
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def next_name(out: Path, stem: str) -> str:
    """不覆盖：首次用歌名；已存在则用 歌名reN（N 取已有最大编号 + 1，至少 2）。"""
    nums = [int(m.group(1)) for d in out.glob(f"{stem}re*") if (m := re.fullmatch(re.escape(stem) + r"re(\d+)", d.name))]
    if not (out / stem).exists() and not nums:
        return stem
    return f"{stem}re{max(nums + [1]) + 1}"


def summary(d: Path) -> str:
    try:
        a = json.loads((d / "analysis.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "（无结果）"
    swing = "、".join(f"{x}~{y}" if x != y else f"{x}" for x, y in a.get("swing_bars", [])) or "无"
    tup = a.get("tuplet_beats", {})
    return (f"{a['bpm']:.1f} BPM · {a['meter']} · {a['bars']} 小节 · {a['notes']} 个音符 · 摇摆：{swing} · "
            f"三连 {tup.get('triplet', 0)} 拍 · 6 连音 {tup.get('sextuplet', 0)} 拍")


# ---------------- 界面 ----------------
class DropArea(QFrame):
    def __init__(self, on_files):
        super().__init__()
        self.on_files = on_files
        self.setAcceptDrops(True)
        self.setMinimumHeight(90)
        self.setStyleSheet("DropArea{border:2px dashed #94a3b8;border-radius:10px;background:#f8fafc;}"
                           "DropArea[hover=true]{border-color:#2563eb;background:#eff6ff;}")
        lay = QHBoxLayout(self)
        lab = QLabel("把歌曲拖到这里（MP3 / WAV）")
        lab.setStyleSheet("color:#475569;font-size:15px;border:none;background:transparent;")
        btn = QPushButton("选择文件…")
        btn.clicked.connect(self.pick)
        lay.addStretch()
        lay.addWidget(lab)
        lay.addSpacing(16)
        lay.addWidget(btn)
        lay.addStretch()

    def pick(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择歌曲", "", "音频 (*.mp3 *.wav *.flac *.m4a *.ogg)")
        self.on_files([Path(f) for f in files])

    def _hover(self, on):
        self.setProperty("hover", on)
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self._hover(True)

    def dragLeaveEvent(self, e):
        self._hover(False)

    def dropEvent(self, e):
        self._hover(False)
        self.on_files([Path(u.toLocalFile()) for u in e.mimeData().urls()])


class StageBar(QWidget):
    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.labels = []
        for i, (name, _) in enumerate(STAGES):
            lab = QLabel(f"{'①②③④⑤⑥⑦'[i]} {name}")
            self.labels.append(lab)
            lay.addWidget(lab)
        lay.addStretch()
        self.set(-1)

    def set(self, current, done_all=False, failed=False):
        for i, lab in enumerate(self.labels):
            name = f"{'①②③④⑤⑥⑦'[i]} {STAGES[i][0]}"
            if done_all or i < current:
                lab.setText(name + " ✓")
                lab.setStyleSheet("color:#15803d;")
            elif i == current:
                lab.setText(name + (" ✗" if failed else " ●"))
                lab.setStyleSheet(f"color:{'#b91c1c' if failed else '#1d4ed8'};font-weight:bold;")
            else:
                lab.setText(name)
                lab.setStyleSheet("color:#94a3b8;")


class Main(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = load_settings()
        self.queue: list[Path] = []
        self.proc: QProcess | None = None
        self.current = None              # (音频, 输出目录)
        self.stage = -1
        self.stage_t0 = self.t0 = 0.0
        self.duration = 240.0
        self.log_lines: list[str] = []
        self.setWindowTitle(f"{APP} {VERSION} — 把歌曲里的鼓律动印成鼓谱")
        icon = Path(__file__).with_name("icon.ico")
        if getattr(sys, "frozen", False):
            icon = Path(sys._MEIPASS) / "icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.resize(860, 760)
        self._build()
        self.timer = QTimer(self, interval=500, timeout=self._tick)
        self.refresh_history()
        QTimer.singleShot(200, self.check_environment)

    # ----- 布局 -----
    def _build(self):
        root = QWidget()
        v = QVBoxLayout(root)
        v.setContentsMargins(18, 14, 18, 14)
        v.setSpacing(10)
        self.setCentralWidget(root)

        v.addWidget(DropArea(self.add_files))
        self.queue_list = QListWidget()
        self.queue_list.setMaximumHeight(70)
        self.queue_list.setToolTip("双击移除")
        self.queue_list.itemDoubleClicked.connect(self.remove_queued)
        v.addWidget(QLabel("待处理（双击移除）："))
        v.addWidget(self.queue_list)

        g = QGridLayout()
        g.addWidget(QLabel("模式"), 0, 0)
        self.mode_combo = QRadioButton("精确（约为歌曲时长的 0.7 倍）")
        self.mode_fast = QRadioButton("快速（约为歌曲时长的 0.2 倍）")
        self.modes = QButtonGroup(self)
        for b in (self.mode_combo, self.mode_fast):
            self.modes.addButton(b)
        (self.mode_fast if self.settings["mode"] == "htdemucs" else self.mode_combo).setChecked(True)
        hm = QHBoxLayout()
        hm.addWidget(self.mode_combo)
        hm.addWidget(self.mode_fast)
        hm.addStretch()
        g.addLayout(hm, 0, 1)
        g.addWidget(QLabel("输出到"), 1, 0)
        self.out_edit = QLineEdit(self.settings["output"])
        self.out_edit.setReadOnly(True)
        bo = QPushButton("更改…")
        bo.clicked.connect(self.pick_output)
        ho = QHBoxLayout()
        ho.addWidget(self.out_edit)
        ho.addWidget(bo)
        g.addLayout(ho, 1, 1)
        v.addLayout(g)

        hb = QHBoxLayout()
        hb.addStretch()
        self.btn_start = QPushButton("开始")
        self.btn_start.setMinimumWidth(110)
        self.btn_start.setStyleSheet("QPushButton{background:#2563eb;color:white;padding:6px;border-radius:5px;}"
                                     "QPushButton:disabled{background:#93c5fd;}")
        self.btn_start.clicked.connect(self.start)
        self.btn_cancel = QPushButton("取消当前")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel)
        hb.addWidget(self.btn_start)
        hb.addWidget(self.btn_cancel)
        v.addLayout(hb)

        v.addWidget(self._section("进度"))
        self.now_label = QLabel("空闲")
        v.addWidget(self.now_label)
        self.stages = StageBar()
        v.addWidget(self.stages)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        v.addWidget(self.bar)
        hl = QHBoxLayout()
        self.btn_log = QPushButton("▸ 详细日志")
        self.btn_log.setFlat(True)
        self.btn_log.clicked.connect(self.toggle_log)
        self.btn_copy = QPushButton("复制日志")
        self.btn_copy.setFlat(True)
        self.btn_copy.clicked.connect(lambda: QApplication.clipboard().setText("\n".join(self.log_lines)))
        hl.addWidget(self.btn_log)
        hl.addStretch()
        hl.addWidget(self.btn_copy)
        v.addLayout(hl)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        self.log_view.setVisible(False)
        self.log_view.setMinimumHeight(150)
        v.addWidget(self.log_view)

        v.addWidget(self._section("结果"))
        self.result_label = QLabel("—")
        self.result_label.setWordWrap(True)
        v.addWidget(self.result_label)
        hr = QHBoxLayout()
        self.btn_score = QPushButton("在 MuseScore 中打开")
        self.btn_folder = QPushButton("打开文件夹")
        self.btn_play = QPushButton("播放鼓轨")
        for b in (self.btn_score, self.btn_folder, self.btn_play):
            b.setEnabled(False)
            hr.addWidget(b)
        hr.addStretch()
        self.btn_score.clicked.connect(lambda: self.open_score(self.result_dir))
        self.btn_folder.clicked.connect(lambda: self.open_path(self.result_dir))
        self.btn_play.clicked.connect(lambda: self.open_path(self.result_dir / "drums.wav"))
        v.addLayout(hr)
        self.result_dir: Path | None = None

        v.addWidget(self._section("历史（双击查看）"))
        self.history = QListWidget()
        self.history.itemDoubleClicked.connect(self.show_history)
        v.addWidget(self.history, 1)

    @staticmethod
    def _section(text):
        lab = QLabel(text)
        lab.setStyleSheet("color:#0f172a;font-weight:bold;border-bottom:1px solid #cbd5e1;padding-bottom:3px;")
        return lab

    # ----- 环境检查 -----
    def check_environment(self):
        s = self.settings
        if not s["project"]:
            QMessageBox.information(self, APP, "请选择 Grooveprint 项目文件夹（其中包含 drumscribe 与 grooveprint 子文件夹）。")
            d = QFileDialog.getExistingDirectory(self, "选择 Grooveprint 项目文件夹")
            if d and find_project(Path(d)):
                s["project"] = str(find_project(Path(d)))
                s["output"] = str(Path(s["project"]) / "output")
                self.out_edit.setText(s["output"])
        if not Path(s["python"]).exists():
            QMessageBox.information(self, APP, "请选择运行 Grooveprint 的 Python（conda 环境中的 python.exe）。")
            f, _ = QFileDialog.getOpenFileName(self, "选择 python.exe", "", "python.exe (python.exe)")
            if f:
                s["python"] = f
        save_settings(s)
        ok = bool(s["project"]) and Path(s["python"]).exists()
        self.btn_start.setEnabled(ok)
        if not ok:
            self.now_label.setText("环境未设置：请重新启动并选择项目文件夹与 Python")

    # ----- 队列 -----
    def add_files(self, files):
        added = 0
        for f in files:
            if f.suffix.lower() in AUDIO_EXT and f.exists() and f not in self.queue:
                self.queue.append(f)
                self.queue_list.addItem(QListWidgetItem(str(f)))
                added += 1
        if files and not added:
            QMessageBox.warning(self, APP, "没有可用的音频文件（支持 MP3 / WAV / FLAC / M4A / OGG）。")

    def remove_queued(self, item):
        if self.proc is None or Path(item.text()) != (self.current or (None,))[0]:
            self.queue.remove(Path(item.text()))
            self.queue_list.takeItem(self.queue_list.row(item))

    def pick_output(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出文件夹", self.out_edit.text())
        if d:
            self.out_edit.setText(d)
            self.settings["output"] = d
            save_settings(self.settings)
            self.refresh_history()

    # ----- 运行 -----
    def mode(self):
        return "htdemucs" if self.mode_fast.isChecked() else "combo"

    def start(self):
        if self.proc is not None:
            return
        if not self.queue:
            QMessageBox.information(self, APP, "请先拖入或选择歌曲。")
            return
        self.settings["mode"] = self.mode()
        save_settings(self.settings)
        self.run_next()

    def run_next(self):
        if not self.queue:
            self.btn_start.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            self.now_label.setText("全部完成")
            return
        audio = self.queue[0]
        out = Path(self.out_edit.text())
        out.mkdir(parents=True, exist_ok=True)
        name = next_name(out, audio.stem)
        self.current = (audio, out / name)
        self.log_lines, self.stage, self.duration = [], -1, 240.0
        self.log_view.clear()
        self.t0 = self.stage_t0 = time.time()
        self.bar.setValue(0)
        self.stages.set(-1)
        self.now_label.setText(f"正在处理：{audio.name} → {name}")
        py = Path(self.settings["python"])
        pyw = py.with_name("pythonw.exe")                  # 不弹出黑色命令行窗口
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(self.settings["project"])
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.on_output)
        self.proc.finished.connect(self.on_finished)
        args = ["-W", "ignore", "-m", "grooveprint", str(audio), "-o", str(out), "--name", name,
                "--sep-model", self.mode()]
        self.proc.start(str(pyw if pyw.exists() else py), args)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.timer.start()

    def on_output(self):
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for raw in re.split(r"[\r\n]+", text):
            line = raw.rstrip()
            if not line or "%|" in line:              # 进度条刷新行不记录
                continue
            self.log_lines.append(line)
            self.log_view.appendPlainText(line)
            m = re.search(r"时长 ([\d.]+) 秒", line)
            if m:
                self.duration = float(m.group(1))
            for i, (_, key) in enumerate(STAGES):
                if key in line and i > self.stage:
                    self.stage, self.stage_t0 = i, time.time()
                    self.stages.set(i)

    def _tick(self):
        if self.proc is None:
            return
        w = WEIGHTS[self.mode()]
        expected_total = self.duration * SECONDS_PER_AUDIO_SECOND[self.mode()] + 15
        done = sum(w[:max(self.stage, 0)])
        if self.stage >= 0:
            frac = min(0.95, (time.time() - self.stage_t0) / max(expected_total * w[self.stage], 1))
            done += w[self.stage] * frac
        self.bar.setValue(int(done * 1000))
        el = int(time.time() - self.t0)
        audio, d = self.current
        self.now_label.setText(f"正在处理：{audio.name} → {d.name}    已用 {el // 60}:{el % 60:02d}"
                               + (f"    剩余 {len(self.queue) - 1} 首" if len(self.queue) > 1 else ""))

    def on_finished(self, code, status):
        self.timer.stop()
        audio, d = self.current
        proc, self.proc = self.proc, None
        if proc.property("cancelled"):
            (d / "未完成.txt").parent.mkdir(parents=True, exist_ok=True)
            (d / "未完成.txt").write_text("处理被取消，本目录结果不完整。", encoding="utf-8")
            self.now_label.setText(f"已取消：{audio.name}")
            self.stages.set(self.stage, failed=True)
            self.btn_start.setEnabled(True)
            self.btn_cancel.setEnabled(False)
            self.refresh_history()
            return
        self.queue.pop(0)
        self.queue_list.takeItem(0)
        if code == 0 and (d / "analysis.json").exists():
            self.bar.setValue(1000)
            self.stages.set(len(STAGES), done_all=True)
            self.show_result(d)
        else:
            self.stages.set(max(self.stage, 0), failed=True)
            self.result_label.setText(f"处理失败：{audio.name}（退出码 {code}）。请展开详细日志，或点“复制日志”发给开发者。")
            if not self.log_view.isVisible():
                self.toggle_log()
        self.refresh_history()
        self.run_next()

    def cancel(self):
        if self.proc is not None:
            if QMessageBox.question(self, APP, "取消当前歌曲的处理？") == QMessageBox.Yes:
                self.proc.setProperty("cancelled", True)
                self.proc.kill()

    # ----- 结果与历史 -----
    def show_result(self, d: Path):
        self.result_dir = d
        self.result_label.setText(f"<b>{d.name}</b>　{summary(d)}")
        self.btn_score.setEnabled((d / "drums.mscz").exists() or (d / "drums.mid").exists())
        self.btn_folder.setEnabled(True)
        self.btn_play.setEnabled((d / "drums.wav").exists())

    def refresh_history(self):
        self.history.clear()
        out = Path(self.out_edit.text())
        if not out.exists():
            return
        dirs = sorted((p for p in out.iterdir() if (p / "analysis.json").exists()),
                      key=lambda p: (p / "analysis.json").stat().st_mtime, reverse=True)[:100]
        for p in dirs:
            t = time.strftime("%m-%d %H:%M", time.localtime((p / "analysis.json").stat().st_mtime))
            item = QListWidgetItem(f"{p.name:<16}  {t}   {summary(p)}")
            item.setData(Qt.UserRole, str(p))
            self.history.addItem(item)

    def show_history(self, item):
        self.show_result(Path(item.data(Qt.UserRole)))

    def open_score(self, d: Path):
        target = d / "drums.mscz" if (d / "drums.mscz").exists() else d / "drums.mid"
        exe = next((m for m in MUSESCORE if Path(m).exists()), None)
        if exe:
            subprocess.Popen([exe, str(target)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    @staticmethod
    def open_path(p: Path):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def toggle_log(self):
        vis = not self.log_view.isVisible()
        self.log_view.setVisible(vis)
        self.btn_log.setText(("▾" if vis else "▸") + " 详细日志")

    def closeEvent(self, e):
        if self.proc is not None:
            if QMessageBox.question(self, APP, "正在处理，确定退出？（当前歌曲的处理会被中止）") != QMessageBox.Yes:
                e.ignore()
                return
            self.proc.setProperty("cancelled", True)
            self.proc.kill()
            self.proc.waitForFinished(3000)
        e.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    app.setFont(QFont("Microsoft YaHei UI", 10))
    w = Main()
    w.show()
    if len(sys.argv) > 1:                          # 把文件拖到 exe 图标上启动
        w.add_files([Path(a) for a in sys.argv[1:]])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
