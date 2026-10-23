"""把桌面界面打包为 dist/Grooveprint.exe（PyInstaller，单文件、无命令行窗口）。

用法：python gui/build.py
本机启动器：exe 只含界面（PySide6），处理时调用本机 conda 环境运行 Grooveprint，所以改了处理流程不必重新打包；
只有改了 gui/app.py 才需要重新打包。
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GUI = ROOT / "gui"


def main():
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed",
           "--name", "Grooveprint", "--icon", str(GUI / "icon.ico"),
           "--add-data", f"{GUI / 'icon.ico'};.",
           # 只用到 QtWidgets / QtGui / QtCore，排除其余大模块以减小体积
           *sum((["--exclude-module", m] for m in (
               "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore", "PySide6.QtQuick",
               "PySide6.QtQml", "PySide6.QtMultimedia", "PySide6.QtCharts", "PySide6.QtDataVisualization",
               "PySide6.QtPdf", "PySide6.QtNetwork", "torch", "numpy", "scipy", "sklearn", "librosa", "matplotlib")), []),
           "--distpath", str(ROOT / "dist"), "--workpath", str(ROOT / "build"), "--specpath", str(ROOT / "build"),
           str(GUI / "app.py")]
    subprocess.run(cmd, check=True, cwd=ROOT)
    exe = ROOT / "dist" / "Grooveprint.exe"
    print(f"{exe}  {exe.stat().st_size / 1e6:.0f} MB")
    shutil.rmtree(ROOT / "build", ignore_errors=True)


if __name__ == "__main__":
    main()
