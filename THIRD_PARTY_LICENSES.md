# 第三方许可与署名

Grooveprint 自有代码使用 [MIT 许可证](LICENSE)。本文件列出仓库内包含的第三方代码、运行时依赖，以及需要用户自行下载的模型权重。

## 一、仓库内包含的第三方代码

`drumscribe/vendor/` 下的 `attend.py`、`bs_roformer.py`、`mdx23c.py` 取自
[ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training)
（commit 84b1eac），MIT 许可证。各文件开头的注释记录了具体改动。

> TODO（发布前核对）：到上游仓库的 LICENSE 文件复制准确的版权行替换下面一行。

```
MIT License

Copyright (c) 2024 Roman Solovyev (ZFTurbo)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 二、模型权重（不在仓库内，用户自行下载）

| 模型 | 用途 | 许可 |
|---|---|---|
| ADTOF（Frame-RNN，经 adtof-pytorch 移植） | 鼓转写 | 权重 CC BY-NC-SA 4.0，**仅限非商用**；移植代码的许可见其仓库（发布前核对） |
| DrumSep MDX23C（aufr33 / jarredou） | 鼓件细分 | CC BY-NC-SA 4.0，**仅限非商用** |
| BS-Roformer SW（jarredou） | 分轨 | MIT |
| Demucs htdemucs | 分轨 | MIT |
| Beat This! | 节拍与强拍 | MIT |

因为转写与细分两个环节依赖上述 CC BY-NC-SA 权重，**以默认配置运行整个工具时，受非商用限制**。代码本身可自由使用；需要商用的人应自行替换这两个模型。

## 三、运行时依赖（通过 pip 安装，不随仓库分发）

demucs（MIT）、librosa（ISC）、mido（MIT）、pretty_midi（MIT）、PySide6（LGPL-3.0）、PyInstaller（GPL-2.0 含引导程序例外）等，各自许可见其项目页。完整清单见 [requirements.txt](requirements.txt)。

- 若发布打包后的 `Grooveprint.exe`（内含 Qt），需另行遵守 LGPL：附上 Qt 许可证文本，并让用户能够替换 Qt 库。仅分发源码不涉及。
- MuseScore（GPL-3.0）只作为外部程序被调用，不随本项目分发。

## 四、测试数据

- `tests/references/test4_reference.mid` 及其对应音频来自 **Groove MIDI Dataset v1.0.0**（Google LLC / Magenta），[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)；已对其做了格式处理。
