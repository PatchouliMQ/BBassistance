# BBassistance · 崩崩小助手

崩崩小助手是《崩坏学园2》的 Windows 桌面辅助工具，通过 MuMu 模拟器的 ADB 连接预览游戏和处理日常。v2.0 支持单账号、登记账号批量处理、社团奖励、每周兑换与团本。

## 使用便携版

从 [v2.0 Release](https://github.com/PatchouliMQ/BBassistance/releases/tag/v2.0) 下载 Windows x64 ZIP，完整解压到可写目录，运行 `崩崩小助手.exe`。保持 `_internal` 与 EXE 同目录。先启动 MuMu，再回到助手检测并选择已连接的 ADB 设备；若应用未自动发现 ADB，可设置 `ADB_PATH` 为本机 `adb.exe` 的绝对路径。

应用可以直接打开和预览游戏。自动处理需要使用者自备视觉模板。将模板放在 EXE 或 `app.py` 同目录的 `gameCapture` 下，也可把 `B2_CAPTURE_ROOT` 设为模板目录的绝对路径；重新打开助手后生效。

### 配置外部识别文件

以自己的游戏画面制作识别模板，按各模块引用的相对路径与文件名摆放。全画面模板使用游戏内容截图；按钮、标题与弹窗核心区模板使用模块对应的局部区域。

| 功能 | 模板目录 | 源码中的文件名和用途 |
| --- | --- | --- |
| 登录、启动更新及登入弹窗 | `001ref-game_launching&updating`、`002ref-login`、`003ref-after_login`、`004ref-to_lobby` | [entry.py](bh2_assistant/entry.py) |
| 窗口预览与日常 | `classification`、`004ref-to_lobby` | [models.py](bh2_assistant/models.py) 的 `REFERENCE_STATES` 与 [daily.py](bh2_assistant/daily.py) 的 `DAILY_ASSETS` 及各任务所用文件 |
| 活动和团本 | `classification`、`extra-tuanben` | [bonus.py](bh2_assistant/bonus.py) 与 [raid.py](bh2_assistant/raid.py) |

界面初始检查使用 `classification/basicStatus/基础大厅状态.png`、`classification/basicDailyTasks/存在感任务界面.png`、`classification/basicDailyTasks/每日存在感特征示意图.png`，以及 `003ref-after_login` 下的 `AFTER_LOGIN_DAILY_SIGN_IN_POPUP_full.png`。不同任务会继续检查各自所需模板，缺少模板时请按提示补齐。ZIP 和仓库源码包均以模板外置方式分发。

EasyOCR 首次使用中文识别时可从其官方来源下载模型。离线使用可准备官方 `craft_mlt_25k.pth` 与 `zh_sim_g2.pth`，一起放在启动文件同目录的 `ocr_models` 中。使用已有 EasyOCR 缓存时可以沿用 EasyOCR 的默认路径。

账号登记、运行设置与完成记录保存在启动目录的 `data`，运行日志保存在 `runtime`。如要分享程序，请使用首次启动前的原始 ZIP。

## 源码启动与重建

在 Windows x64 上使用带有 Tk 的 Python 3.12。在仓库根目录运行：

```powershell
python -m pip install -r requirements.txt
python app.py
```

制作 Windows 便携版：

```powershell
python -m pip install pyinstaller==6.22.3
python -m PyInstaller --noconfirm B2Console.spec
python scripts/archive_portable_release.py dist/B2Console release/BBassistance-v2.0-Windows-x64.zip
```

自检命令 `python app.py --verify-package` 检查基本运行组件与随程序分发的 EasyOCR 字符数据。可使用 `python -m unittest discover -s tests` 运行独立于模板的测试。

## 许可

项目源码采用 [GNU Affero General Public License v3.0](LICENSE)。便携版包含独立的第三方运行库，适用其随附许可。使用者自行准备的识别模板与 OCR 权重遵循各自的权利和许可。
