# 把手机变成随身算力服务器 — 一键 USB-C 配对、Tarkh Desktop 与蓝牙接力（`v2.0`）

**Tarkh v2.0** 可将任意现代 Android 旗舰手机变成 **100% 隐私、零云端、兼容 OpenAI 协议的便携算力与智能体服务器**（仅监听本地回环 `:8080`，通过 **一键 USB-C 配对** 颁发独立可撤销 Bearer 令牌，原生支持 OpenAI `tools`/`tool_calls`、**惰性视觉 Lazy Vision `--mmproj`（启动 `0 ms`/`0 MiB`）**、全自动 **Quanta 热专家内存池**、**全自动 `TARKH-MFlashKV-Edge v2`（支持 `256K` 远程上下文）**，以及可通过 Tarkh Desktop USB-C 远程桥接管理的**一键交钥匙模型套装**），流畅运行四大 0% 剪枝 **`.tarkh`（`TARKH001`）** 旗舰模型。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 统一算力服务与多设备协同架构（Tarkh CLI — 敬请期待）" /><br/>
  <sub><i>说明：图中的 <b>Tarkh CLI</b> 为 <b>敬请期待 (TBA)</b>，计划在后续版本推出。</i></sub>
</p>

---

## 1. 三种连接方式（零模型重载）

在 Tarkh v2.0 中，`quanta_core` **严格仅绑定 `127.0.0.1:8080`** 且所有 `/v1/*` 与 `/tarkh/*` 接口均强制校验 `Authorization: Bearer <token>`，即使手机上的其他应用也无法在未经授权时访问本地引擎。

| 模式 | 访问方式 | 延迟 / 续航 | 适用场景 |
|---|---|---|---|
| **模式 1 · `tarkh-desktop v2.0`（一键 USB-C 配对）** | `./tarkh-desktop`（`1.7 MiB` 纯 Rust；Linux / macOS / Windows / 树莓派 5） | `< 0.3 ms` · 实时诊断面板 + 深度研究 V2 | 多文件本地代码编辑器、`@file`、自动压缩与 IDE 网关 |
| **模式 2 · 免安装 USB-C Web UI** | 执行 `adb forward` 后打开 `http://127.0.0.1:8080/` | `< 0.3 ms` · 零安装 | 浏览器即开即用与远程切换模型 |
| **模式 3 · 蓝牙接力（手机 ↔ 平板 / 电脑）** | **Tarkh Continuity（`主机 \| 客户端`）** 或 `bin/tarkh-bridge.py --bt` | `~15 ms` · 低功耗、**无 Wi-Fi 热点耗电** | 手机放口袋，全程离线驱动平板或笔记本 |

---

## 2. 30 秒一键 USB-C 配对

1. 在手机端加载任意 Tarkh v2.0 `.tarkh` 模型（`MiniCPM5-15B`、`Qwen4-35B`、`Inkling-2-Mini` 或 `Nanbeige4.3-3B`）。
2. 用 USB-C 线连接手机与电脑（首次开启 *USB 调试*），并启动 **`tarkh-desktop`**：
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
3. 在 Tarkh Desktop 点击 **配对手机**（`POST /tarkh/pair/request`）。
4. 手机屏幕弹出 6 位验证码确认弹窗（**`允许 <电脑名> 连接？验证码：123-456`** `[允许]` `[拒绝]`）。
5. 点击 **允许** 后，Tarkh 自动签发该电脑专属的 256 位 Bearer 令牌，随时可在手机端 **模型 → 连接电脑（USB-C）** 单独撤销或一键 **全部撤销**。

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-zh-CN-live.png" width="90%" alt="Tarkh Desktop v2.0 通过 USB-C 连接手机运行" />
</p>

---

## 3. 接入 OpenCode、Claude Code、Cline / Roo 与蓝牙桥接

- **Pi Coding Agent 一行命令自动配对（手机端最快 · `~1.3K` 精简提示词）**：安装 `npm install -g @earendil-works/pi-coding-agent` 后运行 `python3 bin/tarkh-bridge.py --usb --pair-pi`，再启动 `pi --offline --no-skills --no-mcp`（仅注入 `read/write/edit/bash` 四个核心工具，无后台标题生成请求，KV 缓存全程常热）。
- **OpenCode 一行命令自动配对**：运行 `python3 bin/tarkh-bridge.py --usb --pair-opencode` 自动建立 `adb forward`、在手机上确认 6 位数配对码并写入 `~/.config/opencode/opencode.json`（`chmod 600`）；保持 **保持屏幕常亮（全速模式）** 开启（最低亮度 + 80% 旁路供电），防止 Android 息屏后限制 CPU 大核。
- **蓝牙 RFCOMM 桥接**：`python3 bin/tarkh-bridge.py --bt auto --port 8080`（纯 Python 3 标准库，零外部依赖）。
- **桌面端干净退出清理与散热建议**：退出 Tarkh Desktop 时自动干净终止所有子进程与 USB-C 桥接，零残留进程。散热建议请参阅 [`docs/PHONE-COOLING-GUIDE.md`](../../PHONE-COOLING-GUIDE.md)，桌面端详情请参阅 [`docs/DESKTOP-GUIDE.md`](../../DESKTOP-GUIDE.md)。
