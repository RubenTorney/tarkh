# 将手机作为算力服务器 — USB-C Web UI、Tarkh Desktop 与蓝牙接力（`v1.3.0`）

**Tarkh `v1.3.1`** 可将任意主流 Android 智能手机变成一台 **100% 隐私、零云端、兼容 OpenAI 协议的移动算力与智能体服务器**（固定端口 `:8080`，支持持久化可轮换 Bearer API 密钥、**原生 OpenAI `tools`/`tool_calls`**、内置**免安装 Web UI + 模型库**，以及**免 Root 的最高 `6.06 GiB` Vulkan KGSL 不可换出内存锁定**），全面覆盖**四大原生移动引擎（`Nanbeige4.3-3B`、`Qwen4-35B-A3B`、`MiniCPM5-15B-A2.5B`、`Inkling-2-Mini`）**与完整的 **Tarkh 移动端智能体模型库**。

<p align="center">
  <img src="../../../reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity 与算力服务器架构 — USB-C Web UI、Tarkh Desktop、蓝牙平板配对与树莓派 5" />
</p>

---

## 选择你的使用模式（切换零模型重载！）

在 Tarkh `v1.3.1` 中，`quanta_core` **始终严格绑定在 `127.0.0.1:8080`**，并对每一次 `/v1/*` 请求强制校验 Bearer API 密钥。

| 模式 | 访问方式 | 延迟 / 功耗 | 适用场景 |
|---|---|---|---|
| **模式 1 · USB-C Web UI + 模型库** | `adb forward` 后在任意电脑浏览器打开 `http://127.0.0.1:8080/` | `<0.3 ms` · 免安装 | 即开即用的浏览器对话 + 在电脑上直接切换手机模型 |
| **模式 2 · `tarkh-desktop` 重客户端** | `./tarkh-desktop-linux-x86_64`（`700 KB` 静态 Rust） | `<0.3 ms` · `⚡ KV Cache %` | 多文件本地代码编辑器 + `@file` 上下文固定 + 局域网网关 |
| **模式 3 · 蓝牙接力 Continuity（手机 ↔ 平板 / 电脑）** | **Tarkh Continuity (`Host \| Client`)** 或 `bin/tarkh-bridge.py --bt` | `~15 ms` · 低功耗，**无 Wi-Fi 耗电** | 手机放口袋，通过 45W PD 供电驱动三星平板或笔记本电脑 |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 浅色模式" /></a><br/>
      <sub><b>USB-C Web UI（免安装）</b> — 圆角浮动横幅 + 实时流式对话 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">观看 1.0× MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 模型库" /><br/>
      <sub><b>内置 Web 模型库</b> — 直接在电脑浏览器中切换当前加载的模型</sub>
    </td>
  </tr>
</table>

---

## 30 秒快速上手

### 第 1 步 — 在手机上加载模型
1. *（可选 — 额外腾出 +1.5 至 +2.5 GiB 可用内存！）* 点击 **Models → Engine → Purge background RAM（模型 → 引擎 → 清理后台内存）**，或通过 USB 运行：
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 加载任意 `v1.3.0` 模型（通过 **Models → Gallery** 下载，或零拷贝拖放至 `/Android/media/dev.quanta.quanta_app/models/`）：
   - **`Nanbeige4.3-3B Tarkh Boost`**（`2.46 GiB`，`0%` 剪枝，`80.4%` 综合分，搭配 `nanbeige43-dflash2-q4.pack` 在 S24U 达 **`19.9 tok/s`**）。
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`**（`15.42 GiB` / `--vk-lock` 锁存 `6.06 GiB`，`8.9/10`，搭配 `246 MiB` Dec-7 `SymQ2` MTP 达 **`10.91–15.08 tok/s`**）。
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`**（`5.74 GiB`，`0` swap，短文本 **`24.13 tok/s`** / **`16K` 达 `15.69 tok/s`**）。
   - **`Inkling-2-Mini v3-Turbo`**（`3.17 GiB`，**`4K` 达 `28.5 tok/s`** / **`128K` 达 `19.3 tok/s`**）。
3. 在手机上打开 **Models → Share（模型 → 共享）**，复制你的持久化 API 密钥，并选择 **USB-C** 或 **蓝牙（Bluetooth）**。

---

### 模式 1 — USB-C（Web UI + OpenAI API + 模型库）

```bash
# 一次性建立 USB 隧道（也可运行 ./bin/tarkh-usb-connect.sh 8080 实现断线自动重连）
adb -d forward tcp:8080 tcp:8080

# 在任意浏览器打开免安装 Web UI 与模型库：
#   http://127.0.0.1:8080/

# 直接验证 OpenAI API 接口：
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### 模式 2 — `tarkh-desktop v1.3.1`（纯 Rust 重客户端，`700 KB`）

启动直连手机的超轻量瑞士单色极简桌面工作区（支持实时 **`⚡ KV Cache %`** 遥测、`@file` 上下文固定、默认关闭 Think 模式及浅/深色主题）：

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="通过 USB-C 连接的 Tarkh Desktop v1.3.0 曜石黑界面及实时 KV Cache 遥测" /></a><br/>
  <sub><b>USB-C 下的 Tarkh Desktop `v1.3.0`</b> — 实时 <code>⚡ KV Cache %</code> 遥测 + 代码工作区 · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">观看 1.0× MP4</a></sub>
</p>

---

### 模式 3 — 经典蓝牙 SPP / RFCOMM（`TKBT` v1）— 手机 ↔ 平板 与 手机 ↔ 电脑

在高铁、飞机或受限网络环境中完全离线运行，手机在 USB-PD 边充边用时**自身电量消耗极低**：

#### 手机 ↔ Android 平板（Tarkh Continuity）
1. 先在 Android 系统蓝牙设置中将手机与平板配对一次。
2. 在**手机**（算力主机）上：点击 **Continuity（`⇄`）** 图标 → 选择 **`Host`** → 打开 **Bluetooth / BLE** 开关。
3. 在**平板**（客户端）上：点击 **Continuity（`⇄`）** → 选择 **`Client`** → 选择你的手机（或扫描配对二维码）。此后平板上的每一次对话都将由手机本地引擎执行，并通过加密蓝牙实时流式返回！随时点击 **Use local（使用本地）** 即可切回平板本地运行。

#### 手机 ↔ 电脑 / 笔记本 / 树莓派（`bin/tarkh-bridge.py`）
1. 先在操作系统蓝牙设置中将手机与电脑配对一次。
2. 在手机上：打开 **Models → Share → Bluetooth**，开启 **Bluetooth RFCOMM Bridge**（如有需要，点击 **Make visible (Pair PC)**）。
3. 在电脑端执行（零第三方依赖——纯 Python 3.9+ 标准库，在 Linux 上采用现代 BlueZ 5 D-Bus `ProfileManager1`）：
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # 或显式指定手机的蓝牙 MAC 地址：
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. **Web UI（`http://127.0.0.1:8080/`）**与 **OpenAI API（`http://127.0.0.1:8080/v1`）**均可通过多路复用的 `TKBT` v1 分帧数据流完全一致地正常工作（可使用 `python3 bin/tarkh-bridge.py --self-test` 自检）。

---

## 接入 OpenCode（VS Code 集成终端或 CLI）

> **移动端提速技巧（`v1.3.0` 原生工具调用）：** 定义一个精简的 `"tarkh-builder"` 智能体，仅启用 `"tool_call": true` 与核心工具（`shell`、`write`、`read`、`edit`、`webfetch`）——可将提示词开销降低约 **`~7×`**，同时完整保留自主工具执行能力！（也可在 **Models → Share** 内直接点击 **OpenCode** 复制预填好的 JSON。）

将 `tarkh-phone` 添加至 `~/.config/opencode/opencode.json`：

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PERSISTENT_API_KEY>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh On-Device Engine",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh (USB-C / Bluetooth)",
      "mode": "primary",
      "model": "tarkh-phone/quanta-local",
      "prompt": "You are Tarkh, an expert coding agent running locally on a smartphone. Use tools concisely and write clean, complete code.",
      "tools": {
        "*": false,
        "shell": true,
        "bash": true,
        "read": true,
        "write": true,
        "edit": true,
        "webfetch": true
      }
    }
  }
}
```

```bash
opencode --agent tarkh-builder
```

---

## 接入 Claude Code、Cline、Roo Code、Aider 或 Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

接入 **Claude Code**（通过本地 LiteLLM 桥接）：
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 安全架构设计

- **`quanta_core` 从不对外暴露公网监听套接字**：引擎始终仅绑定 `127.0.0.1:8080`，并在每一次 `/v1/*` 请求中强制校验 `Authorization: Bearer <tk-...>`。
- **蓝牙 RFCOMM 桥接默认为手动按需开启**：需通过操作系统级加密蓝牙配对（Android 12+ 需要 `BLUETOOTH_CONNECT` 权限），并在端到端链路中继续强制校验 Bearer API 密钥。
- 当你点击 **Stop sharing（停止共享）**、卸载模型或关闭 Tarkh 时，所有远程桥接服务都会立即自动停止。
