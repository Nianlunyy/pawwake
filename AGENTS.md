# Pawwake Workspace Guidelines

本仓库为 **Pawwake** 后端网关 + **AGY ACP 云端盒子 (`agy_box`)** 项目。新会话在修改代码、排错或给出部署/运维命令时，请务必遵循以下约定。

## 1. 三端架构与发布路径

| 组件 | 源码位置 | 运行环境 | 更新方式 |
| :--- | :--- | :--- | :--- |
| **Pawwake 后端网关** | 本仓库（除 `agy_box/` 外，如 `routes/`、`agy_bridge.py` 等） | Render | `git push` 后在 Render 控制台点击 **Manual Deploy → Deploy latest commit** |
| **AGY 云端盒子** | 本仓库 `agy_box/` | GCP `e2-micro` VM (`pawwake-agy-box`) | **使用下方热更新命令**（禁止重跑 `install.sh`） |
| **Web 前端** | 独立前端仓库 `cuplivo-web` | Cloudflare Workers | 在前端仓库执行 `npm run deploy` |

## 2. GCP 小机 (`pawwake-agy-box`) 运维铁律

1. **无公网 IPv4，访问外网/GitHub 必须走本地 WARP SOCKS5 代理**：
   - 代理地址：`socks5h://127.0.0.1:40000`
   - 在小机上直接执行 `git clone` / `curl` 访问 GitHub 会因纯 IPv6 超时失败，必须加 `ALL_PROXY=socks5h://127.0.0.1:40000`。
2. **小机上不常驻 `~/pawwake` 目录**：
   - 运行目录为 `/opt/pawwake-agy-box/agy_box/`，运行用户为 `pawwake-box`，环境变量位于 `/etc/pawwake-agy-box/env`。
   - **日常修 bug 不要重跑 `sudo bash agy_box/install.sh`**（避免重复安装依赖卡在无代理网络或影响已有配置）。
3. **标准热更新命令**（改动已 `git push` 后在小机执行）：
   ```bash
   ALL_PROXY=socks5h://127.0.0.1:40000 git clone --depth 1 https://github.com/Nianlunyy/pawwake.git /tmp/pawwake-upd && sudo cp -f /tmp/pawwake-upd/agy_box/*.py /opt/pawwake-agy-box/agy_box/ && sudo chown -R pawwake-box:pawwake-box /opt/pawwake-agy-box/agy_box && rm -rf /tmp/pawwake-upd && sudo systemctl restart pawwake-agy-box
   ```
   查看重连日志：
   ```bash
   sudo journalctl -u pawwake-agy-box -n 20
   ```
4. **夜间自动休眠计划**：
   - 小机已配置 `/etc/cron.d/pawwake-agy-box-sleep`：北京时间 `01:00` 停止 `pawwake-agy-box` 服务（配合 Render 免费层休眠），`08:28` 自动重启。若在该时段发现盒子离线，属于正常休眠。

## 3. 安全与开发约束

- **禁止**修改 `agy` CLI 二进制文件，保持纯净陪伴人格配置（`.agents/agents/pawwake-companion.md`）。
- **禁止**在本地 Mac 运行 `agy_box` 或落盘对话记录；小机使用独立 Google 副号物理隔离。
- **单进程内存红线**：小机仅 1GB RAM（+2GB Swap），保持全局最多 1 个活跃 `agy acp` 进程。
- **路由与前缀约定**：前端 Google/Vertex 通道会自动给模型加 `google/` 前缀（如 `google/agy/gemini-4-carbon`），`agy_bridge.py` 需兼容可选 `<provider>/` 前缀；`skip_conversation_log=True`（标题生成）和 `is_auto_wake=True`（自动唤醒）请求固定走 `shared.DEFAULT_MODEL`（Vertex），不走 AGY。
- **测试验证**：修改后端或 `agy_box` 后，使用本仓库虚拟环境 `./venv/bin/python -m unittest -v test_agy_box.py` 回归验证。
- **架构与提示词偏好**：
  - **保缓存、减少 429**：严禁在稳定前缀（system prompt / 分区缓存断点之前）中插入动态变化内容或破坏前缀一致性；上游限流时优先退避冷却/保守重试，避免连环补刀放大 429。
  - **陪伴语境与称呼规范**：凡是发给模型的提示词（含重排、记忆提取、摘要、工具描述、系统提示等），**一律用「阿狸」指代用户**，避免使用生硬的「用户 / user」；同时保持自然、有温度的陪伴语境，**措辞不要过分冷硬、公文化或机械指令化**，以免破坏角色人设与聊天氛围。
