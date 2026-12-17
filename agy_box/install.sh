#!/usr/bin/env bash
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  echo "请使用 sudo 运行本安装脚本: sudo bash agy_box/install.sh"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="/opt/pawwake-agy-box"
ENV_DIR="/etc/pawwake-agy-box"
ENV_FILE="${ENV_DIR}/env"
BOX_USER="pawwake-box"

echo "=== [1/5] 检查并初始化 2GB Swap (e2-micro 1GB 内存防爆) ==="
SWAP_MB=$(free -m | awk '/^Swap:/ {print $2}')
if [ "${SWAP_MB:-0}" -lt 1800 ]; then
  if [ ! -f /swapfile ]; then
    fallocate -l 2G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
  fi
  swapon /swapfile || true
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' >> /etc/fstab
  fi
  echo 'vm.swappiness=20' > /etc/sysctl.d/99-pawwake-swap.conf
  sysctl -p /etc/sysctl.d/99-pawwake-swap.conf || true
fi
free -h

echo "=== [2/5] 创建隔离用户与官方 CLI 禁写/禁执行安全策略 ==="
id -u "${BOX_USER}" >/dev/null 2>&1 || useradd -m -s /bin/bash "${BOX_USER}"
CLI_DIR="/home/${BOX_USER}/.gemini/antigravity-cli"
install -d -m 700 -o "${BOX_USER}" -g "${BOX_USER}" "${CLI_DIR}"
cat > "${CLI_DIR}/settings.json" <<'JSON'
{
  "toolPermission": "request-review",
  "permissions": {
    "allow": [
      "mcp(pawwake/*)"
    ],
    "deny": [
      "write_file(*)",
      "command(*)",
      "unsandboxed(*)",
      "execute_url(*)"
    ]
  }
}
JSON
chown "${BOX_USER}:${BOX_USER}" "${CLI_DIR}/settings.json"
chmod 600 "${CLI_DIR}/settings.json"

echo "=== [3/5] 部署 agy_box 代码与 Python 虚拟环境 ==="
install -d -m 755 "${APP_DIR}/agy_box"
cp -f "${SCRIPT_DIR}"/*.py "${APP_DIR}/agy_box/"
cp -f "${SCRIPT_DIR}/requirements.txt" "${APP_DIR}/agy_box/requirements.txt"
chown -R "${BOX_USER}:${BOX_USER}" "${APP_DIR}"

if [ ! -d "${APP_DIR}/venv" ]; then
  python3 -m venv "${APP_DIR}/venv"
fi
"${APP_DIR}/venv/bin/pip" install --upgrade pip
"${APP_DIR}/venv/bin/pip" install -r "${APP_DIR}/agy_box/requirements.txt"
chown -R "${BOX_USER}:${BOX_USER}" "${APP_DIR}/venv"

echo "=== [4/5] 生成环境变量模板 (${ENV_FILE}) ==="
install -d -m 700 -o "${BOX_USER}" -g "${BOX_USER}" "${ENV_DIR}"
if [ ! -f "${ENV_FILE}" ]; then
  cat > "${ENV_FILE}" <<'ENV'
# 填入你的 Render 网关地址与强随机密钥 (chmod 600)
PAWWAKE_WS_URL=wss://<your-render-app>.onrender.com/ws/agy-box
PAWWAKE_MCP_URL=https://<your-render-app>.onrender.com/mcp-internal
AGY_BOX_TOKEN=<replace-with-strong-random-token>
AGY_MCP_BEARER_TOKEN=<replace-with-strong-random-mcp-token>
AGY_BIN=/home/pawwake-box/.local/bin/agy
AGY_BOX_PROXY=socks5h://127.0.0.1:40000
AGY_PING_INTERVAL=25
AGY_PONG_TIMEOUT=10
AGY_SESSION_IDLE_TTL=1800
ENV
fi
chown "${BOX_USER}:${BOX_USER}" "${ENV_FILE}"
chmod 600 "${ENV_FILE}"

echo "=== [5/5] 安装 systemd 守护服务 ==="
cp -f "${SCRIPT_DIR}/pawwake-agy-box.service" /etc/systemd/system/pawwake-agy-box.service
systemctl daemon-reload
systemctl enable pawwake-agy-box

echo ""
echo "=================================================================="
echo "⚠️  安全红线提醒（账号物理隔离）："
echo "    请务必使用【独立 Google 副号】执行登录，严禁混用 GCP/Vertex 主账号！"
echo "    登录命令："
echo "    sudo -H -u ${BOX_USER} /home/${BOX_USER}/.local/bin/agy acp --login"
echo ""
echo "    编辑环境变量后启动服务："
echo "    sudo nano ${ENV_FILE}"
echo "    sudo systemctl restart pawwake-agy-box"
echo "    sudo journalctl -u pawwake-agy-box -f"
echo "=================================================================="
