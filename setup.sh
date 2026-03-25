#!/usr/bin/env bash
# Moblio Agent — Debian Setup Script
# Run as root: sudo bash setup.sh

set -euo pipefail

APP_DIR="/opt/moblio"
APP_USER="moblio"

echo "=== Moblio Agent Setup ==="

# 1. Install system dependencies
echo "[1/6] Installing system packages..."
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip

# 2. Create service user
echo "[2/6] Creating service user..."
if ! id "$APP_USER" &>/dev/null; then
    useradd --system --home-dir "$APP_DIR" --shell /usr/sbin/nologin "$APP_USER"
fi

# 3. Copy application files
echo "[3/6] Setting up application directory..."
mkdir -p "$APP_DIR/data"
cp -r server.py agent.py proactive.py apify_mcp.py memory.py requirements.txt static/ "$APP_DIR/"

# 4. Create virtual environment and install dependencies
echo "[4/6] Installing Python dependencies..."
python3 -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --quiet --upgrade pip
"$APP_DIR/venv/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"

# 5. Set up .env file
if [ ! -f "$APP_DIR/.env" ]; then
    echo "[5/6] Creating .env from template..."
    cp .env.example "$APP_DIR/.env"
    echo ""
    echo "  *** IMPORTANT: Edit /opt/moblio/.env and add your OPENAI_API_KEY ***"
    echo ""
else
    echo "[5/6] .env already exists, skipping..."
fi

# Set ownership
chown -R "$APP_USER:$APP_USER" "$APP_DIR"

# 6. Install and start systemd service
echo "[6/6] Installing systemd service..."
cp moblio.service /etc/systemd/system/moblio.service
systemctl daemon-reload
systemctl enable moblio.service
systemctl start moblio.service

echo ""
echo "=== Setup complete ==="
echo ""
echo "  Status:  systemctl status moblio"
echo "  Logs:    journalctl -u moblio -f"
echo "  Config:  /opt/moblio/.env"
echo "  Web UI:  http://$(hostname -I | awk '{print $1}'):8080"
echo ""
echo "  Next step: edit /opt/moblio/.env with your API keys, then restart:"
echo "    - OPENAI_API_KEY (required)"
echo "    - APIFY_API_KEY  (for real-time carrier scraping)"
echo "    - REDIS_URL      (for persistent user memory)"
echo "    sudo systemctl restart moblio"
echo ""
