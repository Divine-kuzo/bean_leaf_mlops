#!/usr/bin/env bash
# Runs FastAPI + Streamlit behind nginx in one container (Render sets $PORT).
set -euo pipefail

PORT="${PORT:-10000}"
sed "s/__PORT__/${PORT}/" /app/deploy/nginx.render.conf > /etc/nginx/conf.d/default.conf
rm -f /etc/nginx/sites-enabled/default

uvicorn app.api:app --host 127.0.0.1 --port 8000 --root-path /api &
API_URL="http://127.0.0.1:8000" streamlit run app/ui.py \
    --server.port 8501 --server.address 127.0.0.1 --server.headless true &
nginx -g "daemon off;" &

# If any process dies, exit so Render restarts the container.
wait -n
exit $?
