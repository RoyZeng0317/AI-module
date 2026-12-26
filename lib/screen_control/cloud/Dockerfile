# 模型自己的 Linux 電腦：虛擬螢幕＋視窗管理員＋Chromium＋lib/screen_control。
# 建置：python -m lib.screen_control.cloud_computer start（第一次會自動建置，下載約 1.3 GB，占用約 4 GB）
FROM mcr.microsoft.com/playwright/python:v1.66.1-noble

RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb openbox xdotool x11vnc novnc websockify python3-tk python3-opencv python3-numpy python3-pil python3-evdev \
        fonts-noto-cjk fonts-wqy-zenhei fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --break-system-packages "mss>=9" "pynput>=1.8" websocket-client

WORKDIR /opt/sinco
COPY . lib/screen_control/
RUN touch lib/__init__.py && install -m 755 lib/screen_control/cloud/start.sh /usr/local/bin/sinco-start \
    && install -d -o pwuser -g pwuser /home/pwuser/profile
ENV DISPLAY=:1 LANGUAGE=zh_TW PYTHONDONTWRITEBYTECODE=1
USER pwuser
CMD ["sinco-start"]
