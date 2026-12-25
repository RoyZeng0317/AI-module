#!/bin/bash
# 容器裡的主程式。Chromium 關掉或當掉會自動重開。
set -u
rm -f /tmp/.X1-lock /tmp/.X11-unix/X1
Xvfb :1 -screen 0 1280x800x24 -nolisten tcp &
for _ in $(seq 50); do [ -S /tmp/.X11-unix/X1 ] && break; sleep 0.1; done
openbox 2>/dev/null &
# 只在有密碼時開放觀看；連接埠由 docker 綁在本機 127.0.0.1
if [ -n "${VNC_PASSWORD:-}" ]; then
    (umask 077; printf '%s\n' "$VNC_PASSWORD" > /tmp/vncpass)
    x11vnc -display :1 -passwdfile /tmp/vncpass -forever -shared -localhost -rfbport 5900 -quiet >/dev/null 2>&1 &
    websockify --web /usr/share/novnc 6080 127.0.0.1:5900 >/dev/null 2>&1 &
    unset VNC_PASSWORD
fi
CHROME=$(ls -d /ms-playwright/chromium-*/chrome-linux*/chrome | head -1)
while true; do
    rm -f /home/pwuser/profile/Singleton*
    # --no-sandbox：容器不給 Chromium 建自己沙箱需要的權限，隔離由容器本身負責
    "$CHROME" --no-sandbox --test-type --no-first-run --hide-crash-restore-bubble --no-default-browser-check --disable-gpu \
        --user-data-dir=/home/pwuser/profile --remote-debugging-address=127.0.0.1 --remote-debugging-port=9222 \
        --window-position=0,60 --window-size=1280,740 --lang=zh-TW ${CHROME_FLAGS:-} about:blank >/tmp/chrome.log 2>&1
    sleep 1
done
