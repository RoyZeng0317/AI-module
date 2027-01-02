# 網頁後端（web/backend/app.py）的正式環境映像檔。後端會用到 lib/、tranning/、app/command/、
# data/，所以要在專案根目錄建置；一般用 docker compose 就好（見 docker-compose.yml）：
#
#   docker compose up -d --build
#
# 哪些檔案會放進映像檔寫在 web/Dockerfile.dockerignore。沒有顯示卡，全部用 CPU。

FROM python:3.13-slim

RUN useradd --uid 10001 --create-home sinco

WORKDIR /app

# 看圖用的 YOLO 權重先放進來：第一次辨識不用等下載，沒有網路也能用
ADD --chmod=644 --checksum=sha256:9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt ./
ADD --chmod=644 --checksum=sha256:401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7 \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt ./
ADD --chmod=644 --checksum=sha256:9f6546f33a70d910e2cd6dcca5265c4617b5670b19a1f287c39e99258bade01a \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-cls.pt ./
ADD --chmod=644 --checksum=sha256:21ffa3718c577ac23e708e4c0544c49a20682efa03914d5f816166b54e8fd3fe \
    https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m-oiv7.pt ./

# CPU 版的 torch 比預設的小好幾 GB。版本固定在 constraints.txt，每次建置的結果才會一樣
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY web/backend/requirements.txt web/backend/constraints.txt web/backend/
# （--no-deps：那個來源的其他套件版本不齊，相依套件由下一行從 PyPI 安裝）
RUN pip install --no-cache-dir --no-deps -c web/backend/constraints.txt torch torchvision --index-url "$TORCH_INDEX" \
    && pip install --no-cache-dir -c web/backend/constraints.txt -r web/backend/requirements.txt \
    # ultralytics 帶進來的 opencv-python 需要桌面圖形函式庫，又和 headless 版放在同一個資料夾；只留 headless
    && pip uninstall -y opencv-python opencv-python-headless \
    && pip install --no-cache-dir --no-deps -c web/backend/constraints.txt opencv-python-headless

COPY app/command app/command
COPY data data
COPY lib lib
COPY tranning tranning
COPY web/admin/frontend web/admin/frontend
COPY web/backend web/backend

# 沒執行 git lfs pull 時，.pt 只是一百多個位元組的文字；在這裡就停下來，不要等到使用者聊天才出錯
RUN pointers=$(find tranning -name '*.pt' -size -2 -exec grep -l '^version https://git-lfs' {} +); \
    if [ -n "$pointers" ]; then echo "這些模型檔還沒下載，請先執行 git lfs pull："; echo "$pointers"; exit 1; fi

# 程式用一般使用者執行，只有這幾個資料夾能寫入（data/dialogue 放等管理員審核的候選資料）
RUN for folder in memory output data/dialogue lib/stocks_runs lib/taiwan_tts_checkpoints; do \
        mkdir -p "$folder" && chown -R sinco:sinco "$folder"; done
USER sinco
# 先建立 ultralytics 的設定檔，並關掉它的使用統計回傳
ENV YOLO_CONFIG_DIR=/home/sinco/.config
RUN python -c "from ultralytics import settings; settings.update(sync=False)"

# HOST：預設只聽 localhost，容器外會連不到。YOLO_AUTOINSTALL：執行中不要自己安裝套件
ENV PORT=8080 HOST=0.0.0.0 TZ=Asia/Taipei PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    YOLO_AUTOINSTALL=false
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --start-interval=3s --retries=3 \
    CMD ["python", "web/backend/healthcheck.py"]

CMD ["python", "web/backend/app.py"]
