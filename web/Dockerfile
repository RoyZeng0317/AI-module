# 後端（web/backend/app.py）的容器。後端會用到 lib/、tranning/、app/command/、data/，
# 所以要在專案根目錄建置：
#
#   docker build -f web/Dockerfile -t ai-module-backend .
#   docker run -p 8080:8080 ai-module-backend
#
# 哪些檔案不可以進映像檔（.env、個人紀錄…）寫在 web/Dockerfile.dockerignore。
# 帳號、對話紀錄存在 /app/memory，容器刪掉就會不見；要保留請加 -v ai-module-memory:/app/memory

FROM python:3.13-slim

# libgl1/libglib2.0-0: runtime libs opencv-python-headless still dynamically
# links against even without GUI support.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY web/backend/requirements.txt web/backend/requirements.txt
# 容器裡沒有顯示卡，先裝 CPU 版的 torch，映像檔會小好幾 GB
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r web/backend/requirements.txt

COPY app/command app/command
COPY data data
COPY lib lib
COPY tranning tranning
COPY web/admin/frontend web/admin/frontend
COPY web/backend web/backend

# HOST：預設只聽 localhost，容器外會連不到
ENV PORT=8080 HOST=0.0.0.0
EXPOSE 8080

CMD ["python", "web/backend/app.py"]
