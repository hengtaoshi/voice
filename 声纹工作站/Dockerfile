FROM python:3.12-slim

WORKDIR /srv/workstation

COPY 声纹工作站/requirements.txt .
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple \
    -r requirements.txt

# 构建上下文是 AI部署 根（compose: context ..），路径从根算起
COPY seed_engine.py seed_export.py ./
COPY 声纹工作站/app ./app
COPY 网页demo/index.html ./app/static/index.html

# 数据（上传音频/数据库）放挂载卷，容器重建不丢
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
