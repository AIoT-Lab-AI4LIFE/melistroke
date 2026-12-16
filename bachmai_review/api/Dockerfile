FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Source modes can depend on the checkout umask. Both runtime users need read access.
RUN chmod -R u=rwX,go=rX /app
USER 10001:10001
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000","--no-access-log","--no-server-header"]
