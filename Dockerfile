FROM python:3.11-slim

WORKDIR /srv

# Packages first: this slow step is reused until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY app/ app/

# Run as a normal user, who may write only to /data and their home folder.
RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser

# Everything that must outlive the container goes into /data.
ENV PYTHONUNBUFFERED=1 \
    CHROMA_PATH=/data/chroma_db \
    USERS_DB_PATH=/data/users.db \
    HF_HOME=/data/models

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
