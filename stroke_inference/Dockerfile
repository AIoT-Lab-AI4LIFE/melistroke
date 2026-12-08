FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1 \
    HACED_NOTE_ENCODER_PATH=/app/stroke_inference/models/phobert-base-v2 \
    HACED_DEVICE=cpu

WORKDIR /app

COPY stroke_inference/requirements.txt /app/stroke_inference/requirements.txt
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/stroke_inference/requirements.txt

ENV MPLCONFIGDIR=/tmp/matplotlib

COPY src/ /app/src/
COPY stroke_inference/ /app/stroke_inference/
COPY configs/haced_stroke_internal_admission.yaml /app/configs/haced_stroke_internal_admission.yaml
COPY data/internal_stroke_admission_v3/icd_vocab_hybrid.json /app/data/internal_stroke_admission_v3/icd_vocab_hybrid.json
RUN --network=none python -c "import os; from transformers import AutoModel, AutoTokenizer; n=os.environ['HACED_NOTE_ENCODER_PATH']; AutoTokenizer.from_pretrained(n, local_files_only=True); AutoModel.from_pretrained(n, local_files_only=True)" \
    && chmod -R a+rX /app/data /app/configs /app/stroke_inference/artifacts /app/stroke_inference/models

USER nobody:nogroup
EXPOSE 8000
CMD ["uvicorn", "stroke_inference.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
