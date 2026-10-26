FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/opt/huggingface \
    HACED_DEVICE=cpu

WORKDIR /app

COPY stroke_inference/requirements.txt /app/stroke_inference/requirements.txt
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/stroke_inference/requirements.txt

ENV MPLCONFIGDIR=/tmp/matplotlib

# The selected HACED checkpoint uses PhoBERT-v2 on original Vietnamese notes.
# Cache the exact encoder/tokenizer so runtime needs no network.
RUN python -c "from transformers import AutoModel, AutoTokenizer; n='vinai/phobert-base-v2'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)" \
    && chmod -R a+rX /opt/huggingface

COPY src/ /app/src/
COPY stroke_inference/ /app/stroke_inference/
COPY configs/haced_stroke_internal_admission.yaml /app/configs/haced_stroke_internal_admission.yaml
COPY data/internal_stroke_admission_v3/icd_vocab_hybrid.json /app/data/internal_stroke_admission_v3/icd_vocab_hybrid.json
RUN chmod -R a+rX /app/data /app/configs /app/stroke_inference/artifacts

ENV HF_HUB_OFFLINE=1
USER nobody:nogroup
EXPOSE 8000
CMD ["uvicorn", "stroke_inference.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
