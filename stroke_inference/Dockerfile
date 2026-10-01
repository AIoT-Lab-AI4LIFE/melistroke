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

# The architecture creates Clinical-Longformer before loading HACED weights.
# Cache the public encoder/tokenizer in the image so runtime needs no network.
RUN python -c "from transformers import AutoModel, AutoTokenizer; n='yikuan8/Clinical-Longformer'; AutoTokenizer.from_pretrained(n); AutoModel.from_pretrained(n)" \
    && chmod -R a+rX /opt/huggingface

COPY src/ /app/src/
COPY stroke_inference/ /app/stroke_inference/
COPY configs/haced_stroke.yaml /app/configs/haced_stroke.yaml
COPY data/stroke_prediction_standard_v2_1/icd_vocab.json /app/data/stroke_prediction_standard_v2_1/icd_vocab.json

ENV HF_HUB_OFFLINE=1
USER nobody:nogroup
EXPOSE 8000
CMD ["uvicorn", "stroke_inference.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
