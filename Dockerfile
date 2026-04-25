FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies for both environment API and dashboard
COPY environment/requirements.txt /tmp/env_requirements.txt
COPY dashboard/requirements.txt /tmp/dash_requirements.txt
RUN pip install --no-cache-dir -r /tmp/env_requirements.txt \
    && pip install --no-cache-dir -r /tmp/dash_requirements.txt

# Copy both environment and dashboard code
COPY environment/app /app/environment/app
COPY dashboard/app /app/dashboard/app

# Copy the combined server entrypoint
COPY server.py /app/server.py

# Hugging Face Spaces require listening on port 7860
# DATABASE_URL must be set as a HF Space secret
EXPOSE 7860

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
