# The live demo (ai_reviewer/web.py). The GitHub Action does not use this image.
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 10001 --no-create-home app
WORKDIR /app
COPY pyproject.toml README.md ./
COPY ai_reviewer ./ai_reviewer
COPY models ./models
# Editable, because the model is looked up next to the package.
RUN pip install --no-cache-dir -e ".[web]"
USER 10001
EXPOSE 8000
# exec, so that uvicorn receives the stop signal itself. Hosts such as Render set PORT.
CMD ["sh", "-c", "exec uvicorn ai_reviewer.web:app --host 0.0.0.0 --port ${PORT:-8000}"]
