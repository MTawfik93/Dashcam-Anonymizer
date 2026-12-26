# CPU image: CLI by default, Gradio demo with `--entrypoint python ... app.py`.
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[app]"
COPY app.py ./
COPY configs ./configs

# Download the models at build time so containers start instantly and work offline.
RUN python -c "from dashcam_anonymizer import Anonymizer, AnonymizerConfig; Anonymizer(AnonymizerConfig(device='cpu'))"

ENV GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
ENTRYPOINT ["dashcam-anonymize"]
CMD ["--help"]
