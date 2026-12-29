FROM python:3.12-slim

RUN useradd --create-home --uid 10001 gateway
WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY llm_gateway ./llm_gateway
RUN pip install --no-cache-dir . && rm -rf /root/.cache
# The mock LLM and demo config are included so the Docker demo runs without an API key.
COPY tests/__init__.py tests/fake_llm.py ./tests/
COPY examples ./examples

# A volume mounted here belongs to the gateway user, so budgets survive a new container.
RUN mkdir /data && chown gateway /data
USER gateway
EXPOSE 8100
HEALTHCHECK --interval=5s --timeout=3s --retries=10 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/healthz', timeout=2)"
ENTRYPOINT ["llm-gateway"]
CMD ["--config", "/config/config.yaml", "serve", "--host", "0.0.0.0", "--port", "8100"]
