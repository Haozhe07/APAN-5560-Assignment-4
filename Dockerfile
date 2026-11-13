FROM python:3.13-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /usr/local/bin/uv
WORKDIR /code
ENV OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
RUN uv pip install --no-deps https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
COPY app ./app
COPY helper_lib ./helper_lib
COPY models/generator.pt models/cnn_cifar10.pt models/diffusion.pt models/ebm.pt ./models/
EXPOSE 80
CMD ["uv", "run", "--frozen", "fastapi", "run", "app/main.py", "--host", "0.0.0.0", "--port", "80"]
