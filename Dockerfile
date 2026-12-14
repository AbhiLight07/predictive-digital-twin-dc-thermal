FROM python:3.11-slim

WORKDIR /app

# LightGBM OpenMP runtime dependency
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.110" \
    "uvicorn[standard]>=0.29" \
    "pydantic>=2.6" \
    "pandas>=2.0.0" \
    "numpy>=1.24.0" \
    "pyarrow>=12.0.0" \
    "scikit-learn>=1.2.0" \
    "lightgbm>=4.0.0" \
    "scipy>=1.10.0" \
    "pyyaml>=6.0"

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts/run_twin3d.py ./scripts/run_twin3d.py
COPY twin3d ./twin3d
COPY models/twin ./models/twin

RUN pip install --no-cache-dir --no-deps -e .

ENV TTWIN_DEMO_MODE=auto

EXPOSE 8000

CMD ["sh", "-c", "python scripts/run_twin3d.py --host 0.0.0.0 --port ${PORT:-8000} --no-browser"]
