FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY main.ipynb .

ENV PYTHONPATH=/app

CMD ["jupyter", "nbconvert", "--to", "notebook", "--execute", "main.ipynb", "--output", "runs/main_executed.ipynb", "--ExecutePreprocessor.timeout=-1"]