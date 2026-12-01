FROM tensorflow/tensorflow:2.15.0-gpu

WORKDIR /app

# Instalar dependencias del sistema necesarias
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --ignore-installed blinker && pip install --no-cache-dir -r requirements.txt

# Copiar archivos base del patrón DTBlock
COPY manifest.json required_tags.json output_tags.json params.json dtblock.py ./

# Copiar código fuente
COPY src/ ./src/

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/src/ml/models && \
    chown -R appuser:appuser /app

USER appuser

ENV FLASK_APP=src/ml/app.py
ENV FLASK_RUN_HOST=0.0.0.0
ENV FLASK_RUN_PORT=5000

# El PYTHONPATH es necesario para que src/ml/app.py encuentre dtblock.py en /app
ENV PYTHONPATH=/app

EXPOSE 5000 9600

CMD ["python", "src/ml/app.py"]
