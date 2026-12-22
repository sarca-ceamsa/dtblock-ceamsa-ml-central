FROM tensorflow/tensorflow:2.21.0-gpu

WORKDIR /app

# Instalar dependencias del sistema necesarias y parches de seguridad (sin alterar python3 del entorno TF)
RUN apt-mark hold 'python3*' && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get upgrade -y && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --ignore-installed blinker && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir --upgrade pip "setuptools>=78.1.1" "keras>=3.15.0" wheel certifi Werkzeug PyMySQL pyasn1 urllib3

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

HEALTHCHECK --interval=15s --timeout=5s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/api/models')" || exit 1

CMD ["python", "src/ml/app.py"]
