"""
dtblock.py — Librería estándar DTBlock v2.0 para PLATGDIA
═══════════════════════════════════════════════════════════
Cualquier ML del sistema solo necesita:
  1. required_tags.json  → declara qué inputs necesita y cómo leerlos
  2. output_tags.json    → declara qué escribe en la BD
  3. predictor.py        → implementa predict(data: dict) -> dict

dtblock se encarga de TODO lo demás:
  - Esperar a que la API esté lista
  - Cargar el mapeo desde el ML Configurator
  - Leer datos según el modo declarado (latest / history)
  - Llamar a predict()
  - Escribir resultados via API
  - Bucle con SCAN_INTERVAL
"""

import os
import time
import json
import logging
import requests

import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("dtblock")

# ── Variables de entorno estándar (iguales en todos los MLs) ─────────────────
API_URL        = os.getenv("API_URL",        "http://api:8000")
ML_MAPPING_URL = os.getenv("ML_MAPPING_URL", "http://ml_configurator:9500/ml_mapping.json")
SCAN_INTERVAL  = int(os.getenv("SCAN_INTERVAL", "60"))

# Rutas de configuración dentro del contenedor
REQUIRED_TAGS_PATH = os.getenv("REQUIRED_TAGS_PATH", "/app/required_tags.json")
OUTPUT_TAGS_PATH   = os.getenv("OUTPUT_TAGS_PATH",   "/app/output_tags.json")


# ── Servidor HTTP interno del bloque ─────────────────────────────────────────
BLOCK_SERVER_PORT = int(os.getenv("BLOCK_SERVER_PORT", "9600"))

class _BlockHandler(BaseHTTPRequestHandler):
    """Sirve los ficheros de configuración del bloque via HTTP."""

    FILES = {
        "/required_tags.json": REQUIRED_TAGS_PATH,
        "/output_tags.json":   OUTPUT_TAGS_PATH,
        "/manifest.json":      "/app/manifest.json",
    }

    def do_GET(self):
        path = self.FILES.get(self.path)
        if path and os.path.exists(path):
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # Silenciar logs del servidor HTTP


def _start_block_server():
    server = HTTPServer(("0.0.0.0", BLOCK_SERVER_PORT), _BlockHandler)
    logger.info(f"Block server escuchando en :{BLOCK_SERVER_PORT}")
    server.serve_forever()


def start_block_server():
    """Arranca el servidor HTTP del bloque en un hilo separado."""
    t = threading.Thread(target=_start_block_server, daemon=True)
    t.start()


# ── Carga de configuración del bloque ────────────────────────────────────────

def load_block_config() -> tuple[dict, dict]:
    """
    Lee required_tags.json y output_tags.json del bloque.
    Devuelve (required_tags, output_tags)
    """
    with open(REQUIRED_TAGS_PATH, "r", encoding="utf-8") as f:
        required = json.load(f)
    with open(OUTPUT_TAGS_PATH, "r", encoding="utf-8") as f:
        outputs = json.load(f)

    logger.info(f"Inputs requeridos: {list(required.keys())}")
    logger.info(f"Outputs declarados: {list(outputs.keys())}")
    return required, outputs


# ── Espera de API ─────────────────────────────────────────────────────────────

def wait_for_api(retries: int = 20, delay: int = 5):
    """Espera a que la API esté disponible antes de arrancar."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(f"{API_URL}/health", timeout=3)
            if resp.status_code == 200:
                logger.info("✅ API disponible.")
                return
        except Exception:
            pass
        logger.warning(f"[{attempt}/{retries}] API no disponible, reintentando en {delay}s...")
        time.sleep(delay)
    raise RuntimeError(f"API no disponible en {API_URL} tras {retries} intentos.")


# ── Mapeo desde ML Configurator ───────────────────────────────────────────────

def load_mapping(required: dict, retries: int = 10, delay: int = 5) -> dict:
    """
    Descarga el ml_mapping.json y valida que estén todos los inputs requeridos.
    Devuelve: { "var_ml": "nombre_en_bd", ... }
    """
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(ML_MAPPING_URL, timeout=5)
            resp.raise_for_status()
            mapping = resp.json()

            missing = [v for v in required if v not in mapping]
            if missing:
                logger.warning(f"[{attempt}/{retries}] Variables sin mapear: {missing}. "
                               f"Configúralas en el ML Configurator. Reintentando en {delay}s...")
            else:
                logger.info(f"✅ Mapeo completo: { {v: mapping[v] for v in required} }")
                return mapping

        except Exception as e:
            logger.warning(f"[{attempt}/{retries}] Error cargando mapeo: {e}. Reintentando en {delay}s...")

        time.sleep(delay)

    raise RuntimeError(f"No se pudo obtener un mapeo completo tras {retries} intentos.")


# ── Lectura de datos ──────────────────────────────────────────────────────────

def fetch_data(required: dict, mapping: dict) -> dict:
    """
    Lee los datos de la API según el modo declarado en required_tags.json.

    Modos soportados:
      - "latest"  → devuelve el último valor: float
      - "history" → devuelve lista de N valores: list[float]
                    usa "window" para definir cuántos registros

    Devuelve: { "var_ml": valor_o_lista, ... }
    """
    data = {}

    for var_ml, config in required.items():
        tag_bd = mapping.get(var_ml)
        if not tag_bd:
            logger.warning(f"'{var_ml}' no tiene mapeo, se omite.")
            continue

        mode   = config.get("mode", "latest")
        window = config.get("window", 1)

        try:
            if mode == "latest":
                resp = requests.get(f"{API_URL}/tags/{tag_bd}/latest", timeout=5)
                resp.raise_for_status()
                data[var_ml] = float(resp.json().get("value", 0.0))

            elif mode == "history":
                resp = requests.get(
                    f"{API_URL}/tags/{tag_bd}/history",
                    params={"limit": window},
                    timeout=5
                )
                resp.raise_for_status()
                records = resp.json()
                data[var_ml] = [float(r["value"] or 0.0) for r in records]

            else:
                logger.warning(f"Modo desconocido '{mode}' para '{var_ml}', usando latest.")
                resp = requests.get(f"{API_URL}/tags/{tag_bd}/latest", timeout=5)
                resp.raise_for_status()
                data[var_ml] = float(resp.json().get("value", 0.0))

        except Exception as e:
            logger.warning(f"Error leyendo '{var_ml}' ({tag_bd}): {e}")
            data[var_ml] = 0.0 if mode == "latest" else []

    return data


# ── Escritura de resultados ───────────────────────────────────────────────────

def write_results(predictions: dict):
    """
    Escribe los resultados en la BD via API.
    predictions = { "tag_name": valor_float, ... }
    """
    for tag_name, value in predictions.items():
        try:
            resp = requests.post(
                f"{API_URL}/tags/write",
                json={"tag_name": tag_name, "value": float(value)},
                timeout=5
            )
            resp.raise_for_status()
            logger.info(f"✅ Escrito {tag_name} = {value:.4f}")
        except Exception as e:
            logger.error(f"❌ Error escribiendo '{tag_name}': {e}")


# ── Bucle principal ───────────────────────────────────────────────────────────

def run(predict_fn):
    """
    Bucle estándar DTBlock. El ML solo pasa su función predict().

    predict_fn(data: dict) -> dict
      - Recibe los datos ya leídos y mapeados
      - Devuelve { "tag_salida": valor, ... }
    """
    logger.info("════════════════════════════════════")
    logger.info("  DTBlock arrancando...")
    logger.info("════════════════════════════════════")

    start_block_server()
    required, outputs = load_block_config()
    wait_for_api()
    mapping = load_mapping(required)

    logger.info(f"Intervalo de ciclo: {SCAN_INTERVAL}s")
    logger.info("Iniciando bucle principal...")

    while True:
        try:
            data = fetch_data(required, mapping)
            logger.info(f"Datos leídos: { {k: (v if not isinstance(v, list) else f'[{len(v)} registros]') for k, v in data.items()} }")

            predictions = predict_fn(data)

            if predictions:
                write_results(predictions)
            else:
                logger.warning("predict() devolvió vacío, nada que escribir.")

        except Exception as e:
            logger.error(f"Error en ciclo: {e}", exc_info=True)

        logger.info(f"Próximo ciclo en {SCAN_INTERVAL}s...")
        time.sleep(SCAN_INTERVAL)
