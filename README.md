# PlatGDIA CEAMSA MCP ML Central DTBlock

Núcleo central de Machine Learning para el sistema PLATGDIA CEAMSA. Gestiona el catálogo de modelos predictivos y prescriptivos (Random Forest, Redes Neuronales LSTM, etc.), ejecuta el entrenamiento, almacena los presets y sirve la API de inferencia consumida por los demás módulos MCP (Manual Simulation, Prediction y Prescription).

---

## 🛠️ Instalación y ejecución local

### 1. Entorno virtual e instalación de dependencias
```bash
python -m venv .venv
source .venv/bin/activate  # En Linux/macOS
# .venv\Scripts\activate   # En Windows PowerShell

pip install -r requirements.txt
```

### 2. Ejecutar el servidor
```bash
python src/ml/app.py
```
El servidor ML Central estará activo en `http://localhost:5000`.

---

## 🐳 Despliegue con Docker

```bash
docker build -t platgdia-ceamsa-mcp_ml_central .
docker run -p 5000:5000 --env-file .env platgdia-ceamsa-mcp_ml_central
```

---

## ⚙️ Variables de entorno

| Variable | Requerida | Descripción | Valor por defecto |
|---|---|---|---|
| `API_URL` | Sí | URL de la API REST principal PLATGDIA | `http://api:8000` |
| `ML_MAPPING_URL` | Sí | URL de mapeo desde el ML Configurator | `http://ml_configurator:9500/ml_mapping.json` |
| `DB_HOST` | Sí | Host de MariaDB | `mariadb` |
| `DB_USER` | Sí | Usuario de MariaDB | `ceamsa_user` |
| `DB_PASSWORD` | Sí | Contraseña de MariaDB | `admin` |
| `DB_NAME` | Sí | Base de datos | `platgdia_ceamsa` |

---

## 📡 Endpoints principales

| Ruta | Método | Descripción |
|---|---|---|
| `/api/models` | GET | Listado de modelos entrenados y su configuración |
| `/api/models/<name>` | DELETE | Eliminar un modelo guardado |
| `/api/predict/<name>` | POST | Inferencia con datos de entrada específicos |
| `/api/prescribe/<name>`| POST | Optimización inversa (prescripción de setpoints) |
| `/api/latest_tag` | POST | Obtener último valor registrado para un tag |

---

## 🌐 Puertos expuestos

* `5000`: API REST y servidor web del ML Central.
* `9600`: Servidor interno de especificación DTBlock (`required_tags`, `output_tags`, `manifest`).
