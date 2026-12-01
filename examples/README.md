# Ejemplos de uso - dtblock-ceamsa-ml-central

Este directorio contiene un ejemplo de petición de inferencia para el endpoint `POST /api/predict/<model_name>` en el puerto `5000`.

```bash
curl -X POST http://localhost:5000/api/predict/mi_modelo \
  -H "Content-Type: application/json" \
  -d @examples/predict_request.json
```
