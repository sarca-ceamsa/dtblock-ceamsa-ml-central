# Changelog

Todos los cambios relevantes de este DTBlock se documentan en este fichero siguiendo [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/) y [Versionado Semántico](https://semver.org/lang/es/).

## [1.0.3] - 2026-12-22

### Cambiado
- Actualizada imagen base a `tensorflow/tensorflow:2.21.0-gpu` (elimina 12 CVEs `HIGH` en Ubuntu 22.04 y 2 CVEs `HIGH` en `protobuf`).
- Actualizado `keras>=3.15.0` y `setuptools>=78.1.1` en `Dockerfile` (elimina 6 CVEs `HIGH` en `keras` y 1 en `setuptools` instalado).
- Actualizados `numpy>=2.0.0`, `pandas>=2.2.2`, `scikit-learn>=1.5.0` y `xgboost>=2.1.0` en `requirements.txt` para compatibilidad con Keras 3 / NumPy 2.

## [1.0.2] - 2026-12-21

### Cambiado
- Eliminada dependencia no utilizada `transformers` de `requirements.txt` (reduce 3 CVEs `HIGH`).
- Actualizadas dependencias `wheel` y `urllib3` en `Dockerfile` (reduce 7 CVEs `HIGH`).

## [1.0.2] - 2026-12-22

### Cambiado
- Actualizada dependencia `transformers>=5.10.0` en `requirements.txt` (resuelve 3 CVEs `HIGH`).
- Actualizadas dependencias `wheel` y `urllib3` en `Dockerfile` (resuelve 7 CVEs `HIGH`).

## [1.0.1] - 2026-12-21

### Añadido
- Instrucción `HEALTHCHECK` en `Dockerfile`. 
- Fichero `LICENSE` (Propietaria CEAMSA).
- Ficha oficial `dtblock.json` (estándar v1.1) validada con `.platgdia/validar_ficha.py`.
- Workflow `.github/workflows/dtblock.yml` para validación automática y publicación sin `latest`.

## [1.0.0] - 2026-12-01

### Añadido
- Plantilla de variables de entorno `.env.example` y exclusión de `.env` en `.gitignore`.
- Documentación de interfaces REST en `docs/openapi.yaml` y esquema JSON en `docs/schemas/required_tags.schema.json`.
- Ejemplos de petición de inferencia en `examples/`.
- Pipeline de validación CI en `.github/workflows/ci.yml`.
- Plantilla común de incidencias en `.github/ISSUE_TEMPLATE/bug_report.md`.

### Cambiado
- Corregido `manifest.json` para identificar `platgdia-ceamsa/ml-central:1.0.0` (en lugar de `mcp-simulator:latest`) y eliminar la contraseña por defecto.
- Ejecución del contenedor con usuario no-root (`appuser`) en `Dockerfile`.
