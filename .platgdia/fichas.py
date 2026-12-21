"""Carga y validación de fichas de DTBlock (estándar de ficha v1.1 de la librería T4.2)."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent
# En la librería el esquema está en schema/; en el repositorio de un socio, junto a este fichero (.platgdia/).
_SCHEMA_LOCAL = Path(__file__).resolve().parent / "dtblock.schema.json"
SCHEMA_PATH = _SCHEMA_LOCAL if _SCHEMA_LOCAL.exists() else ROOT / "schema" / "dtblock.schema.json"
FICHA_PATTERNS = ("dtblock.json", "*.dtblock.json")
_TAG_RE = re.compile(r":([A-Za-z0-9._-]+)(?:@sha256:[a-f0-9]{64})?$")


@dataclass
class Resultado:
    ruta: Path
    ficha: dict[str, Any] | None
    errores: list[str] = field(default_factory=list)
    avisos: list[str] = field(default_factory=list)

    @property
    def valida(self) -> bool:
        return not self.errores


def buscar_fichas(rutas: list[Path]) -> list[Path]:
    """Ficheros de ficha en las rutas dadas (ficheros o carpetas, recursivo)."""
    encontradas: set[Path] = set()
    for ruta in rutas:
        if ruta.is_file():
            encontradas.add(ruta.resolve())
        elif ruta.is_dir():
            for patron in FICHA_PATTERNS:
                encontradas.update(p.resolve() for p in ruta.rglob(patron) if "plantilla" not in p.parts)
    return sorted(encontradas)


def cargar_validador() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validar(ruta: Path, validador: Draft202012Validator, ids_conocidos: set[str] | None = None) -> Resultado:
    try:
        ficha = json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Resultado(ruta, None, errores=[f"No se puede leer como JSON: {exc}"])

    res = Resultado(ruta, ficha if isinstance(ficha, dict) else None)
    for err in sorted(validador.iter_errors(ficha), key=lambda e: list(e.absolute_path)):
        lugar = "/".join(str(p) for p in err.absolute_path) or "(raíz)"
        res.errores.append(f"{lugar}: {err.message}")
    if res.ficha is None:
        return res

    _comprobaciones_semanticas(res, res.ficha, ids_conocidos or set())
    return res


def _comprobaciones_semanticas(res: Resultado, f: dict[str, Any], ids_conocidos: set[str]) -> None:
    socio, ident = f.get("socio"), f.get("id")
    if isinstance(socio, str) and isinstance(ident, str) and not ident.startswith(f"{socio.lower()}."):
        res.errores.append(f"id: debe empezar por '{socio.lower()}.' (socio {socio}).")

    variables = [v for v in f.get("configuracion", []) if isinstance(v, dict)]
    nombres_var = {v.get("nombre") for v in variables}
    for nombre, n in Counter(v.get("nombre") for v in variables).items():
        if n > 1:
            res.errores.append(f"configuracion: variable duplicada {nombre}.")
    for v in variables:
        defecto = v.get("valor_por_defecto")
        if v.get("secreto") and defecto not in (None, ""):
            res.errores.append(f"configuracion/{v.get('nombre')}: una variable secreta no puede tener valor por defecto.")
        if v.get("obligatoria") and defecto not in (None, ""):
            res.avisos.append(f"configuracion/{v.get('nombre')}: es obligatoria pero tiene valor por defecto.")
        permitidos = v.get("valores_permitidos")
        if permitidos and defecto not in (None, "") and defecto not in permitidos:
            res.errores.append(f"configuracion/{v.get('nombre')}: el valor por defecto no está en valores_permitidos.")

    interfaces = [i for i in f.get("interfaces", []) if isinstance(i, dict)]
    for iid, n in Counter(i.get("id") for i in interfaces).items():
        if n > 1:
            res.errores.append(f"interfaces: id duplicado {iid}.")
    for i in interfaces:
        puerto = i.get("puerto")
        if isinstance(puerto, str) and not puerto.isdigit() and puerto not in nombres_var:
            res.avisos.append(f"interfaces/{i.get('id')}: el puerto '{puerto}' no es un número ni una variable de configuracion.")

    repo = f.get("repositorio")
    if isinstance(repo, str):
        tag = _TAG_RE.search(repo)
        if tag is None and "@sha256:" not in repo:
            res.errores.append("repositorio: falta la etiqueta de versión (no se admite una imagen sin tag).")
        elif tag and tag.group(1) != f.get("version") and "<" not in repo:
            res.avisos.append(f"repositorio: la etiqueta '{tag.group(1)}' no coincide con version '{f.get('version')}'.")
        if "<" in repo:
            res.avisos.append("repositorio: contiene un marcador <...> pendiente de rellenar.")

    for dep in f.get("dependencias", []):
        if isinstance(dep, str) and re.fullmatch(r"[a-z0-9]+\.[a-z0-9-]+", dep) and ids_conocidos and dep not in ids_conocidos:
            res.avisos.append(f"dependencias: '{dep}' no está en la librería.")

    validacion = f.get("validacion")
    if isinstance(validacion, dict):
        if validacion.get("version") != f.get("version"):
            res.errores.append(
                f"validacion/version: '{validacion.get('version')}' no coincide con version '{f.get('version')}'."
                " La revisión corresponde a otra versión: hay que revisar de nuevo."
            )
        if f.get("estado") == "publicado" and validacion.get("trivy") != "sin_hallazgos":
            res.errores.append("validacion/trivy: un DTBlock publicado no puede tener hallazgos HIGH/CRITICAL con parche.")
    elif f.get("estado") == "publicado":
        res.avisos.append("validacion: falta el registro de la revisión técnica (fecha, versión, Trivy, revisor).")

    if f.get("estado") == "especificado":
        faltan = [c for c in ("configuracion", "interfaces", "repositorio", "documentacion") if not f.get(c)]
        if faltan:
            res.avisos.append(f"Pendiente para pasar a en_desarrollo/publicado: {', '.join(faltan)}.")
