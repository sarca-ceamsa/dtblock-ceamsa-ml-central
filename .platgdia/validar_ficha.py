"""
Valida fichas de DTBlock contra el estándar v1.1.

Uso:
    python tools/validar_ficha.py RUTA [RUTA ...] [--estricto]

RUTA puede ser una ficha (.json) o una carpeta (busca dtblock.json y *.dtblock.json).
Sale con código 1 si alguna ficha tiene errores (o avisos, con --estricto).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from fichas import buscar_fichas, cargar_validador, validar  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rutas", nargs="+", type=Path)
    parser.add_argument("--estricto", action="store_true", help="Trata los avisos como errores.")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rutas = buscar_fichas(args.rutas)
    if not rutas:
        print("No se ha encontrado ninguna ficha.", file=sys.stderr)
        return 1

    validador = cargar_validador()
    primeras = [validar(r, validador) for r in rutas]
    ids = {r.ficha["id"] for r in primeras if r.ficha and isinstance(r.ficha.get("id"), str)}
    resultados = [validar(r, validador, ids) for r in rutas]

    fallidas = 0
    for res in resultados:
        ok = res.valida and not (args.estricto and res.avisos)
        fallidas += not ok
        print(f"{'OK   ' if ok else 'ERROR'} {res.ruta}")
        for e in res.errores:
            print(f"    error: {e}")
        for a in res.avisos:
            print(f"    aviso: {a}")

    print(f"\n{len(resultados)} fichas, {len(resultados) - fallidas} válidas, {fallidas} con errores.")
    return 1 if fallidas else 0


if __name__ == "__main__":
    sys.exit(main())
