import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

from config import CLASS_NAMES, DATA_DIR
from report_duplicates import find_duplicates, load_manifest


def choose_representative(group):
    def rank(row):
        with Image.open(row["ruta"]) as image:
            pixels = image.width * image.height
        origin_rank = 1 if row["origen"] == "sintetica" else 0
        return origin_rank, -pixels, row["ruta"].casefold(), row["ruta"]

    return min(group, key=rank)


def clean_rows(rows, duplicates):
    cleaned = [{**row, "estado": "incluida", "motivo": ""} for row in rows]
    # Se conservan las posiciones para distinguir incluso filas con rutas repetidas.
    by_identity = {id(original): updated for original, updated in zip(rows, cleaned)}
    for group in duplicates.values():
        if len({row["especie"] for row in group}) > 1:
            for row in group:
                by_identity[id(row)].update(estado="excluida", motivo="duplicado_entre_especies")
        else:
            representative = choose_representative(group)
            for row in group:
                if row is not representative:
                    by_identity[id(row)].update(estado="excluida", motivo="duplicado_misma_especie")
    return cleaned


def print_summary(rows, duplicates):
    included = [row for row in rows if row["estado"] == "incluida"]
    excluded = [row for row in rows if row["estado"] == "excluida"]
    counts = Counter((row["especie"], row["origen"]) for row in included)
    print("Conteos incluidos por especie y origen:")
    print(f"{'Especie':28} {'real_db':>8} {'campo':>8} {'sintetica':>10}")
    for species in CLASS_NAMES:
        print(f"{species:28} {counts[(species, 'real_db')]:8} "
              f"{counts[(species, 'campo')]:8} {counts[(species, 'sintetica')]:10}")
    print(f"\nGrupos de duplicados exactos revisados: {len(duplicates)}")
    print(f"Imágenes incluidas: {len(included)}")
    print(f"Imágenes excluidas: {len(excluded)}")
    for reason, count in sorted(Counter(row["motivo"] for row in excluded).items()):
        print(f"  {reason}: {count}")
    real = [row for row in included if row["origen"] in {"real_db", "campo"}]
    assigned = {row["group_id"].strip() for row in real if row["group_id"].strip()}
    unassigned = sum(not row["group_id"].strip() for row in real)
    print(f"Grupos reales identificados en el manifiesto: {len(assigned)}")
    print(f"Imágenes reales incluidas sin group_id: {unassigned}")


def clean_manifest(manifest_path, output_path, apply=False):
    fields, rows = load_manifest(manifest_path)
    if "estado" in fields or "motivo" in fields:
        raise ValueError("El manifiesto de entrada ya contiene estado o motivo; no se modificará.")
    if apply and Path(output_path).exists():
        raise FileExistsError(f"El archivo ya existe y no se sobrescribirá: {output_path}")
    duplicates = find_duplicates(rows)
    cleaned = clean_rows(rows, duplicates)
    print_summary(cleaned, duplicates)
    if apply:
        with Path(output_path).open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*fields, "estado", "motivo"])
            writer.writeheader()
            writer.writerows(cleaned)
        print(f"\nManifiesto limpio guardado en: {output_path}")
    else:
        print("\nSimulación: no se creó ni modificó ningún archivo.")
    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Revisar duplicados sin modificar las imágenes originales.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Solo simular la limpieza (predeterminado).")
    mode.add_argument("--apply", action="store_true", help="Crear manifest_clean.csv con las decisiones propuestas.")
    args = parser.parse_args()
    try:
        clean_manifest(DATA_DIR / "manifest.csv", DATA_DIR / "manifest_clean.csv", apply=args.apply)
    except (OSError, ValueError) as error:
        print(f"Error al limpiar el manifiesto: {error}", file=sys.stderr)
        sys.exit(1)
