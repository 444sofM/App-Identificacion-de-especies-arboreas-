import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import CLASS_NAMES, DATA_DIR, IMAGES_DIR


# Correspondencias confirmadas para esta organización de carpetas.
BASE_DIR = Path("IMAGENES") / "imagenes bases de datos" / "REFERENCIAS ARBOREAS FINALES"
SYNTHETIC_DIR = Path("IMAGENES") / "Imagenes generadas IA"
FIELD_DIR = Path("IMAGENES") / "imagenes univalle"

FOLDER_LABELS = {
    BASE_DIR / "Ceiba selección final": ("Ceiba sp.", "real_db"),
    BASE_DIR / "Ficus elástica- selección final": ("Ficus elastica", "real_db"),
    BASE_DIR / "Fotos mango": ("Mangifera indica", "real_db"),
    BASE_DIR / "Guazuma ulmifolia- Guácimo selección final": ("Guazuma ulmifolia", "real_db"),
    BASE_DIR / "Handroanthus chrysanthus (Guayacán amarillo) selección final": (
        "Handroanthus chrysanthus", "real_db"
    ),
    BASE_DIR / "Jacaranda caucana- selección final": ("Jacaranda caucana", "real_db"),
    BASE_DIR / "Mangifera Indica (Mango)- selección final": ("Mangifera indica", "real_db"),
    BASE_DIR / "Pithecellobium dulce (Chiminango)- selección final": (
        "Pithecellobium dulce", "real_db"
    ),
    BASE_DIR / "Roystonea regia (Palma real)- selección final": ("Roystonea regia", "real_db"),
    BASE_DIR / "Swinglea glutinosa (Limoncillo ornamental)- selección final": (
        "Swinglea glutinosa", "real_db"
    ),
    BASE_DIR / "Tabebuia rosea (Guayacán rosado)- selección final": ("Tabebuia rosea", "real_db"),
    SYNTHETIC_DIR / "Jacaranda_caucana_Jacaranda": ("Jacaranda caucana", "sintetica"),
    SYNTHETIC_DIR / "Pithecellobium_dulce_Chiminango": ("Pithecellobium dulce", "sintetica"),
    SYNTHETIC_DIR / "Swinglea_glutinosa_Limoncillo": ("Swinglea glutinosa", "sintetica"),
    SYNTHETIC_DIR / "Guacimo" / "IMAGENES GENERADAS GUACIMO": ("Guazuma ulmifolia", "sintetica"),
    FIELD_DIR / "chiminangos univalle": ("Pithecellobium dulce", "campo"),
    FIELD_DIR / "guacimo univalle": ("Guazuma ulmifolia", "campo"),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ORIGINS = ("real_db", "campo", "sintetica")


def build_manifest(images_dir: Path, manifest_path: Path) -> None:
    if not images_dir.is_dir():
        raise NotADirectoryError(f"No existe la carpeta de imágenes: {images_dir}")
    if manifest_path.exists():
        raise FileExistsError(f"El manifiesto ya existe; no se sobrescribirá: {manifest_path}")
    if not {species for species, _ in FOLDER_LABELS.values()} <= set(CLASS_NAMES):
        raise ValueError("Hay especies en FOLDER_LABELS que no están en config.py.")

    images_dir = images_dir.resolve()
    known_folders = {Path(".")}
    for folder in FOLDER_LABELS:
        known_folders.add(folder)
        known_folders.update(folder.parents)

    rows = []
    counts = Counter()
    hashes = defaultdict(list)
    ignored_extensions = Counter()
    invalid_images = []
    unknown_folders = []
    unclassified_images = []
    skipped_links = []
    seen_folders = set()
    pending = [images_dir]

    while pending:
        folder = pending.pop()
        relative_folder = folder.relative_to(images_dir)
        seen_folders.add(relative_folder)
        if relative_folder not in known_folders:
            unknown_folders.append(relative_folder)

        for entry in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
            relative_path = entry.relative_to(images_dir)
            if entry.is_symlink():
                skipped_links.append(relative_path)
            elif entry.is_dir():
                pending.append(entry)
            elif entry.is_file():
                if entry.suffix.lower() not in IMAGE_EXTENSIONS:
                    ignored_extensions[entry.suffix.lower() or "(sin extensión)"] += 1
                    continue
                if relative_folder not in FOLDER_LABELS:
                    unclassified_images.append(relative_path)
                    continue

                try:
                    with Image.open(entry) as image:
                        image.verify()
                    with Image.open(entry) as image:
                        image.load()
                except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
                    invalid_images.append((relative_path, str(error)))
                    continue

                digest = hashlib.sha256()
                with entry.open("rb") as image_file:
                    for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                        digest.update(chunk)

                species, origin = FOLDER_LABELS[relative_folder]
                rows.append({"ruta": str(entry), "especie": species, "origen": origin, "group_id": ""})
                counts[(species, origin)] += 1
                hashes[digest.hexdigest()].append(relative_path)

    rows.sort(key=lambda row: row["ruta"].casefold())
    with manifest_path.open("x", encoding="utf-8-sig", newline="") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=("ruta", "especie", "origen", "group_id"))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Manifiesto creado: {manifest_path}")
    print(f"Imágenes registradas: {len(rows)}")
    print("\nConteos por especie y origen:")
    print(f"{'Especie':28} {'real_db':>8} {'campo':>8} {'sintetica':>10}")
    for species in CLASS_NAMES:
        print(f"{species:28} {counts[(species, 'real_db')]:8} "
              f"{counts[(species, 'campo')]:8} {counts[(species, 'sintetica')]:10}")

    print("\nADVERTENCIA: group_id está vacío porque se desconocen los individuos u observaciones.")
    print("No se debe dividir el conjunto hasta completar los grupos y resolver los duplicados.")

    missing_folders = sorted(set(FOLDER_LABELS) - seen_folders, key=str)
    if missing_folders:
        print("\nCarpetas esperadas no encontradas:")
        for path in missing_folders:
            print(f"  {path}")
    if unknown_folders:
        print("\nCarpetas no reconocidas; no se asignó especie ni origen automáticamente:")
        for path in sorted(unknown_folders, key=str):
            print(f"  {path}")
    if unclassified_images:
        print("\nImágenes sin clasificar, excluidas del manifiesto:")
        for path in sorted(unclassified_images, key=str):
            print(f"  {path}")
    if invalid_images:
        print("\nImágenes que no se pudieron abrir o validar, excluidas:")
        for path, error in sorted(invalid_images, key=lambda item: str(item[0])):
            print(f"  {path}: {error}")
    if skipped_links:
        print("\nEnlaces omitidos:")
        for path in sorted(skipped_links, key=str):
            print(f"  {path}")
    if ignored_extensions:
        print("\nArchivos omitidos por extensión:")
        for extension, count in sorted(ignored_extensions.items()):
            print(f"  {extension}: {count}")

    duplicate_groups = [paths for paths in hashes.values() if len(paths) > 1]
    print(f"\nGrupos de duplicados exactos: {len(duplicate_groups)}")
    if duplicate_groups:
        print("Los duplicados permanecen en el manifiesto para revisión; no se borró ninguna imagen.")
        for paths in duplicate_groups:
            print("  Grupo:")
            for path in sorted(paths, key=str):
                print(f"    {path}")


if __name__ == "__main__":
    try:
        build_manifest(IMAGES_DIR, DATA_DIR / "manifest.csv")
    except (OSError, ValueError) as error:
        print(f"Error al generar el manifiesto: {error}", file=sys.stderr)
        sys.exit(1)
