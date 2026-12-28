from collections import Counter
from pathlib import Path
import sys

from config import IMAGES_DIR


def inspect_folder(root: Path) -> None:
    if not root.is_dir():
        raise NotADirectoryError(f"No existe la carpeta o no es un directorio: {root}")

    extensions = Counter()
    folders = []
    empty_folders = []
    zip_files = []
    skipped_links = []
    pending = [root]

    # Se recorren todos los niveles; solo la vista de carpetas se limita a tres.
    while pending:
        folder = pending.pop()
        entries = sorted(folder.iterdir(), key=lambda entry: entry.name.casefold())
        if not entries:
            empty_folders.append(folder.relative_to(root))

        for entry in entries:
            relative_path = entry.relative_to(root)
            if entry.is_symlink():
                skipped_links.append(relative_path)
            elif entry.is_dir():
                if len(relative_path.parts) <= 3:
                    folders.append(relative_path)
                pending.append(entry)
            elif entry.is_file():
                extension = entry.suffix.lower() or "(sin extensión)"
                extensions[extension] += 1
                if extension == ".zip":
                    zip_files.append(relative_path)

    print(f"Carpeta raíz: {root}")
    print("\nSubcarpetas hasta 3 niveles:")
    for folder in sorted(folders, key=lambda path: str(path).casefold()):
        print(f"{'  ' * (len(folder.parts) - 1)}- {folder.name}")
    if not folders:
        print("  Ninguna.")

    print("\nExtensiones de archivos (todos los niveles):")
    for extension, count in sorted(extensions.items()):
        print(f"  {extension}: {count}")
    if not extensions:
        print("  Ningún archivo.")

    print("\nArchivos ZIP:")
    for path in sorted(zip_files, key=lambda path: str(path).casefold()):
        print(f"  {path}")
    if not zip_files:
        print("  Ninguno.")

    print("\nCarpetas vacías:")
    for path in sorted(empty_folders, key=lambda path: str(path).casefold()):
        print(f"  {path}")
    if not empty_folders:
        print("  Ninguna.")

    if skipped_links:
        print("\nEnlaces omitidos para evitar recorrer otras ubicaciones:")
        for path in sorted(skipped_links, key=lambda path: str(path).casefold()):
            print(f"  {path}")


if __name__ == "__main__":
    try:
        inspect_folder(IMAGES_DIR)
    except OSError as error:
        print(f"Error al inspeccionar la carpeta: {error}", file=sys.stderr)
        sys.exit(1)
