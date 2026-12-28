from pathlib import Path

# El orden corresponde a los índices de salida del modelo.
CLASS_NAMES = [
    "Ceiba sp.",
    "Handroanthus chrysanthus",
    "Tabebuia rosea",
    "Roystonea regia",
    "Ficus elastica",
    "Mangifera indica",
    "Jacaranda caucana",
    "Swinglea glutinosa",
    "Pithecellobium dulce",
    "Guazuma ulmifolia",
]

# Dimensiones de entrada: alto y ancho en píxeles.
IMAGE_SIZES = {
    "MobileNetV2": (224, 224),
    "InceptionV3": (299, 299),
    "ResNet50V2": (224, 224),
    "ResNet101V2": (224, 224),
    "ResNet152V2": (224, 224),
    "InceptionResNetV2": (299, 299),
    "VGG16": (224, 224),
}

RANDOM_SEED = 42
BATCH_SIZE = 16

# Rutas independientes del directorio desde el que se ejecute Python.
ML_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ML_DIR / "data"
SRC_DIR = ML_DIR / "src"
NOTEBOOKS_DIR = ML_DIR / "notebooks"
OUTPUTS_DIR = ML_DIR / "outputs"

# Ubicación original de las imágenes; no se copian al proyecto.
IMAGES_DIR = Path(r"C:\Users\annam\Downloads\IMAGENES-20261228T130808Z-1-001")
