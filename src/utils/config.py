from pathlib import Path
import yaml

# Root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Project directories
DATA_DIR = PROJECT_ROOT / "data"
DATASET_DIR = PROJECT_ROOT / "datasets" / "pantograph"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOGS_DIR = PROJECT_ROOT / "logs"
WEIGHTS_DIR = PROJECT_ROOT / "weights"

# Config directory
CONFIG_DIR = PROJECT_ROOT / "configs"


def load_yaml(filename):
    """Load a YAML configuration file."""
    with open(CONFIG_DIR / filename, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


train_config = load_yaml("train_config.yaml")
data_config = load_yaml("data_config.yaml")
inference_config = load_yaml("inference_config.yaml")
logging_config = load_yaml("logging_config.yaml")