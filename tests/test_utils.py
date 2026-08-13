from src.utils.device import get_device
from src.utils.seed import set_seed
from src.utils.logger import logger
from src.utils.config import train_config

set_seed()

logger.info("Utility test started")

print("Device:", get_device())
print("Epochs:", train_config["epochs"])