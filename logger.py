import logging
from pathlib import Path

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent

# Create logs directory
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(
            LOG_DIR / "app.log",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

def get_logger(name):
    return logging.getLogger(name)