from pathlib import Path

def create_directory(path):
    Path(path).mkdir(parents=True, exist_ok=True)

def list_images(folder):
    folder = Path(folder)
    extensions = [".jpg", ".jpeg", ".png", ".bmp"]

    return [
        file
        for file in folder.iterdir()
        if file.suffix.lower() in extensions
    ]