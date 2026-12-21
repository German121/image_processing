"""Fetch the public YuNet and SFace model weights from OpenCV Zoo."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


BASE_URL = 'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models'
MODELS = {
    'face_detection_yunet': ('face_detection_yunet_2023mar.onnx',
                             '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    'face_recognition_sface': ('face_recognition_sface_2021dec.onnx',
                               '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),
}


def ensure_models(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for folder, (name, expected) in MODELS.items():
        model_path = directory / name
        if model_path.is_file():
            with model_path.open('rb') as file:
                if hashlib.file_digest(file, 'sha256').hexdigest() == expected:
                    continue
        sha256 = hashlib.sha256()
        with NamedTemporaryFile(dir=directory, suffix='.part', delete=False) as temporary:
            part = Path(temporary.name)
        try:
            with urlopen(f'{BASE_URL}/{folder}/{name}', timeout=30) as response, part.open('wb') as file:
                while block := response.read(1024 * 1024):
                    sha256.update(block)
                    file.write(block)
            if sha256.hexdigest() != expected:
                raise ValueError(f'OpenCV Zoo file failed checksum verification: {name}')
            part.replace(model_path)
        finally:
            part.unlink(missing_ok=True)
        print(name, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    ensure_models(parser.parse_args().directory)
