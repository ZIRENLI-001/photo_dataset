"""Fetch pinned inference assets only on explicit setup."""

from pathlib import Path

import requests

from .core import digest

HF = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/"
YUNET = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
ASSETS = [
    (
        "onnx/text_model_quantized.onnx",
        "73BAAB855D406190DA9FAA498CFEDF65F15CF309F4CC7385B7B032E6D08E5C3A",
    ),
    (
        "onnx/vision_model_quantized.onnx",
        "583FD1110A514667812FEE7D684952AAF82A99B959760C8D7DCA7E0AB9839299",
    ),
    (
        "tokenizer.json",
        "F7F3B7AF117D467B58374797691A6438D3E6B9E9CEF800DFD5DCED7F697A90CD",
    ),
]
ASSETS.append(
    ("face.onnx", "8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4")
)


def prepare(folder, download=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, expected in ASSETS:
        p = folder / Path(key).name
        if p.exists() and digest(p).upper() == expected:
            continue
        if not download:
            raise ValueError(f"Missing or corrupt model {p.name}. Run setup.")
        tmp = p.with_suffix(".part")
        try:
            with requests.get(
                YUNET if key == "face.onnx" else HF + key, stream=True, timeout=(10, 90)
            ) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_content(262144):
                        f.write(chunk)
            if digest(tmp).upper() != expected:
                raise ValueError("Checksum error: " + p.name)
            tmp.replace(p)
        finally:
            tmp.unlink(missing_ok=True)
    return folder
