import json
import os

from PIL import Image
from torch.utils.data import Dataset


class OSMTextImageDataset(Dataset):
    """Image-text retrieval dataset used by CVG-Text.

    Each annotation JSON is expected to be a mapping from image filename to
    natural language description. The image filename is joined with the
    corresponding image root directory.
    """

    def __init__(self, image_root_dirs, json_file_paths, preprocessor=None):
        self.image_root_dirs = image_root_dirs if isinstance(image_root_dirs, list) else [image_root_dirs]
        self.json_file_paths = json_file_paths if isinstance(json_file_paths, list) else [json_file_paths]
        self.preprocessor = preprocessor

        if len(self.image_root_dirs) != len(self.json_file_paths):
            raise ValueError("image_root_dirs and json_file_paths must have the same length.")

        self.image = []
        self.text = []
        self.img2txt = {}
        self.txt2img = {}

        for json_file_path, image_root_dir in zip(self.json_file_paths, self.image_root_dirs):
            with open(json_file_path, "r", encoding="utf-8") as file:
                json_data = json.load(file)

            for image_name, caption in json_data.items():
                self.image.append(os.path.join(image_root_dir, image_name))
                self.text.append(caption)
                image_idx = len(self.image) - 1
                text_idx = len(self.text) - 1
                self.img2txt[image_idx] = [text_idx]
                self.txt2img[text_idx] = image_idx

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        image_path = self.image[idx]
        image = Image.open(image_path).convert("RGB")
        text = self.text[idx]

        if self.preprocessor is None:
            raise RuntimeError("A preprocessor must be provided for model training/evaluation.")

        image_tensor, text_tensor = self.preprocessor(image, text)
        return {
            "image": image_tensor,
            "text": text_tensor,
            "original_text": text,
            "image_path": image_path,
            "idx": idx,
        }
