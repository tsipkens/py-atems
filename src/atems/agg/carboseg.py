
import functools
from pathlib import Path
import os

import numpy as np

# import albumentations as albu
import onnxruntime as ort

from PIL import Image

from ..tools.progress import tqdm2 as tqdm, header, describe_input, describe_ort
from ..paths import model_path

from concurrent.futures import ThreadPoolExecutor


class Classifier:
    """
    A class used to implement the neural network associated with carboseg.
    The ONNX file is read from MODEL_DIR (see atems.paths).
    """
    def __init__(self, checkpoint_path=None):
        # CHANGED: previously agg/models/ (wrong folder, Windows-only separator).
        self.checkpoint_path = (Path(checkpoint_path) if checkpoint_path is not None
                                else model_path('FPN-resnet50-imagenet.onnx'))
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'carboseg ONNX model not found: {self.checkpoint_path}')

        self.onnx_session = ort.InferenceSession(str(self.checkpoint_path))
        self.input_name = self.onnx_session.get_inputs()[0].name

    @staticmethod
    def validate_augmentation(image):
        """ 
        Validates the input image size by padding to 384x480. 
        Pure NumPy replacement for albu.PadIfNeeded.
        """
        target_h, target_w = 384, 480
        h, w = image.shape[:2]

        # Calculate total padding needed
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)

        # Split padding to apply it to both sides (Top/Bottom, Left/Right)
        # This matches Albumentations default "center" padding
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        # Apply padding (constant 0/black is the default)
        # Only pad the first two dimensions (H, W), not the color channels
        if image.ndim == 3:
            return np.pad(image, ((top, bottom), (left, right), (0, 0)), mode="constant")
        else:
            return np.pad(image, ((top, bottom), (left, right)), mode="constant")

    @staticmethod
    def to_tensor_image(x, **kwargs):
        return x.transpose(2, 0, 1).astype("float32")

    @staticmethod
    def to_tensor_mask(x, **kwargs):
        return np.expand_dims(x, axis=0).astype("float32")

    @staticmethod
    def format_preprocess_input(x, mean=None, std=None, input_space="RGB", input_range=None, **kwargs):
        """ From segmentation-models-pytorch package. """

        if input_space == "BGR":
            x = x[..., ::-1].copy()

        if input_range is not None:
            if x.max() > 1 and input_range[1] == 1:
                x = x / 255.0

        if mean is not None:
            mean = np.array(mean)
            x = x - mean

        if std is not None:
            std = np.array(std)
            x = x / std

        return x

    def preprocess(self, image):
        """ 
        Pre-process the image prior to classification using pure NumPy. 
        Replaces Albumentations dependency for this step.
        """
        # 1. Define the ImageNet normalization parameters
        params = {
            "input_space": "RGB",
            "input_range": [0, 1],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        }

        # 2. Run the formatting/normalization logic (Method you already have)
        # This handles the RGB/BGR check and the Mean/Std subtraction
        x = self.format_preprocess_input(image, **params)

        # 3. Transpose to Tensor format: (H, W, C) -> (C, H, W)
        # Using your existing static method logic
        x = self.to_tensor_image(x)

        return x

    def classify_image(self, image):
        """
        Run classifier on a single image.
        Takes a single PIL Image as input.
        """
        # Start by prepare image input for classification.
        image = np.asarray(image)
        image = self.validate_augmentation(image)
        image = self.preprocess(image)
        image = np.expand_dims(image, 0)

        # Get raw prediction.
        input_name = self.onnx_session.get_inputs()[0].name
        prediction = self.onnx_session.run(None, {input_name: image.astype(np.float32)})[0]

        # Format and return prediction.
        return prediction.squeeze().round().astype(bool)

    def run(self, imgs, pixsizes=None):
        """
        Processes images in 4 parallel threads.
        Maintains the fixed Batch=1 requirement of the ONNX model.
        pixsizes (nm/px) are only reported in the console header.
        """
        if not imgs:
            return []

        n_threads = 4
        header('carboseg', {
            'Model': self.checkpoint_path.name,
            'Device': f'{describe_ort(self.onnx_session)}, {n_threads} images in parallel',
            'Input': describe_input(len(imgs), pixsizes)}, kind='seg')

        # Internal helper to handle the per-image logic
        def process_one(img_data):
            img = Image.fromarray(img_data).convert("RGB")
            # Uses the NumPy preprocess/validate methods we built earlier
            x = self.validate_augmentation(np.asarray(img))
            x = self.preprocess(x)
            
            # Add the mandatory batch dimension of 1
            input_tensor = np.expand_dims(x, 0).astype(np.float32)
            
            # Run inference
            pred = self.onnx_session.run(None, {self.input_name: input_tensor})[0]
            return pred.squeeze().round().astype(bool)

        # Threads allow several images to be in different stages (prep/inference) at once.
        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            return list(tqdm(executor.map(process_one, imgs), total=len(imgs)))

    @staticmethod
    def save_predictions(predictions, image_paths, folder="output"):
        """ Utility to save predictions to the specified folder. """

        # Loop through image paths.
        for ii in range(len(predictions)):
            Image.fromarray(predictions[ii]).save(folder + os.path.sep + os.path.basename(image_paths[ii]))

        print("Images saved.")
