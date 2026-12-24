"""
YOLO object detection (ONNX models, run with onnxruntime).

    from atems import detect
    imgs_detect = detect.detect_yolo(imgs)         # aggregates: list of dicts, one per image
    imgs_detect_pp = detect.detect_usamy_pp(imgs)  # primary particles

Each detection dict has 'boxes' (N x 4, x1 y1 x2 y2 in image pixels), 'classes',
'confidences', 'class_names' and 'image_shape'. Default models are MODEL_FILES,
found under MODEL_DIR (see atems.paths); pass checkpoint_path= to use another file.

AUTHOR: Ethan Xiong, 2026
"""

import ast
from pathlib import Path

import cv2
import numpy as np

from .tools.progress import tqdm2 as tqdm, header, describe_input, describe_ort
from .paths import model_path

__all__ = ["detect_yolo", "detect_usamy_seg", "detect_usamy_pp", "Detector", "MODEL_FILES"]

# Default models, relative to MODEL_DIR. Update the file names here for new model versions.
MODEL_FILES = {
    "aggregate": ("YOLO-seg", "ONNX", "detectV9.onnx"),
    "pp": ("YOLO-pp", "ONNX", "ppdetectV4.onnx"),
}


class Detector:
    def __init__(self, confidence=0.20, iou_threshold=0.70, checkpoint_path=None,
                 model_group="aggregate"):
        # Load the YOLO ONNX model.
        if model_group not in MODEL_FILES:
            raise ValueError("model_group must be 'aggregate' or 'pp'.")
        self.model_group = model_group
        self.checkpoint_path = (Path(checkpoint_path) if checkpoint_path is not None
                                else model_path(*MODEL_FILES[model_group]))

        if not 0 <= confidence <= 1 or not 0 <= iou_threshold <= 1:
            raise ValueError("YOLO confidence and IoU threshold must be between 0 and 1.")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"YOLO ONNX model not found: {self.checkpoint_path}")

        self.confidence = confidence
        self.iou_threshold = iou_threshold

        # Use CUDA when available, otherwise use CPU. Imported here, as onnxruntime is optional.
        import onnxruntime as ort
        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.onnx_session = ort.InferenceSession(str(self.checkpoint_path), providers=providers)

        self.input = self.onnx_session.get_inputs()[0]
        self.input_name = self.input.name
        self.output_names = [output.name for output in self.onnx_session.get_outputs()]
        self.class_names = self._load_class_names()
        self.input_height, self.input_width = self._get_input_size()

    def _load_class_names(self):
        """Read the class names preserved in the model."""
        metadata = self.onnx_session.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(metadata.get("names"))
        return {int(class_id): str(name) for class_id, name in names.items()}

    def _get_input_size(self):
        """Read the model input height and width."""
        shape = self.input.shape
        return int(shape[2]), int(shape[3])

    @staticmethod
    def prepare_image(image):
        """Convert an input image into a uint8 RGB image."""
        image = np.asarray(image)

        # Convert non-uint8 images into uint8, stretching the 1-99th percentiles.
        if image.dtype != np.uint8:
            image_float = image.astype(np.float32)
            valid_pixels = image_float[np.isfinite(image_float)]
            low, high = np.percentile(valid_pixels, 1), np.percentile(valid_pixels, 99)
            if high <= low:
                low, high = valid_pixels.min(), valid_pixels.max()

            if high > low:
                image_float = np.clip(image_float, low, high)
                image = (255.0 * (image_float - low) / (high - low)).astype(np.uint8)
            else:
                image = np.zeros(image.shape, dtype=np.uint8)

        # Convert image to RGB.
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 1:
            return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            return image.copy()
        if image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        raise ValueError(f"Unsupported image shape for YOLO: {image.shape}")

    def letterbox(self, image):
        """Resize an image while preserving its aspect ratio, then pad to the model size."""
        original_height, original_width = image.shape[:2]
        scale = min(self.input_width / original_width, self.input_height / original_height)
        resized_width = int(round(original_width * scale))
        resized_height = int(round(original_height * scale))
        resized = cv2.resize(image, (resized_width, resized_height),
                             interpolation=cv2.INTER_LINEAR)

        pad_width = self.input_width - resized_width
        pad_height = self.input_height - resized_height
        pad_left, pad_top = pad_width // 2, pad_height // 2
        padded = cv2.copyMakeBorder(resized, pad_top, pad_height - pad_top,
                                    pad_left, pad_width - pad_left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return padded, scale, pad_left, pad_top

    def preprocess(self, image):
        """Prepare one image for YOLO ONNX inference."""
        image_rgb = self.prepare_image(image)
        padded, scale, pad_left, pad_top = self.letterbox(image_rgb)

        # uint8 [0, 255] -> float32 [0, 1], HWC -> CHW, add batch dimension.
        tensor = (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)
        tensor = np.ascontiguousarray(np.expand_dims(tensor, axis=0), dtype=np.float32)
        return tensor, image_rgb, scale, pad_left, pad_top

    @staticmethod
    def xywh_to_xyxy(boxes):
        """Convert boxes from (center_x, center_y, width, height) to (x1, y1, x2, y2)."""
        converted = np.empty_like(boxes)
        converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        return converted

    def apply_nms(self, boxes, scores, class_ids):
        """Apply class-aware non-maximum suppression."""
        if len(boxes) == 0:
            return np.empty((0,), dtype=np.int32)

        retained_indices = []
        for class_id in np.unique(class_ids):  # NMS separately for each class
            class_indices = np.where(class_ids == class_id)[0]
            boxes_xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                          for x1, y1, x2, y2 in boxes[class_indices]]
            indices = cv2.dnn.NMSBoxes(boxes_xywh, scores[class_indices].tolist(),
                                       score_threshold=self.confidence,
                                       nms_threshold=self.iou_threshold)
            if len(indices) > 0:
                retained_indices.extend(class_indices[np.asarray(indices).reshape(-1)].tolist())

        return np.asarray(retained_indices, dtype=np.int32)

    def postprocess(self, output, original_shape, scale, pad_left, pad_top):
        """Convert the raw YOLO output into boxes, classes and confidence scores."""
        prediction = np.squeeze(np.asarray(output))
        if prediction.ndim != 2:
            raise ValueError(f"Unexpected YOLO output shape: {np.asarray(output).shape}")
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.T

        if prediction.shape[1] == 6:
            # Some end-to-end exports return: x1, y1, x2, y2, confidence, class_id.
            boxes = prediction[:, :4]
            scores = prediction[:, 4]
            class_ids = prediction[:, 5].astype(np.int32)
            keep = scores >= self.confidence
            boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]
        else:
            # Standard raw YOLO export: cx, cy, width, height, class scores...
            class_scores = prediction[:, 4:]
            class_ids = np.argmax(class_scores, axis=1).astype(np.int32)
            scores = np.max(class_scores, axis=1)
            keep = scores >= self.confidence
            boxes = self.xywh_to_xyxy(prediction[:, :4][keep])
            scores, class_ids = scores[keep], class_ids[keep]

        if len(boxes) == 0:
            return {"boxes": np.empty((0, 4), dtype=np.float32),
                    "classes": np.empty((0,), dtype=np.int32),
                    "confidences": np.empty((0,), dtype=np.float32),
                    "class_names": []}

        # Remove letterbox padding and scale back to the original image size.
        boxes[:, [0, 2]] -= pad_left
        boxes[:, [1, 3]] -= pad_top
        boxes /= scale
        original_height, original_width = original_shape
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_width - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_height - 1)

        retained = self.apply_nms(boxes, scores, class_ids)
        boxes, scores, class_ids = boxes[retained], scores[retained], class_ids[retained]
        names = [self.class_names.get(int(c), str(c)) for c in class_ids]

        return {"boxes": boxes.astype(np.float32),
                "classes": class_ids.astype(np.int32),
                "confidences": scores.astype(np.float32),
                "class_names": names}

    def detect_image(self, image):
        """Run YOLO detection on one image."""
        input_tensor, image_rgb, scale, pad_left, pad_top = self.preprocess(image)
        outputs = self.onnx_session.run(self.output_names, {self.input_name: input_tensor})
        detection = self.postprocess(outputs[0], image_rgb.shape[:2], scale, pad_left, pad_top)
        detection["image_shape"] = image_rgb.shape[:2]
        return detection

    def run(self, imgs):
        """Run YOLO detection on a list of images."""
        if not imgs:
            return []

        header("YOLO", {
            "Target": "primary particles" if self.model_group == "pp" else "aggregates",
            "Model": self.checkpoint_path.name,
            "Device": describe_ort(self.onnx_session),
            "Options": f"confidence {self.confidence:g}, IoU {self.iou_threshold:g}",
            "Input": describe_input(len(imgs))}, kind="detect")
        return [self.detect_image(img) for img in tqdm(imgs)]


# -----------------------------------------------------------------------------
# Wrappers
# -----------------------------------------------------------------------------
def detect_yolo(imgs, *, confidence=0.20, iou_threshold=0.70, checkpoint_path=None):
    """General aggregate detector; usable with any aggregate segmentation method."""
    return Detector(confidence, iou_threshold, checkpoint_path, "aggregate").run(imgs)


def detect_usamy_seg(imgs, *, confidence=0.20, iou_threshold=0.70, checkpoint_path=None):
    """Aggregate YOLO detections for usamy-seg; same detector as detect_yolo."""
    return detect_yolo(imgs, confidence=confidence, iou_threshold=iou_threshold,
                       checkpoint_path=checkpoint_path)


def detect_usamy_pp(imgs, *, confidence=0.10, iou_threshold=0.70, checkpoint_path=None):
    """Primary-particle YOLO boxes for usamy-pp."""
    return Detector(confidence, iou_threshold, checkpoint_path, "pp").run(imgs)
