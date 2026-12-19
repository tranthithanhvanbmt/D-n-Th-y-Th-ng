"""Lazy, cached loading and contract validation for the three GTSRB43 models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from sklearn.svm import LinearSVC

from src.gtsrb43.hog_features import HogConfig, HogFeatureExtractor, ImagePreprocessConfig
from src.gtsrb43.mobilenetv2 import MobileNetV2Preprocess
from src.gtsrb43.traffic_law import validate_law_mapping_payload


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CLASS_IDS = tuple(range(43))
LABELS_PATH = PROJECT_ROOT / "data" / "gtsrb43" / "vietnamese_labels.json"
DEEP_CNN_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn" / "deep_cnn_best.keras"
DEEP_CNN_METADATA_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "deep_cnn" / "deep_cnn_metadata.json"
HOG_SVM_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "hog_svm" / "hog_svm_bundle.joblib"
HOG_SVM_METADATA_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "hog_svm" / "hog_svm_metadata.json"
MOBILENETV2_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "mobilenetv2" / "mobilenetv2_best.keras"
MOBILENETV2_METADATA_PATH = PROJECT_ROOT / "models" / "gtsrb43" / "mobilenetv2" / "mobilenetv2_training_metadata.json"


@dataclass(frozen=True)
class HogSvmRuntime:
    model: LinearSVC
    extractor: HogFeatureExtractor
    class_ids: tuple[int, ...]
    model_path: Path


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu tệp metadata GTSRB43: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_class_ids(values: Any, context: str) -> tuple[int, ...]:
    if values is None:
        raise ValueError(f"Không tìm thấy thứ tự class_id trong {context}.")
    class_ids = tuple(int(value) for value in values)
    if class_ids != EXPECTED_CLASS_IDS:
        raise ValueError(f"{context} không khớp namespace GTSRB43 class_id 0..42.")
    return class_ids


def _validate_keras_model(model: tf.keras.Model, context: str) -> None:
    shape = tuple(model.output_shape)
    if len(shape) != 2 or shape[-1] != 43:
        raise ValueError(f"{context} phải có đúng 43 đầu ra; nhận được {shape}.")


@st.cache_data(show_spinner=False)
def load_class_mapping(path_string: str | None = None) -> dict[int, dict[str, Any]]:
    path = Path(path_string).resolve() if path_string else LABELS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu nhãn GTSRB43: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return validate_law_mapping_payload(payload)


@st.cache_resource(show_spinner=False)
def load_deep_cnn(path_string: str | None = None) -> tf.keras.Model:
    model_path = Path(path_string).resolve() if path_string else DEEP_CNN_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint Deep CNN: {model_path}")
    metadata = _read_json(DEEP_CNN_METADATA_PATH)
    _check_class_ids(metadata.get("class_ids"), "metadata Deep CNN")
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    _validate_keras_model(model, "Deep CNN")
    if tuple(model.input_shape[1:]) != (64, 64, 3):
        raise ValueError(f"Deep CNN cần input 64×64×3; nhận được {model.input_shape}.")
    return model


@st.cache_resource(show_spinner=False)
def load_hog_svm(path_string: str | None = None) -> HogSvmRuntime:
    bundle_path = Path(path_string).resolve() if path_string else HOG_SVM_PATH
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy bundle HOG-SVM: {bundle_path}")
    metadata = _read_json(HOG_SVM_METADATA_PATH)
    expected = _check_class_ids(metadata.get("class_ids"), "metadata HOG-SVM")

    # joblib/pickle can execute code; only load this fixed, locally produced model bundle.
    bundle = joblib.load(bundle_path)
    class_ids = _check_class_ids(bundle.get("class_ids"), "bundle HOG-SVM")
    if class_ids != expected:
        raise ValueError("Thứ tự lớp trong HOG bundle không khớp metadata.")
    model = bundle.get("model")
    if not isinstance(model, LinearSVC):
        raise TypeError("Bundle HOG-SVM không chứa LinearSVC như dự kiến.")
    estimator_classes = tuple(int(value) for value in model.classes_)
    if estimator_classes != EXPECTED_CLASS_IDS:
        raise ValueError("LinearSVC không có đủ lớp 0..42 theo đúng thứ tự.")

    prep_values = dict(bundle["preprocess_config"])
    hog_values = dict(bundle["hog_config"])
    for key in ("pixels_per_cell", "cells_per_block"):
        if key in hog_values:
            hog_values[key] = tuple(hog_values[key])
    extractor = HogFeatureExtractor(
        ImagePreprocessConfig(**prep_values),
        HogConfig(**hog_values),
    )
    return HogSvmRuntime(model=model, extractor=extractor, class_ids=class_ids, model_path=bundle_path)


@st.cache_resource(show_spinner=False)
def load_mobilenetv2(path_string: str | None = None) -> tf.keras.Model:
    model_path = Path(path_string).resolve() if path_string else MOBILENETV2_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint MobileNetV2: {model_path}")
    metadata = _read_json(MOBILENETV2_METADATA_PATH)
    config = metadata.get("configuration", {})
    if int(config.get("num_classes", -1)) != 43 or int(config.get("image_size", -1)) != 64:
        raise ValueError("Metadata MobileNetV2 không khớp hợp đồng GTSRB43 64×64.")
    _check_class_ids(metadata.get("manifest_audit", {}).get("class_ids"), "metadata MobileNetV2")
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    _validate_keras_model(model, "MobileNetV2")
    if tuple(model.input_shape[1:]) != (64, 64, 3):
        raise ValueError(f"MobileNetV2 cần input 64×64×3; nhận được {model.input_shape}.")
    if "mobilenetv2_preprocess" not in {layer.name for layer in model.layers}:
        raise ValueError("Không tìm thấy MobileNetV2 preprocessing layer trong checkpoint.")
    return model


def load_runtime(model_id: str) -> tf.keras.Model | HogSvmRuntime:
    """Load only the selected GTSRB43 model; Legacy58 is intentionally not handled here."""

    loaders = {
        "deep_cnn": load_deep_cnn,
        "hog_svm": load_hog_svm,
        "mobilenetv2": load_mobilenetv2,
    }
    if model_id not in loaders:
        raise ValueError(f"Mô hình GTSRB43 không được hỗ trợ: {model_id}")
    return loaders[model_id]()
