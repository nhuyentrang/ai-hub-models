# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

from __future__ import annotations

from typing import cast

import torch
from typing_extensions import Self
from ultralytics.models import YOLO as ultralytics_YOLO
from ultralytics.nn.tasks import DetectionModel

from qai_hub_models.evaluators.base_evaluators import BaseEvaluator
from qai_hub_models.models._shared.ultralytics.detect_patches import (
    patch_ultralytics_detection_head,
)
from qai_hub_models.models._shared.yolo.model import Yolo, yolo_detect_postprocess
from qai_hub_models.models.common import Precision

MODEL_ASSET_VERSION = 1
MODEL_ID = __name__.split(".")[-2]

SUPPORTED_WEIGHTS = [
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
]
DEFAULT_WEIGHTS = "yolo11n.pt"


class YoloV11Detector(Yolo):
    """Exportable Yolo11 bounding box detector, end-to-end."""

    def __init__(
        self,
        model: DetectionModel,
        include_postprocessing: bool = True,
        split_output: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.include_postprocessing = include_postprocessing
        self.split_output = split_output
        patch_ultralytics_detection_head(self.model)
        # Split A: 
        self.split_a = torch.nn.Sequential(*self.model.model[:4])

    @classmethod
    def from_pretrained(
        cls,
        ckpt_name: str = DEFAULT_WEIGHTS,
        include_postprocessing: bool = True,
        split_output: bool = False,
    ) -> Self:
        model = cast(DetectionModel, ultralytics_YOLO(ckpt_name).model)
        return cls(
            model,
            include_postprocessing,
            split_output,
        )

    def forward(
        self, image: torch.Tensor
    ) -> torch.Tensor:
        """
        Run only YOLOv11 Split A (backbone up to Conv before first C3k2).

        Parameters
        ----------
        image
            Pixel values pre-processed for encoder consumption.
            Range: float[0, 1]
            3-channel Color Space: RGB

        Returns
        -------
        features : torch.Tensor
            Feature map output from Split A.
        """
        features = self.split_a(image)
        return features

    @staticmethod
    def get_output_names() -> list[str]:
        return ["features"]

    def _get_output_names_for_instance(self) -> list[str]:
        return self.__class__.get_output_names()

    def get_hub_quantize_options(
        self, precision: Precision, other_options: str | None = None
    ) -> str:
        options = other_options or ""
        if "--range_scheme" in options:
            return options
        if precision in {Precision.w8a8_mixed_int16, Precision.w8a16_mixed_int16}:
            options += f" --range_scheme min_max --lite_mp percentage={self.get_hub_litemp_percentage(precision)};override_qtype=int16"
        elif precision in {Precision.w8a8_mixed_fp16, Precision.w8a16_mixed_fp16}:
            options += f" --range_scheme min_max --lite_mp percentage={self.get_hub_litemp_percentage(precision)};override_qtype=fp16"
        else:
            options += " --range_scheme min_max"
        return options

    @staticmethod
    def get_hub_litemp_percentage(precision: Precision) -> float:
        """Returns the Lite-MP percentage value for the specified mixed precision quantization."""
        return 10

    def get_evaluator(self) -> BaseEvaluator:
        # This is imported here so segmentation models don't have to install
        # detection evaluator dependencies.
        from qai_hub_models.evaluators.detection_evaluator import DetectionEvaluator

        image_height, image_width = self.get_input_spec()["image"][0][2:]
        return DetectionEvaluator(
            image_height, image_width, score_threshold=0.001, nms_iou_threshold=0.7
        )
