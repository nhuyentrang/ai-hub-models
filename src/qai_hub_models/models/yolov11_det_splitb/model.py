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
        
        # Lấy trọn vẹn 11 layer của Backbone (Layer 0 đến 10 - kết thúc ở C2PSA)
        self.split_b = torch.nn.Sequential(*self.model.model[:11])

    @classmethod
    def from_pretrained(
        cls, ckpt_name: str = DEFAULT_WEIGHTS, include_postprocessing: bool = True, split_output: bool = False,
    ) -> Self:
        model = cast(DetectionModel, ultralytics_YOLO(ckpt_name).model)
        return cls(model, include_postprocessing, split_output)

    def forward(
        self, image: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = image
        p3, p4 = None, None
        
        for i, layer in enumerate(self.split_b):
            x = layer(x)
            if i == 4:
                p3 = x  # Layer 4 là C3k2 -> P3
            elif i == 6:
                p4 = x  # Layer 6 là C3k2 -> P4
                
        p5 = x 
        return p3, p4, p5

    @staticmethod
    def get_output_names() -> list[str]:
        return ["p3", "p4", "p5"]

    def _get_output_names_for_instance(self) -> list[str]:
        return self.__class__.get_output_names()

    def get_evaluator(self):
        return None 