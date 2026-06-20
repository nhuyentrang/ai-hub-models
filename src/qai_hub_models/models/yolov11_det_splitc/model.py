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
        
        # Split C chạy 17 layers đầu tiên (từ index 0 đến 16)
        self.split_c = torch.nn.Sequential(*self.model.model[:17])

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
        cache = [None] * 17  # Tạo mảng nhớ để lưu các feature map quan trọng
        
        for i, layer in enumerate(self.split_c):
            # =========================================================
            # MA THUẬT ĐỊNH TUYẾN (ROUTING) CHO FPN
            # =========================================================
            if i == 12:
                # Layer 12 (Concat) cần ghép output hiện tại với Layer 6
                x = [x, cache[6]]
            elif i == 15:
                # Layer 15 (Concat) cần ghép output hiện tại với Layer 4
                x = [x, cache[4]]

            # Chạy suy luận qua Layer
            x = layer(x)

            # Lưu lại Output của các Layer quan trọng vào mảng nhớ
            if i in [4, 6, 10, 13]:
                cache[i] = x
                
        # Lấy 3 Tensors quan trọng xuất ra cho Cloud
        p5 = cache[10] # Output của Layer 10
        p4 = cache[13] # Output của Layer 13
        p3 = x         # Output của Layer 16 (layer cuối cùng vòng lặp)
        dummy_p5 = torch.mean(p5) * 0.0  # Tạo ra 1 số 0.0 từ P5
        p3 = p3 + dummy_p5               # Cộng số 0.0 vào P3 (không ảnh hưởng dữ liệu)
        
        return p3, p4, p5

    @staticmethod
    def get_output_names() -> list[str]:
        return ["p3", "p4", "p5"]

    def _get_output_names_for_instance(self) -> list[str]:
        return self.__class__.get_output_names()

    def get_evaluator(self):
        return None