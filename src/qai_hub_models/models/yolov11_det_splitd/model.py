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

        # Split D chạy 23 layers đầu tiên (index 0 đến 22)
        # Dừng NGAY TRƯỚC Detect head (layer 23) — toàn bộ backbone + neck
        # chạy trên edge, chỉ gửi 3 tensor P3/P4/P5 final sang cloud.
        self.split_d = torch.nn.Sequential(*self.model.model[:23])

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
        cache = [None] * 23  # mở rộng từ 17 → 23 để chứa thêm cache[13], cache[16], cache[19]

        for i, layer in enumerate(self.split_d):
            # =========================================================
            # ĐỊNH TUYẾN (ROUTING) CHO TOÀN BỘ NECK — top-down + bottom-up
            # =========================================================
            if i == 12:
                # Concat top-down: ghép với P4 raw từ backbone (layer 6)
                x = [x, cache[6]]
            elif i == 15:
                # Concat top-down: ghép với P3 raw từ backbone (layer 4)
                x = [x, cache[4]]
            elif i == 18:
                # Concat bottom-up: ghép với P4 mid sau top-down (layer 13)
                x = [x, cache[13]]
            elif i == 21:
                # Concat bottom-up: ghép với P5 từ backbone (layer 10)
                x = [x, cache[10]]

            # Chạy suy luận qua Layer
            x = layer(x)

            # Lưu output các layer cần dùng lại (concat sau) hoặc làm output cuối
            if i in [4, 6, 10, 13, 16, 19]:
                cache[i] = x

        # 3 tensor FINAL — input trực tiếp cho Detect head (chạy trên Cloud)
        p3 = cache[16]   # small objects,  80×80 — sau cả top-down lẫn bottom-up
        p4 = cache[19]   # medium objects, 40×40
        p5 = x           # large objects,  20×20 — output layer 22, cuối vòng lặp

        dummy_p5 = torch.mean(p5) * 0.0   # giữ nguyên trick từ Split C
        p3 = p3 + dummy_p5                # tránh exporter prune nhánh "không dùng"

        return p3, p4, p5

    @staticmethod
    def get_output_names() -> list[str]:
        return ["p3", "p4", "p5"]

    def _get_output_names_for_instance(self) -> list[str]:
        return self.__class__.get_output_names()

    def get_evaluator(self):
        return None