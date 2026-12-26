#!/usr/bin/python3
# -*- coding:utf-8 -*-
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
import struct

import numpy as np

TILE_LENGTH = 1024
TILING_FORMAT = "IIII"


def gen_tiling(total_length, core_num=1):
    total_tiles = (total_length + TILE_LENGTH - 1) // TILE_LENGTH
    tiles_per_core = (total_tiles + core_num - 1) // core_num
    block_num = (total_tiles + tiles_per_core - 1) // tiles_per_core
    num_per_core = tiles_per_core * TILE_LENGTH
    tail_num_last_core = total_length - num_per_core * (block_num - 1)
    return struct.pack(TILING_FORMAT, total_length, block_num, num_per_core,
                       tail_num_last_core)


# Operator migration modification points: For different operators, please modify accordingly.
def gen_golden_data_simple():
    shape = [8, 2048]
    total_length = shape[0] * shape[1]
    input_x = np.random.uniform(1, 100, shape).astype(np.float16)
    input_y = np.random.uniform(1, 100, shape).astype(np.float16)
    golden = (input_x + input_y).astype(np.float16)

    input_x.tofile("./input/input_x.bin")
    input_y.tofile("./input/input_y.bin")
    golden.tofile("./output/golden.bin")

    with open("./input/tiling.bin", "wb") as f:
        f.write(gen_tiling(total_length))


if __name__ == "__main__":
    gen_golden_data_simple()
