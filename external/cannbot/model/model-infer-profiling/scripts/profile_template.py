#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
NPU Profiling 采集模板脚本

使用方法:
    1. 把 `run_prefill()` / `warm_one_decode()` / `run_one_decode()` 改成你的推理代码
    2. 选 PHASE: "decode" | "prefill" | "both" | "separate"
    3. 运行: python profile_template.py
    4. 查看: tensorboard --logdir=./prof

三条核心规则（对应 SKILL.md 的三条"关键"）：
    1. 按分析需求配置 ExperimentalConfig，流水线利用率使用 Level1 + PipeUtilization
    2. prof.step() 每次真实推理后调用，覆盖所选 schedule 窗口
    3. 第一次 torch.compile / torchair / JIT 预热放在 profiler 外（prefill / decode 本身按需选择采或不采）
"""

import logging
import os
import sys
import time

import torch
import torch_npu
from torch_npu.profiler import _ExperimentalConfig

logger = logging.getLogger(__name__)

# ============ 配置区域 ============
SAVE_PATH = "./prof"  # 结果保存路径
PHASE = "decode"  # "prefill" | "decode" | "both" | "separate"
DECODE_STEPS = 30  # PHASE 含 decode 时，循环内真正跑推理的步数


# ============ Profiler 创建 ============


def create_profiler(save_path, warmup, active):
    """创建 NPU Profiler —— 按分析需求配置 Level1 + PipeUtilization。"""
    os.makedirs(save_path, exist_ok=True)
    experimental_config = _ExperimentalConfig(
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
    )
    return torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.NPU,
            torch_npu.profiler.ProfilerActivity.CPU,
        ],
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        experimental_config=experimental_config,
        schedule=torch_npu.profiler.schedule(
            wait=0,
            warmup=warmup,
            active=active,
            repeat=1,
            skip_first=0,
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(save_path),
    )


# ============ 用户替换区：放你自己的代码 ============


def build_model():
    """加载/初始化模型，返回 (model, 必要的 state)。"""
    device = torch.device("npu:0")
    model = torch.nn.Linear(1000, 1000).to(device)
    x = torch.randn(32, 1000, device=device)
    return model, x, device


def run_prefill(model, x, device):
    """Prefill 一步 —— 真实业务中包括 full-seq forward、KVCache 初始化等。"""
    with torch.no_grad():
        y = model(x)
    torch.npu.synchronize()
    return y


def warm_one_decode(model, x, device):
    """跑一次 decode 暖图：这里才是 torchair / torch.compile 真正编图的地方。"""
    with torch.no_grad():
        y = model(x)
    torch.npu.synchronize()
    return y


def run_one_decode(model, x, device):
    """稳态 decode 一步。"""
    with torch.no_grad():
        y = model(x)
    torch.npu.synchronize()
    return y


# ============ 主流程 ============


def profile_decode_only(model, x, device):
    """模式 A：只采 decode。"""
    active = DECODE_STEPS
    total_steps = DECODE_STEPS

    prof_ctx = create_profiler(SAVE_PATH, 0, active)
    logger.info(
        "[PHASE=decode] schedule(warmup=%d, active=%d); prof.step() total = %d",
        0,
        active,
        total_steps,
    )
    with prof_ctx as prof:
        for step in range(DECODE_STEPS):
            t0 = time.time()
            run_one_decode(model, x, device)
            logger.info(
                "  decode step %d/%d: %.2f ms",
                step + 1,
                DECODE_STEPS,
                (time.time() - t0) * 1000,
            )
            prof.step()


def profile_prefill_only(model, x, device):
    """模式 B：只采 prefill。"""
    active = 1
    total_steps = 1

    prof_ctx = create_profiler(SAVE_PATH, 0, active)
    logger.info(
        "[PHASE=prefill] schedule(warmup=%d, active=%d); prof.step() total = %d",
        0,
        active,
        total_steps,
    )
    with prof_ctx as prof:
        t0 = time.time()
        run_prefill(model, x, device)
        logger.info("  prefill step 1/1: %.2f ms", (time.time() - t0) * 1000)
        prof.step()


def profile_both_in_one_trace(model, x, device):
    """模式 C：一次性采 prefill + decode，同一条 timeline。"""
    active = 1 + DECODE_STEPS
    total_steps = 1 + DECODE_STEPS

    prof_ctx = create_profiler(SAVE_PATH, 0, active)
    logger.info(
        "[PHASE=both] schedule(warmup=%d, active=%d); prof.step() total = %d",
        0,
        active,
        total_steps,
    )
    with prof_ctx as prof:
        t0 = time.time()
        run_prefill(model, x, device)
        logger.info("  prefill: %.2f ms", (time.time() - t0) * 1000)
        prof.step()
        for step in range(DECODE_STEPS):
            t0 = time.time()
            run_one_decode(model, x, device)
            logger.info(
                "  decode step %d/%d: %.2f ms",
                step + 1,
                DECODE_STEPS,
                (time.time() - t0) * 1000,
            )
            prof.step()


def profile_separate(model, x, device):
    """模式 D：prefill 和 decode 用两个独立 save_path 各采一次。"""
    # prefill
    prefill_path = os.path.join(SAVE_PATH, "prefill")
    with create_profiler(prefill_path, 0, 1) as prof:
        run_prefill(model, x, device)
        prof.step()
    logger.info("[PHASE=separate] prefill trace -> %s", prefill_path)

    # decode
    decode_path = os.path.join(SAVE_PATH, "decode")
    with create_profiler(decode_path, 0, DECODE_STEPS) as prof:
        for _ in range(DECODE_STEPS):
            run_one_decode(model, x, device)
            prof.step()
    logger.info("[PHASE=separate] decode trace  -> %s", decode_path)


PHASES = {
    "decode": profile_decode_only,
    "prefill": profile_prefill_only,
    "both": profile_both_in_one_trace,
    "separate": profile_separate,
}


def main():
    """脚本主入口：构建模型、预热、按 PHASE 进行 profiler 采集。"""
    logger.info("=" * 60)
    logger.info("NPU Profiling 采集")
    logger.info("=" * 60)

    if PHASE not in PHASES:
        raise ValueError(f"PHASE 必须是 {list(PHASES)} 之一，得到: {PHASE}")

    # 1) 构建模型 / 准备输入（不采）
    logger.info("[1/3] 构建模型...")
    model, x, device = build_model()

    # 2) 图编译 / JIT 预热（不采）—— 真正污染采样的是这里，不是 prefill 本身
    logger.info("[2/3] 在采集窗口外准备输入并预热目标执行路径...")
    run_prefill(model, x, device)
    if PHASE != "prefill":
        warm_one_decode(model, x, device)

    # 3) 进 profiler 采集
    logger.info("[3/3] 开始采集 (PHASE=%s)...", PHASE)
    PHASES[PHASE](model, x, device)

    logger.info("=" * 60)
    logger.info("采集完成")
    logger.info("=" * 60)
    logger.info("结果保存在: %s", os.path.abspath(SAVE_PATH))
    logger.info(
        "按 SKILL.md「产物自检清单」核对目标阶段、rank、所需字段和 trace 完整性。"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    try:
        main()
    except Exception as exc:  # 顶层入口统一兜底，以非 0 退出码退出
        logger.error("Profiling 采集失败: %s", exc)
        sys.exit(1)
