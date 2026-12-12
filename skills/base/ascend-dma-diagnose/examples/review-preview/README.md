# PR 效果预览

仓库只保留带宽 CSV、两张预览图和本说明。完整 HTML、SVG、规格 JSON 由 Skill 运行时生成，不随示例重复提交。

## 实测带宽表

![单卡与全卡并发实测带宽](bandwidth.png)

这是经授权公开的快速验收样本。[CSV](bandwidth.csv) 保留每卡实际 GB/s，图片显示两位小数；机器列改为 `machine_id`，已移除身份、BDF、连接关系、I/O 归属和内部路径，完整证据保留私有。

读表时对比相同内存、方向的 `solo` / `concurrent`。H2D+D2H 为双向合计；solo 总计留空，并发总计按共同时间窗计算，不直接相加各卡中位数。参数为每方向 64 MiB、循环 8 次、预热 1 次、重复 3 轮，Linux CPU performance 已核验；这是输出示例，不作持续带宽定标或 IOM 上限依据。

## 白皮书规格示意

![公开白皮书能力示意](whitepaper/public-capability-preview.png)

依据[华为《昇腾950 NPU架构白皮书》](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)第10、12–15页绘制（查阅于 2026-12-12）。图中的规格表指白皮书第13–15页；此图是公开芯片能力示意，非实机拓扑。Host CPU、IOM/IIO、根总线与布线保持未知，不用私有采集补齐。
