# PR 效果预览

这里放两类经发布范围确认的示例，分别说明来源，便于检视功能和输出效果。

## 实测归一化结果

![实测归一化结果](normalized-results.png)

这是一次授权环境中的真实测量快照，经归一化和聚合后公开。没有 IP、主机/容器名、硬件型号、设备数量、rank/BDF、连接关系、绝对 GB/s、精确采集时间或原始日志。

对每个设备，使用控制条件相同的 concurrent 带宽除以对应 solo 带宽，再对这些配对比值取中位数。图中 solo 基准为 `1.00`，公开数值保留两位小数；不是“带宽中位数相除”，也不是整机并发总带宽与单卡带宽相比。pinned、pageable 分开计算；H2D+D2H 的分子和分母均为双向合计口径。公开数值见 [CSV](normalized-results.csv)。

该图展示此快照中的单卡/并发差异，不能据此推断机器型号、实际规模、物理拓扑、CPU I/O 层级或硬件带宽上限。原始样本、内容验证、CPU 策略、时窗及哈希核对保留在私有验收记录中；公开图片不能替代其他机器的实测。

重画图只需 Python 和 matplotlib，不访问设备：

```bash
python3 render_results.py
```

matplotlib 仅用于这张预览图的生成，不是 DMA 控制器的依赖。图由公开的舍入 CSV 生成；它不读取真实机器文件。

## 白皮书公开规格图

![公开白皮书能力示意](whitepaper/public-capability-preview.png)

来源：[华为《昇腾950 NPU架构白皮书》](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)，第10、12–15页。[完整页面与来源](whitepaper/public-reference.html) · [规格输入](whitepaper/public-specification-source.json) · [SVG](whitepaper/public-capability.svg)。

这是按公开资料独立绘制的芯片能力示意，不是实测服务器的脱敏拓扑。图中的 CPU/I/O 上下文不指定实际型号、数量、根总线或走线；规格档位不自动配成某台机器。它用于展示报告的分层、规格来源和未知项。

上述两类材料的来源分开：实测归一化图不借用白皮书数值，白皮书图不引用私有采集。此目录的公开范围已由材料所有者确认，不构成对其他环境数据的公开授权。
