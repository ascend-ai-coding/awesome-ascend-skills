# 950DT公开规格能力示意

打开 [public-reference.html](public-reference.html)。图由 Graphviz 渲染，CPU在上、I/O居中、单NPU功能居下；虚线仅是概念关联。它不展示实际服务器的设备数量、rank/BDF、根总线、IOM/IIO或NIC/NVMe物理连接。

事实来源为[华为《昇腾950 NPU架构白皮书》](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)，查阅日期2026-12-12。PDF第10页说明端口通道，第12页给出芯片组织，第13–15页的规格表用于简要事实摘要。未复制原图或全文。

`public-specification-source.json` 是带来源的输入，可由skill的`--hardware-profile`读取；`hardware-profile.json/.md`是生成后的视图，保留所有未知类别。`public-capability.dot/.svg` 是独立概念图，不能替换成真实PCIe采集证据。`sources-and-scope.json`保存范围和限制。没有DMA测量，也没有虚构带宽表。

本示例不确认实装SKU；内存容量选项不擅自和算力档位配对。NPU的AI CPU不是Host CPU。规格中的双向合计与PCIe payload实测不同；复用端口能力不可同时相加。CPU/DDR/NUMA、实际PCIe协商、共享路径、NIC/NVMe、整机汇总均未知。

复现只渲染公开资料，不访问服务器：

```bash
python3 generate_public_reference.py --skill-root /path/to/ascend-dma-diagnose --dot /path/to/dot
```

要交付实际诊断，应另附授权机器生成的宽带宽表和完整证据；公开资料示意不参与硬件因果确认。真实结果继续保存在用户私有目录，不纳入公开PR。
