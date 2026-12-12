# 硬件资料与采集上下文

提供的规格资料不等于本轮独立验证；未知不表示为零或不支持。

采集对象：—

明确提供的机器 IP：—

## 本轮对象与范围

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| 采集对象 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 型号 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 厂商 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 架构 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 插槽数 | — | 个 | unknown / unknown | 未采集或未提供可核验资料 |
| 已采集逻辑 CPU 数 | — | 个 | unknown / unknown | 未采集或未提供可核验资料 |
| 已采集逻辑 NPU 条目数 | — | 个 | unknown / unknown | 未采集或未提供可核验资料 |
| NPU 型号 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 整机形态 | — | — | unknown / unknown | 未采集或未提供可核验资料 |

## 主机内存、NUMA 与策略

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| NUMA 与 CPU 亲和性 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 已采集 NUMA 节点的 OS 可见内存 | — | KiB | unknown / unknown | 未采集或未提供可核验资料 |
| DDR 数据率 | — | MT/s | unknown / unknown | 未采集或未提供可核验资料 |
| DIMM 容量 | — | GiB | unknown / unknown | 未采集或未提供可核验资料 |
| DIMM 数量与插槽分布 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 内存通道配置 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| NPS 配置 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 性能策略 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| BIOS 性能策略 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 间互联 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU 间互联带宽 | — | GB/s | unknown / unknown | 未采集或未提供可核验资料 |

## NPU 规格与芯片结构

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| MXFP4 算力 | \[2007, 1784, 1561\] | TFLOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| FP8 算力 | \[1034, 919, 804\] | TFLOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| INT8 算力 | \[1034, 919, 804\] | TOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| BF16 算力 | \[547, 486, 425\] | TFLOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| FP16 算力 | \[547, 486, 425\] | TFLOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| TF32 算力 | \[273, 243, 212\] | TFLOPS | provided / official | 单芯片Cube+Vector公开规格的三个配置档位；不认定用户机器属于任一档，不代表稀疏算力或实测；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 单个 NPU 的设备内存容量 | \[144, 96\] | GB | provided / official | 官方单芯片内存容量选项；按原单位GB列示，不转换GiB，不与算力档位擅自配对；华为《昇腾950 NPU架构白皮书》PDF第14页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 单个 NPU 的设备内存带宽 | 4 | TB/s | provided / official | 单芯片Memory规格；不是PCIe DMA带宽；该表未说明单向或读写合计；不自行拆分；华为《昇腾950 NPU架构白皮书》PDF第14页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 芯片与 Die 结构 | 2 AI Die + 2 IO Die + 4 memory modules; UMA | — | provided / official | 950DT芯片组织；不是板级走线图；华为《昇腾950 NPU架构白皮书》PDF第12页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=12；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 缓存层次与容量 | 128 MB L2 | — | provided / official | 单芯片L2公开容量；不代表Host CPU缓存；华为《昇腾950 NPU架构白皮书》PDF第15页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=15；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 计算与调度单元 | STARS 2.0 | — | provided / official | NPU片上任务调度；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 片上辅助 CPU | Linx816; 8C16T / 6C12T | — | provided / official | NPU内置AI CPU；不是Host CPU型号；华为《昇腾950 NPU架构白皮书》PDF第14页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |

## 主机与设备的可观测 I/O

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| CPU PCIe 能力 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| NPU 端点 PCIe 协商状态与能力 | — | GT/s / lanes | unknown / unknown | 未采集或未提供可核验资料 |
| NPU 端点链路编码后单向上限 | — | GB/s | unknown / unknown | 未采集或未提供可核验资料 |
| 逻辑卡、BDF 与主机亲和性 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| CPU I/O 单元映射 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| PCIe 网卡与接口 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| NVMe 设备 | — | — | unknown / unknown | 未采集或未提供可核验资料 |

## 互联、扩展与可靠性

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| NPU 互联协议 | Unified Bus 2.0; URMA / UB Memory | — | provided / official | 芯片支持协议；不是实测peer连线；华为《昇腾950 NPU架构白皮书》PDF第13页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=13；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| NPU 互联拓扑 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| NPU 互联端口与通道 | 18 × x4; shared port resources | — | provided / official | 芯片I/O能力；已启用端口与布线未知；华为《昇腾950 NPU架构白皮书》PDF第10页（每端口x4）、第15页（18 Port）；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=10；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| NPU I/O 规格带宽 | 2016 | GB/s | provided / official | UB总规格；不能与PCIe吞吐相加；端口复用与光模块限制另核验；bidirectional aggregate；华为《昇腾950 NPU架构白皮书》PDF第15页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=15；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 跨节点互联 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 跨节点互联带宽 | — | GB/s | unknown / unknown | 未采集或未提供可核验资料 |
| 对外网络接口规格 | 2 × 400 Gbit/s UBoE; shares 2 UB ports | — | provided / official | 芯片协议接口能力；不代表另装PCIe网卡或实装网络连线；华为《昇腾950 NPU架构白皮书》PDF第15页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=15；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| 节点与集群扩展方式 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 扩展规模与限制 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| RAS 与可靠性 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 通信卸载能力 | — | — | unknown / unknown | 未采集或未提供可核验资料 |
| 散热与功耗规格 | — | — | unknown / unknown | 未采集或未提供可核验资料 |

## 节点汇总规格

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| 节点算力汇总 | — | TFLOPS / TOPS | unknown / unknown | 未采集或未提供可核验资料 |
| 节点设备内存容量汇总 | — | GiB | unknown / unknown | 未采集或未提供可核验资料 |
| 节点设备内存带宽汇总 | — | GB/s | unknown / unknown | 未采集或未提供可核验资料 |
| 节点互联带宽汇总 | — | GB/s | unknown / unknown | 未采集或未提供可核验资料 |

## 补充资料

| 项目 | 值 | 单位 | 状态 / 来源类型 | 口径与来源 |
| --- | --- | --- | --- | --- |
| custom.npu_pcie_capability | PCIe 5.0 ×16; EP / RC; shares 4 UB ports | — | provided / official | 芯片PCIe能力，不是Host CPU能力或当前协商状态；华为《昇腾950 NPU架构白皮书》PDF第15页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=15；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |
| custom.npu_pcie_spec_rate | 128 | GB/s | provided / official | 白皮书标称双向PCIe规格；不是编码后payload或H2D实测；bidirectional aggregate；华为《昇腾950 NPU架构白皮书》PDF第15页；https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=15；2026-12-12；官方公开文件事实摘要；日期为本次查阅日，不代表发布日期 |

## 数据限制

- 本页仅是公开规格，不是服务器拓扑、物理连线或性能测量。
- Supplied specifications are labelled references, not independently verified measurements.
- Unknown fields have no sufficient collected evidence or supplied specification; unknown does not mean zero or unsupported.
