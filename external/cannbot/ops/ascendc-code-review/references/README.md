# 规则集总览

> **声明**：本表**仅供人读**，用于快速了解全部规则文件的分类、定位与条款规模。机器路由（规则加载、侧别过滤、触发匹配）依赖各规则文件自身的 `<适用>` 声明头，**不依赖本表**。任何检视流程不得以「确认文件清单」为由读取本表；主题文件清单以各文件 `<适用>` 声明为准，本概览仅导航不参与判定。新增、修改或删除规则文件时，须按 `docs/rule-writing-standard.md` SYNC-1 同步更新本表。

## 规则集概览

<table>
  <thead>
    <tr><th>#</th><th>规则分类</th><th>规则文件</th><th>条款数(总计:275)</th><th>规则描述</th><th>规则缩写</th><th>适用语言</th><th>适用侧别</th></tr>
  </thead>
  <tbody>
    <tr><td>1</td><td rowspan="2">AscendC红线和topN</td><td>ascendc-red-line.md</td><td>10</td><td>生产环境总结的红线问题清单</td><td>RED</td><td>C++</td><td>All</td></tr>
    <tr><td>2</td><td>ascendc-topk.md</td><td>17</td><td>高频检视风险，包括形状校验及失败路径、平台支持与模板选路</td><td>TOPK</td><td>C++</td><td>All</td></tr>
    <tr><td>3</td><td rowspan="5">AscendC通用规则</td><td>ascendc-kernel-rules.md</td><td>15</td><td>AscendC Kernel侧代码规则</td><td>KERNEL</td><td>C++</td><td>Kernel</td></tr>
    <tr><td>4</td><td>ascendc-host-rules.md</td><td>10</td><td>AscendC Host侧代码规则</td><td>HOST</td><td>C++</td><td>Host</td></tr>
    <tr><td>5</td><td>ascendc-log.md</td><td>6</td><td>Host 侧日志与错误码规范</td><td>LOG</td><td>C++</td><td>Host</td></tr>
    <tr><td>6</td><td>ascendc-sunset-api.md</td><td>2</td><td>官方废弃机制驱动的 API 兼容性约束</td><td>SUNSET</td><td>C++</td><td>All</td></tr>
    <tr><td>7</td><td>ascendc-precision-rules.md</td><td>8</td><td>输出正确性、数值精度与跨层运行时契约</td><td>PREC</td><td>C++</td><td>All</td></tr>
    <tr><td>8</td><td rowspan="3">C++通用规则</td><td>cpp-secure.md</td><td>15</td><td>C++安全编码规范</td><td>SEC</td><td>C++</td><td>All</td></tr>
    <tr><td>9</td><td>cpp-general.md</td><td>39</td><td>C++通用编码规范</td><td>GEN</td><td>C++</td><td>All</td></tr>
    <tr><td>10</td><td>cpp-style.md</td><td>16</td><td>C++代码风格规范</td><td>STYLE</td><td>C++</td><td>All</td></tr>
    <tr><td>11</td><td rowspan="9">领域专项规则</td><td>mc2-specific.md</td><td>41</td><td>MC2通信计算领域规则</td><td>MC2</td><td>不限</td><td>All</td></tr>
    <tr><td>12</td><td>ascendc-simt.md</td><td>23</td><td>AscendC SIMT领域规范</td><td>SIMT</td><td>C++</td><td>Kernel</td></tr>
    <tr><td>13</td><td>blaze-specific.md</td><td>21</td><td>Blaze矩阵乘框架领域规则</td><td>BLAZE</td><td>C++</td><td>Host, Kernel</td></tr>
    <tr><td>14</td><td>hccl_code-review.md</td><td>22</td><td>HCCL 协同代码检视</td><td>HCCL</td><td>C++</td><td>All</td></tr>
    <tr><td>15</td><td>hca_architecture-rules.md</td><td>1</td><td>HCCL/HCOMM 源码分层依赖检视</td><td>HCA</td><td>C++</td><td>All</td></tr>
    <tr><td>16</td><td>gmm_integration.md</td><td>6</td><td>GMM 实现、接入及合入证据核对</td><td>GMM</td><td>不限</td><td>All</td></tr>
    <tr><td>17</td><td>shmem_code-review.md</td><td>4</td><td>SHMEM 库的传输、同步、资源复用和精度验收</td><td>SHMEM</td><td>不限</td><td>All</td></tr>
    <tr><td>18</td><td>bsa_specific.md</td><td>9</td><td>BSA/GBSA 块稀疏注意力领域规则</td><td>BSA</td><td>不限</td><td>All</td></tr>
    <tr><td>19</td><td>matmul_specific.md</td><td>12</td><td>Matmul 编码规范，覆盖接口校验、辅助张量视图、尾块对齐、批量转置、资源、分核、同步、规约和精度回归</td><td>MATMUL</td><td>不限</td><td>All</td></tr>
  </tbody>
</table>

[问题级别与细粒度根因](problem-levels.md) 说明 lv0～lv3 的固定分类及判断依据，供通用检视方法按需引用，不作为额外规则文件路由。
