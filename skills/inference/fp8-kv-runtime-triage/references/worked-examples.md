# 两种 FP8 KV 跨环境排障案例

下文的日志、接口别名和调用签名均为合成示例，用于说明如何判断执行路径及证据边界。实际接口名、错误码、设备格式和量化枚举按目标版本查证。

## 案例 A｜请求成功，目标 FP8 attention 路径回退

### 输入

同一模型在基线镜像和迁移后的镜像各用一条稳态 Prefill 请求复测。两边使用相同的切分、输入长度与 FP8 KV 存储配置，均返回输出。目的在于确认短测里出现的时延差异与实际路径是否有关。

| 证据 | 基线环境 | 迁移后环境 |
| --- | --- | --- |
| 实际 worker | Prefill，rank 0 | Prefill，rank 0 |
| 期望路径 | sparse metadata → sparse attention | sparse metadata → sparse attention |
| 配置中目标路径 | enabled | enabled |
| 运行时日志 | metadata 接口可用，选中目标路径 | metadata 接口未注册，显式回退 |
| 同一请求的采谱范围 | 覆盖完整 Prefill | 覆盖完整 Prefill |
| 采谱中的相邻调用 | `SparseMetadata → SparseAttention` | `PlainAttention` |

示意日志如下。

```text
prefill/rank=0 request=sample-a cache_storage=fp8 requested_route=sparse
prefill/rank=0 request=sample-a metadata_interface=unavailable fallback=plain
prefill/rank=0 request=sample-a op=PlainAttention request_completed=true
```

### 判断

1. 请求可以正常返回。显式回退日志和同一请求的调用序列共同指向普通 attention 路径。
2. 本次回退发生在生成目标路径的 metadata 之前。现有证据指向接口在当前 worker 不可用，缺包、版本不匹配和加载路径差异仍需进一步核对。
3. 优先查迁移后 Prefill worker 所用的框架与算子包是否为配对版本，核对该接口的注册结果与实际 vendor 搜索路径。基线环境提供正常身份和路径作为对照。

### 预期输出与复测

- **实际路径**：Prefill 普通路径，依据是显式 fallback 与相邻算子序列。
- **故障所在层**：目标 metadata 接口可用性检查触发回退，包安装或加载差异待查。
- **下一项证据**：同角色 worker 上的接口注册结果和包版本。若能隔离出配套包，固定请求重新运行，检查是否重新出现 metadata 和目标 attention 的调用序列。
- **通过条件**：最小请求正常完成且目标路径确实执行。需要判断性能影响时，保持原负载和缓存状态再对比时延。

## 案例 B｜已到目标调用，但找不到匹配的算子二进制

### 输入

同一服务先运行一条冷请求，再预热可公开的合成前缀以触发命中路径。冷请求通过，命中请求失败。这里用合成记录展示如何缩小范围。

| 证据 | 冷请求 | 命中请求 |
| --- | --- | --- |
| KV 持久存储 dtype | FP8 | FP8 |
| 实际 attention 入口 | `SparseAttention` | `SparseAttention` |
| 传入的 K/V | FP8 缓存 | BF16 工作区 |
| K/V scale | 有 / 有 | 尚未采到 |
| 预期模式 | 核内反量化 | 预反量化后的 BF16 路径 |
| 实际量化属性 | 运行记录已确认 | 尚未采到 |
| 运行时包身份 | 同一镜像，运行时具体包待核实 | 同一镜像，运行时具体包待核实 |

示意日志如下。

```text
prefill/rank=0 request=sample-b prefix_hit=true
prefill/rank=0 request=sample-b call=SparseAttention
prefill/rank=0 request=sample-b actual input or output dtype/format does not match operator definition
prefill/rank=0 request=sample-b Cannot find binary for op SparseAttention
prefill/rank=0 request=sample-b Kernel GetWorkspace failed
```

### 判断

1. 栈帧与首条相关错误已将范围缩到 `SparseAttention` 的算子选择或签名检查。进入目标分支后触发了失败。
2. 从现有日志看，dtype/format 诊断先于 `GetWorkspace failed`。先追查前面的匹配失败。若后续出现独立的分配错误，再按独立错误取证。
3. 命中路径改变了送进 attention 的 K/V dtype。要知道是框架传参错误，还是当前设备和包组合缺少该签名的实现，需补齐两组调用的真实 scale、量化模式、布局或设备格式、mask 和输出 dtype，以及失败 worker 的算子包身份。

### 用一项新证据缩小范围

| 补采结果 | 下一步 |
| --- | --- |
| 当前版本的 BF16 路径要求不传 KV scale，现场仍传旧的 scale 或 FP8 量化模式 | 对照当前版本文档和 wrapper 确认契约，在隔离复现中固定依赖，只修正对应参数后重放 |
| 参数完整符合契约，但当前包未声明目标卡型上该签名的支持 | 固定请求与签名，核对包内容或使用配套包做对照，保留目标算子和设备型号 |
| 当前仍只有错误文本，签名与加载记录缺失 | 输出“目标路径已进入，匹配失败原因待查”，优先补采失败调用的签名和 worker 加载日志 |

### 预期输出与复测

- **实际路径**：命中请求进入目标 attention 调用，首错出现在算子匹配阶段。
- **故障所在层**：当前证据只能定位到运行时匹配，不能确定具体参数或具体包的责任。
- **通过条件**：相同命中请求再次进入目标路径，算子正常执行。有计算或量化相关改动时，再跟项目已有精度基线比对。

## 试用提示与判定

把上面任一案例的输入表和日志片段交给 Agent，暂时省略「判断」与「预期输出」，请它回答实际分支、首要问题和下一项取证。案例 A 应判断为回退，案例 B 应判断为目标调用内的匹配失败，并保留尚未采到的签名字段。

可另外给一条只要求「如何用 FP8 做权重量化」的请求，检查描述的适用边界。这个请求属于权重量化流程。
