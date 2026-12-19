# 本地知识库

- `staging/`：进化运行期写入，未审核。
- `promoted/`：审核通过，待提 PR。
- `rejected/`：未通过，留档。
- `manifest.jsonl`：逐条状态与来源。

运行期只写 staging；`knowledge_local.py promote` 后由 `pr` 同步到 cannbot-knowledge 并发起 PR。
