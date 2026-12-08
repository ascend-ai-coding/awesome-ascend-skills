#!/usr/bin/env python3
"""把 run_perf_matrix.py 的结果转换为 Excel 性能报告。"""
import argparse
import json
import os
import sys

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except ImportError:
    print("缺少 openpyxl，请先执行: pip install openpyxl")
    sys.exit(1)

SUMMARY_HEADERS = [
    "部署形态与卡数", "上下文长度", "平均输入(tokens)", "平均输出(tokens)",
    "配置prefix cache命中率(%)", "总请求数", "最大并发数", "系统并发数",
    "请求频率(req/s)", "TTFT平均(ms)", "TTFT P90(ms)", "TPOT平均(ms)",
    "TPOT P90(ms)", "E2E时间(s)", "输入吞吐(tok/s)", "单卡输入吞吐(tok/s)",
    "单卡E2E输出吞吐(tok/s)", "QPS", "实测prefix命中率(%)", "是否满足SLO",
    "镜像版本", "备注",
]

RAW_HEADERS = [
    "scenario_id", "context", "concurrency", "configured_hit_rate(%)",
    "measured_hit_rate(%)", "total_req", "max_cc", "cc", "rr",
    "ttft_avg", "ttft_p90", "tpot_avg", "tpot_p90", "e2e_s",
    "input_tp", "single_input_tp", "single_e2e_tp", "qps",
    "slo_ok", "status", "exit_code", "elapsed_s", "log",
]

THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEADER_FILL = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=10)
TITLE_FILL = PatternFill("solid", fgColor="DDEBF7")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", default="results/summary.json")
    p.add_argument("--raw", default="results/raw.jsonl")
    p.add_argument("--out", default="results/vllm_ascend_perf_report.xlsx")
    p.add_argument("--title", default="vLLM-Ascend 推理性能测试报告")
    return p.parse_args()


def cell_value(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return round(value, 2)
    return value


def write_header(ws, row, headers):
    for col, name in enumerate(headers, 1):
        cell = ws.cell(row=row, column=col, value=name)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[row].height = 36


def write_row(ws, row, values):
    for col, value in enumerate(values, 1):
        if isinstance(value, float) and col == 18:
            shown = round(value, 4)
        else:
            shown = cell_value(value)
        cell = ws.cell(row=row, column=col, value=shown)
        cell.border = BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center")
        if isinstance(shown, float):
            cell.number_format = "0.0000" if col == 18 else "0.00"


def style_meta(ws, row, label, value, max_col=22):
    ws.cell(row=row, column=1, value=label).font = Font(bold=True)
    ws.cell(row=row, column=1).fill = TITLE_FILL
    ws.cell(row=row, column=1).border = BORDER
    ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=max_col)
    c = ws.cell(row=row, column=2, value=value)
    c.alignment = Alignment(horizontal="left", vertical="center")
    c.border = BORDER


def selected_values(meta, item):
    sel = item["selected"]
    return [
        meta.get("deploy_shape"), item.get("context"),
        sel.get("avg_input"), sel.get("avg_output"),
        sel.get("configured_hit_rate"), sel.get("total_req"),
        sel.get("max_cc"), sel.get("cc"), sel.get("rr"),
        sel.get("ttft_avg"), sel.get("ttft_p90"),
        sel.get("tpot_avg"), sel.get("tpot_p90"), sel.get("e2e_s"),
        sel.get("input_tp"), sel.get("single_input_tp"),
        sel.get("single_e2e_tp"), sel.get("qps"),
        sel.get("measured_hit_rate"), "是" if sel.get("slo_ok") else "否",
        meta.get("image"),
        f"data_num={sel.get('total_req')}; prefix={'on' if (sel.get('configured_hit_rate') or 0) > 0 else 'off'}",
    ]


def main():
    args = parse_args()
    with open(args.summary, "r", encoding="utf-8") as f:
        summary = json.load(f)
    meta = summary["metadata"]
    items = summary["scenarios"]

    wb = Workbook()
    ws = wb.active
    ws.title = "性能测试汇总"

    total_col = len(SUMMARY_HEADERS)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=total_col)
    title = ws.cell(row=1, column=1, value=args.title)
    title.font = Font(bold=True, size=16, color="1F4E79")
    title.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 30

    meta_rows = [
        ("测试时间", meta.get("tested_at")),
        ("主机", meta.get("hostname")),
        ("镜像版本", meta.get("image")),
        ("模型", meta.get("model")),
        ("部署形态", meta.get("deploy_shape")),
        ("NPU", meta.get("npu")),
        ("服务参数", f"max-model-len={meta.get('max_model_len')}, "
                     f"max-num-seqs={meta.get('max_num_seqs')}, "
                     f"prefix-caching={meta.get('prefix_caching')}"),
        ("SLO", f"TPOT 平均 <= {meta.get('slo_ms')} ms"),
    ]
    row = 3
    for label, value in meta_rows:
        style_meta(ws, row, label, value, total_col)
        row += 1

    header_row = row + 1
    write_header(ws, header_row, SUMMARY_HEADERS)
    slo_col = SUMMARY_HEADERS.index("是否满足SLO") + 1
    first_data_row = header_row + 1
    data_row = first_data_row
    for item in items:
        write_row(ws, data_row, selected_values(meta, item))
        slo_cell = ws.cell(row=data_row, column=slo_col)
        slo_cell.fill = PatternFill(
            "solid", fgColor="C6EFCE" if item["selected"].get("slo_ok") else "FFC7CE")
        data_row += 1

    note_row = data_row + 1
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=total_col)
    note = ws.cell(
        row=note_row, column=1,
        value="口径：系统并发数 = 满足 TPOT 平均 SLO 的最大并发；平均输入/输出 = 每请求平均 token 数（含 chat template）；"
              "单卡E2E输出吞吐 = (输入+输出)总 token / 卡数，单卡输入吞吐 = 输入 token / 卡数；"
              "实测命中率来自 /metrics 的 prefix_cache hits/queries 差分。")
    note.font = Font(italic=True, size=9, color="595959")
    note.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[note_row].height = 30

    widths = [16, 12, 14, 14, 20, 10, 10, 10, 14, 12, 12, 12, 12, 11, 16, 16, 18, 11, 18, 12, 34, 26]
    for col, width in enumerate(widths[:total_col], 1):
        ws.column_dimensions[get_column_letter(col)].width = width
    ws.freeze_panes = ws.cell(row=first_data_row, column=1).coordinate

    raw_ws = wb.create_sheet("原始扫描数据")
    write_header(raw_ws, 1, RAW_HEADERS)
    raw_records = []
    if os.path.isfile(args.raw):
        with open(args.raw, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    raw_records.append(json.loads(line))
    for idx, record in enumerate(raw_records, 2):
        values = []
        for header in RAW_HEADERS:
            key = header.replace("(%)", "")
            values.append(record.get(key))
        write_row(raw_ws, idx, values)
    raw_widths = [22, 12, 11, 18, 18, 10, 9, 9, 8, 10, 10, 10, 10, 9, 14, 16, 16, 10, 8, 10, 9, 10, 50]
    for col, width in enumerate(raw_widths, 1):
        raw_ws.column_dimensions[get_column_letter(col)].width = width
    raw_ws.freeze_panes = "A2"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wb.save(args.out)
    print(f"PASS Excel 报告已生成: {args.out}")
    print(f"     场景数: {len(items)}，原始压测点: {len(raw_records)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
