"""Offline report view contracts, using independently invented fixture data."""
import copy
from html.parser import HTMLParser
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dmalib import report_views as views


def tables():
    detail = dict(host_id="fictional-host", rank=7, case_id="invented-case", status="synthetic",
                  measurement_kind="synthetic_fixture", direction="H2D+D2H", GBs=0,
                  bytes_per_repeat=1 << 28, measured_bytes=None, bytes_source="requested_from_synthetic_case",
                  raw_path="raw/invented.jsonl", receipt_path="receipts/invented.json")
    fields = ["machine_ip", "hostname", "mode", "direction", "total_GBs", "card1_GBs", "card7_GBs", "memory",
              "buffer_MiB", "iters", "warmup", "repeats", "selected_cards", "CPU_performance", "CPU_performance_evidence", "source_cases"]
    return dict(fields=fields, ranks=[1, 7], rows=[dict(host_id="fictional-host", row_id="invented-row", machine_ip="192.0.2.61",
                hostname="fictional-host", mode="solo", direction="H2D+D2H", total_GBs=None, card1_GBs=None,
                card7_GBs=0, memory="pinned", buffer_MiB=128, iters=1, warmup=2, repeats=3, selected_cards="7",
                CPU_performance="verified", CPU_performance_evidence="receipts/invented.json", source_cases="invented-case",
                _rank_details={"7": detail})], device_fields=["machine_ip", "rank", "bdf", "root_bus", "io_unit", "io_unit_candidates"],
                device_rows=[dict(machine_ip="192.0.2.61", rank=7, bdf="f000:eb:06.2", root_bus="f000:e4", io_unit=None,
                                 io_unit_candidates='[{"unit_candidates": [8]}]')], detail_rows=[detail],
                notes=["虚构示例，不能作为实测。", "共同时间窗总带宽不由每卡速率相加得出。"])


class Elements(HTMLParser):
    def __init__(self):
        super().__init__(); self.elements = []

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))


class ReportViewsTests(unittest.TestCase):
    def test_wide_columns_match_csv_and_logical_ids_stay_sparse(self):
        data = tables(); before = copy.deepcopy(data); html = views.wide_table_html(data)
        parser = Elements(); parser.feed(html)
        fields = [attrs["title"] for tag, attrs in parser.elements if tag == "th"]
        self.assertEqual(fields, data["fields"])
        self.assertIn('>card1<small>GB/s', html); self.assertIn('>card7<small>GB/s', html)
        self.assertNotIn('>card0<', html); self.assertNotIn('>card2<', html)
        self.assertIn("performance（已核验）", html)
        self.assertEqual(before, data)

    def test_unknown_is_not_zero_and_synthetic_is_explicit(self):
        html = views.wide_table_html(tables())
        self.assertIn('class="rv-rate" title="未测', html)
        self.assertIn('class="rv-rate rv-synthetic"', html)
        self.assertIn('>0.00</td>', html)
        self.assertIn("synthetic_fixture", html)
        self.assertIn("requested_from_synthetic_case", html)
        self.assertIn("268,435,456 B (0.25 GiB)", html)
        self.assertIn("solo 为顺序进行的单卡测试", html)
        self.assertNotIn("所选卡每 repeat 总字节量</th>", html)

    def test_failed_tooltip_keeps_status_without_false_rate(self):
        data = tables(); data["rows"][0]["card7_GBs"] = None
        data["rows"][0]["_rank_details"]["7"].update(status="failed", error="copy failed", measurement_kind="hardware")
        html = views.wide_table_html(data)
        self.assertIn("状态: 失败", html); self.assertIn("copy failed", html)
        self.assertNotIn('>0.00</td>', html)

    def test_html_text_and_attributes_are_escaped(self):
        data = tables(); attack = '\"><img src=x onerror=alert(1)>'
        data["rows"][0].update(hostname=attack, host_id=attack, source_cases=attack)
        data["rows"][0]["_rank_details"]["7"]["error"] = attack
        data["device_rows"][0]["bdf"] = attack
        html = views.wide_table_html(data) + views.device_table_html(data)
        self.assertNotIn("<img", html); self.assertIn("&lt;img", html)
        parser = Elements(); parser.feed(html)
        self.assertFalse(any("onerror" in attrs for _, attrs in parser.elements))

    def test_device_map_keeps_candidates_separate(self):
        html = views.device_table_html(tables())
        self.assertIn("I/O 候选（未确认）", html)
        self.assertIn("IOM / IIO", html); self.assertIn("f000:eb:06.2", html)
        self.assertIn("不代表已经确认", html)
        self.assertIn('>—</td>', html)

    def test_empty_views_explain_unknown(self):
        self.assertIn("尚无带宽结果", views.wide_table_html({}))
        self.assertIn("不按 BDF 编号猜测", views.device_table_html({}))
        self.assertIn("未采集硬件档案", views.profile_html(None))

    def test_profile_preserves_sources_reference_and_unknown(self):
        profile = dict(sections=[dict(id="fictional", title="虚构硬件档案", fields=[dict(id="memory", label="内存容量", value=None,
            unit="GiB", status="unknown", provenance="unknown", source=None, evidence_refs=[],
            provided_reference=dict(value=17, unit="GiB", provenance="official", status="provided", source="fictional-manual",
                                    source_date="2001-01-01", scope="specification only", method="invented method", evidence_refs=["invented-evidence"]))])],
            sources=[dict(source="fictional-manual", source_date="2001-01-01", provenance="official")], warnings=["仅为虚构测试。"])
        html = views.profile_html(profile)
        self.assertIn("未知 · 未知", html); self.assertIn("另有提供的参考值", html)
        self.assertIn("官方资料 · 外部提供", html); self.assertIn("fictional-manual", html)
        self.assertIn("specification only", html); self.assertIn("invented-evidence", html)
        self.assertIn("硬件档案来源清单", html)
        self.assertNotIn("已确认", html)

    def test_profile_cards_collapse_unknown_fields_keep_all_entry_points(self):
        profile = dict(sections=[dict(title="Invented host facts", fields=[
            dict(label="Known fact", value=13, status="recorded", provenance="measured", source="invented-raw"),
            dict(label="Unknown fact A", value=None, status="unknown", provenance="unknown"),
            dict(label="Unknown fact B", value=None, status="unknown", provenance="unknown")])])
        html = views.profile_html(profile)
        self.assertIn('class="rv-profile-grid"', html); self.assertIn('class="rv-profile-card"', html)
        self.assertIn("未采集 / 未知字段（2）", html)
        self.assertIn("Unknown fact A", html); self.assertIn("Unknown fact B", html)
        self.assertIn('class="rv-source"', html)
        self.assertNotIn(' open', html)
        self.assertIn('[data-theme=dark] .rv-scroll', views._CSS)

    def test_profile_sources_are_text_not_remote_links(self):
        profile = dict(sections=[dict(title="<script>alert(1)</script>", fields=[dict(label="x", value='<iframe src="https://invalid.example">',
            provenance="inferred", status="provided", source="javascript:alert(1)", evidence_refs=["<img src=x>"])])],
            sources=[dict(source="https://invalid.example", provenance="official")])
        html = views.profile_html(profile)
        self.assertNotIn("<script", html); self.assertNotIn("<iframe", html); self.assertNotIn("<img", html)
        self.assertNotIn('href=', html); self.assertIn("推断 · 外部提供", html)

    def test_standalone_is_offline_links_details_and_filename(self):
        data = tables()
        with tempfile.TemporaryDirectory() as directory:
            path = views.standalone_bandwidth(directory, data)
            self.assertEqual(Path(directory) / "dma_bandwidth.html", path)
            html = path.read_text(encoding="utf-8")
        self.assertIn('href="dma_bandwidth.csv"', html); self.assertIn('href="device-map.csv"', html)
        self.assertIn('href="bandwidth-details.csv"', html); self.assertIn('href="report.html"', html)
        self.assertIn('href="raw/invented.jsonl"', html); self.assertIn("逐卡状态与证据", html)
        self.assertIn("default-src 'none'", html); self.assertNotIn('<script', html)
        self.assertNotIn('https://', html); self.assertNotIn('src=', html)

    def test_detail_paths_cannot_open_external_or_parent_files(self):
        data = tables(); data["detail_rows"][0].update(raw_path="javascript:alert(1)", receipt_path="../outside.json",
                                                    CPU_performance_evidence="https://invalid.example")
        with tempfile.TemporaryDirectory() as directory:
            html = views.standalone_bandwidth(directory, data).read_text(encoding="utf-8")
        parser = Elements(); parser.feed(html)
        links = [attrs.get("href") for tag, attrs in parser.elements if tag == "a"]
        self.assertTrue(all(link and ":" not in link and ".." not in link for link in links))
        self.assertNotIn('href="javascript:', html); self.assertNotIn('href="../', html)


if __name__ == "__main__":
    unittest.main()
