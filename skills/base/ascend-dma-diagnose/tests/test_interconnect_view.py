"""Synthetic diagram composition fidelity, without hardware-shaped fixtures."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from dmalib import interconnect_view as view

SVG='<svg xmlns="http://www.w3.org/2000/svg" width="100" height="80" viewBox="0 0 100 80"><defs><linearGradient id="shared"/></defs><rect id="node" width="20" height="20" fill="url(#shared)"/><text>&lt;fixture&gt;</text></svg>'


def test_combined_export_preserves_views_and_renames_shared_ids(tmp_path):
    for name in ('topology-machine.svg','topology-fabric.svg','io-fixture.svg'):
        (tmp_path/name).write_text(SVG)
    io=dict(status='complete',source_nic_bdfs=['f001:ef:03.2'],source_nvme_bdfs=[],panels=[
        dict(status='complete',svg_path='io-fixture.svg',title='虚构分区 <unsafe>')])
    metadata=view.compose(tmp_path,dict(host='fictional',provenance=dict(data_origin='synthetic')),io)
    result=(tmp_path/'topology-interconnect.svg').read_text();root=ET.fromstring(result)
    ids=[e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids)==len(set(ids))
    assert root.get('data-origin')=='synthetic'
    assert root.get('data-fixture-kind')=='SYNTHETIC_FIXTURE'
    visible=' '.join(root.itertext())
    assert '合成示例（非实测）' in visible
    assert 'CPU / NPU / 逻辑互联 / 网络 / 存储连接视图' in visible
    assert 'SYNTHETIC' not in visible
    assert 'peer fabric' not in visible
    assert len(metadata['panels'])==3
    assert metadata['source_nic_bdfs']==['f001:ef:03.2']
    assert '&lt;unsafe&gt;' in result
    assert 'source_nic_bdfs' in (tmp_path/'topology-interconnect.json').read_text()
    assert not any(e.tag.endswith('line') for e in root.iter())
    html=view.panels_html(tmp_path,io)
    assert '<img' not in html and '<svg' in html
    assert '&lt;unsafe&gt;' in html


def test_missing_view_is_recorded_without_invented_content(tmp_path):
    (tmp_path/'topology-machine.svg').write_text(SVG)
    metadata=view.compose(tmp_path,{},dict(status='unavailable',panels=[]))
    assert len(metadata['panels'])==1
    assert metadata['warnings']
    assert metadata['io_status']=='unavailable'
    result=(tmp_path/'topology-interconnect.svg').read_text();root=ET.fromstring(result)
    assert root.get('data-origin')=='recorded'
    assert root.get('data-fixture-kind') is None
    assert '主机 · 整机互联总览' in ' '.join(root.itertext())


def test_compositor_rejects_paths_outside_generated_views(tmp_path):
    with pytest.raises(ValueError):view._load(tmp_path,'../private.svg')
    with pytest.raises(ValueError):view._load(tmp_path,'file.svg#fragment')
