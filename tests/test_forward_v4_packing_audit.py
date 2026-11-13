"""Packing provenance/control tests; no corpus work or neural execution."""
import json

import pytest

from casmi.forward import v4_packing_audit as packing
from casmi.forward.v4_data import TARGET_RULE, V4BatchShape
from casmi.receipt import file_digest


def certificate(tmp_path):
    origin=tmp_path/'origin.json'
    origin.write_text('{}')
    source=tmp_path/'inventory.py'
    source.write_text('# exact executed inventory source\n')
    report={'refinement_complete':True,'candidate_cap_certified':False,
            'target_rule':TARGET_RULE,
            'guaranteed_edge_upper_bound':10_000_000,'guaranteed_atomic_bin_upper_bound':900_000,
            'grid_width':.01,'cutoff_sigma':8.,'binding':{
                'manifest':file_digest(origin)['sha256'],'source':file_digest(source)['sha256']}}
    return origin,source,report


def test_larger_cap_can_use_complete_certificate_that_failed_smaller_proposal(tmp_path):
    origin,source,report=certificate(tmp_path)
    packing.validate_certificate(report,origin,source,16_000_000,2_000_000)
    with pytest.raises(ValueError,match='below'):
        packing.validate_certificate(report,origin,source,8_000_000,2_000_000)
    report['refinement_complete']=False
    with pytest.raises(ValueError,match='incomplete'):
        packing.validate_certificate(report,origin,source,16_000_000,2_000_000)


def test_certificate_is_bound_to_both_manifest_and_executed_inventory_source(tmp_path):
    origin,source,report=certificate(tmp_path)
    source.write_text('# a different method\n')
    with pytest.raises(ValueError,match='source changed'):
        packing.validate_certificate(report,origin,source,16_000_000,2_000_000)


def test_prefix_rejects_old_or_different_recipe_records():
    records=[{'logical':0,'complete':True,'packing_manifest_sha256':'recipeA'}]
    packing.validate_prefix(records,'recipeA')
    with pytest.raises(ValueError,match='another'):
        packing.validate_prefix(records,'recipeB')
    with pytest.raises(ValueError,match='ordered'):
        packing.validate_prefix([{'logical':0,'group_sizes':[10]}],'recipeA')
    with pytest.raises(ValueError,match='ordered'):
        packing.validate_prefix([{'logical':1,'complete':True}])


def test_clone_preserves_biology_and_starts_fresh_prefix(tmp_path,monkeypatch):
    old=tmp_path/'old'
    old.mkdir()
    owners=old/'owners.parquet'
    owners.write_bytes(b'frozen biological roster')
    exclusions=old/'negative_exclusions.json'
    exclusions.write_text('{"frozen":true}\n')
    shape=V4BatchShape(2,256,64,2,256,64,64,64,64,64,64,64,100,100)
    original={'status':'packing_audit','inputs':{str(p):file_digest(p) for p in (owners,exclusions)},
              'eligible_owners':3,'eligible_acquisitions':7,'epochs':1,'source_hashes':{},
              'shape':vars(shape),'preparation_recipe':{'grid_edge_cap':100,'grid_bin_cap':100},
              'memory_inventory':{'parent_weight_storage_bytes':30},'exposure':{'frozen':False},'audit':{}}
    path=old/'manifest.json'
    path.write_text(json.dumps(original))
    prefix=old/'packing_audit.json'
    prefix.write_text('[{"logical":0}]')
    executed=old/'inventory.py'
    executed.write_text('# original method\n')
    report={'refinement_complete':True,'candidate_cap_certified':True,'owners':3,'acquisitions':7,'target_rule':TARGET_RULE,
            'guaranteed_edge_upper_bound':200,'guaranteed_atomic_bin_upper_bound':150,
            'grid_width':.01,'cutoff_sigma':8.,'binding':{
                'manifest':file_digest(path)['sha256'],'source':file_digest(executed)['sha256']}}
    cert=old/'certificate.json'
    cert.write_text(json.dumps(report))
    monkeypatch.setattr(packing,'verify_manifest_inputs',lambda *args:None)
    from casmi.forward import v4_budget
    monkeypatch.setattr(v4_budget,'verify_inventory_origin',lambda path,archive:json.loads(path.read_text()))
    before_manifest=path.read_bytes()
    before_prefix=prefix.read_bytes()
    new=packing.clone_namespace(path,tmp_path/'new',cert,executed,300,200,2)
    result=json.loads(new.read_text())
    assert path.read_bytes()==before_manifest and prefix.read_bytes()==before_prefix
    assert (new.parent/'owners.parquet').read_bytes()==owners.read_bytes()
    assert (new.parent/'packing_audit.json').read_text().strip()=='[]'
    assert result['shape']['grid_edges']==300 and result['exposure']['frozen'] is False
    assert str(new.parent/'owners.parquet') in result['inputs']
    assert str(owners) not in result['inputs']
    assert packing.clone_namespace(path,new.parent,cert,executed,300,200,2)==new
    with pytest.raises(ValueError,match='recipe changed'):
        packing.clone_namespace(path,new.parent,cert,executed,400,200,2)


def test_worker_reports_full_task_time_and_never_returns_buffer(monkeypatch):
    class Collator:
        def iter_groups(self,data,groups):
            yield {'n_groups':1,'grid_edges':20,'grid_bins':10,'collate_seconds':.001,'buf':bytearray(50)}
    monkeypatch.setattr(packing,'_COLLATOR',Collator())
    monkeypatch.setattr(packing,'_DATA',None)
    monkeypatch.setattr(packing,'_MANIFEST_SHA','frozen')
    result=packing._worker_audit((0,[object()],float('inf')))
    assert result['complete'] and result['group_sizes']==[1]
    assert 'buf' not in result and result['packing_manifest_sha256']=='frozen'
    assert result['seconds']>=0 and result['worker_peak_rss_bytes']>0


def test_inventory_cli_delegates_to_public_method_without_duplicate_math(tmp_path,monkeypatch):
    from casmi.forward import v4_budget
    called=[]
    monkeypatch.setattr(v4_budget,'inventory_atomic_cap',lambda *args,**kwargs:called.append((args,kwargs)))
    packing.main(['inventory','--manifest',str(tmp_path/'manifest.json'),'--out',str(tmp_path/'certificate.json'),
                  '--candidate-cap','16000000','--seconds','90'])
    assert called[0][1]=={'candidate_cap':16000000,'seconds':90.,'source_archive':None}
    assert called[0][0]==(tmp_path/'manifest.json',tmp_path/'certificate.json')


def test_worker_keeps_no_roster_and_uses_readonly_numeric_mmaps(tmp_path,monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'shape':vars(V4BatchShape(2,256,64,2,256,64,64,64,64,64,64,64,100,100)),
        'measurement_reference':{},'parent_train_config':{}}))
    np.save(tmp_path/'ce.npy',np.array([[1.,2.]],np.float32))
    np.save(tmp_path/'peak_off.npy',np.array([0,3],np.int64))
    spectra=SimpleNamespace(path=tmp_path,meta='unused metadata',ce=np.array([[1.,2.]]),peak_off=np.array([0,3]))
    monkeypatch.setattr(packing,'SpectrumStore',lambda:spectra)
    monkeypatch.setattr(packing,'MolStore',lambda cache:'readonly molstore')
    monkeypatch.setattr(packing,'mol_cache',lambda:'cache')
    monkeypatch.setattr(packing,'V4Collator',lambda *args,**kwargs:'collator')
    monkeypatch.setattr(packing,'TrainingData',lambda *args,**kwargs:pytest.fail('workers must not load the roster'))
    packing._worker_init(str(manifest),file_digest(manifest)['sha256'])
    assert vars(packing._DATA).keys()=={'store','spectra'}
    assert not hasattr(packing._DATA.spectra,'meta')
    assert isinstance(spectra.ce,np.memmap) and not spectra.ce.flags.writeable
    assert isinstance(spectra.peak_off,np.memmap) and not spectra.peak_off.flags.writeable
