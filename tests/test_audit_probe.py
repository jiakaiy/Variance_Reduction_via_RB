"""Pure NumPy audit checks; synthetic finite vectors, not LLaDA evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / 'tools' / 'audit_probe.py'
spec = importlib.util.spec_from_file_location('audit_probe_addon', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
audit = module.audit


def grams(x, y):
    return x @ x.T, y @ y.T, x @ y.T


def trace(x):
    return float(np.square(x - x.mean(0)).sum() / (len(x) - 1))


def test_conditional_residual_decomposition_and_shrinkage_counterexample():
    y = np.array([[-1.], [-1.], [1.], [1.]])
    d = np.array([[-2.], [2.], [-2.], [2.]])
    x = y + d
    r = audit(*grams(x, y), bootstrap=100, seed=12)
    a = r['residual_audit']
    assert abs(r['fractional_variance_reduction'] - .8) < 1e-12
    assert abs(a['cross_trace_B_residual']) < 1e-12
    assert abs(a['sample_identity_error']) < 1e-12
    x = x + 7
    y = .3*x
    r = audit(*grams(x, y), bootstrap=100, seed=12)
    assert abs(r['fractional_variance_reduction'] - .91) < 1e-12
    assert r['residual_audit']['cross_trace_B_residual'] > 0
    assert r['residual_audit']['raw_residual_sample_mean_norm_squared'] > 1


def test_all_zero_groups_and_degenerate_ratio_are_not_hidden():
    z = np.zeros((4, 4))
    r = audit(z, z, z, bootstrap=100, seed=12)
    assert r['zero_gradient_groups_retained'] == 4
    assert r['fractional_variance_reduction'] is None
    assert r['paired_bootstrap_percentile_interval_95_exploratory'] is None
    assert r['residual_audit']['cross_trace_B_residual'] == 0
    assert r['audit_scope']['independence_verified'] is False


def test_leverage_leave_one_out_and_direct_vector_statistics():
    x = np.array([[0., 0.], [3., 4.], [-2., 1.], [.1, -.2], [90., 5.]])
    y = np.array([[0., 0.], [1., 2.], [0., 0.], [-.3, .1], [0., 1.]])
    r = audit(*grams(x, y), bootstrap=100, seed=123)
    a = r['residual_audit']
    np.testing.assert_allclose([a['raw_A_trace'], a['raw_B_trace'], a['raw_residual_trace']], [trace(x), trace(y), trace(x-y)], rtol=1e-12)
    cross = np.sum((y-y.mean(0))*((x-y)-(x-y).mean(0)))/(len(x)-1)
    np.testing.assert_allclose(a['cross_trace_B_residual'], cross, rtol=1e-12)
    np.testing.assert_allclose(a['unbiased_residual_population_mean_norm_squared_estimate'], np.square((x-y).mean(0)).sum()-trace(x-y)/len(x), rtol=1e-12)
    assert a['most_influential_groups_for_A_sample_variance'][0]['group_index'] == 4
    for row in r['leave_one_group_out']:
        i=row['omitted_group_index']; xx=np.delete(x,i,axis=0); yy=np.delete(y,i,axis=0)
        np.testing.assert_allclose([row['A_trace'],row['B_trace']], [trace(xx), trace(yy)], atol=1e-10)
    # Whole groups are resampled together, never members of an RLOO group.
    rng=np.random.default_rng(123); crosses=[]
    for _ in range(100):
        ix=rng.integers(len(x),size=len(x)); xx=x[ix]; yy=y[ix]; dd=xx-yy
        crosses.append(np.sum((yy-yy.mean(0))*(dd-dd.mean(0)))/(len(xx)-1))
    np.testing.assert_allclose(a['cross_trace_bootstrap95_descriptive'],np.quantile(crosses,[.025,.975]),atol=1e-10)


@pytest.mark.parametrize('mutation', ['nan','inf','asymmetric','negative','cross_nonpsd','shape','one_group','complex','missing_groups'])
def test_invalid_inputs_fail(mutation):
    k=np.eye(4); l=np.eye(4); c=np.eye(4)*.5; kwargs={}
    if mutation=='nan': k[0,0]=np.nan
    elif mutation=='inf': k[0,0]=np.inf
    elif mutation=='asymmetric': k[0,1]=1
    elif mutation=='negative': k[0,0]=-1
    elif mutation=='cross_nonpsd': c*=5
    elif mutation=='shape': l=l[:3,:3]
    elif mutation=='one_group': k=k[:1,:1];l=l[:1,:1];c=c[:1,:1]
    elif mutation=='complex': k=k.astype(complex)
    else: kwargs['expected_groups']=5
    with pytest.raises(ValueError): audit(k,l,c,bootstrap=20,**kwargs)


def test_scale_and_negative_unbiased_mean_estimate():
    x=np.array([[-2.],[-1.],[1.],[2.]])
    y=np.zeros_like(x)
    original=audit(*grams(x,y),bootstrap=30)
    scaled=audit(*grams(x*1e-7,y),bootstrap=30)
    np.testing.assert_allclose(scaled['residual_audit']['raw_residual_trace'], original['residual_audit']['raw_residual_trace']*1e-14,rtol=1e-12)
    assert original['residual_audit']['unbiased_residual_population_mean_norm_squared_estimate'] < 0


def test_cli_read_only_no_torch_import_and_refuse_overwrite(tmp_path):
    p=tmp_path/'grams.npz'; dest=tmp_path/'audit.json'
    np.savez_compressed(p,order_only=np.eye(4),retained=np.eye(4),cross=np.eye(4)*.5)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    # Run as imported module and observe its actual Python module set after main.
    command=[sys.executable,'-c',
      "import importlib.util,sys; s=importlib.util.spec_from_file_location('a',sys.argv[1]); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); m.main(sys.argv[2:]); assert 'torch' not in sys.modules"]
    subprocess.run(command+[str(SCRIPT),str(p),'--out',str(dest),'--bootstrap','30','--expected-groups','4'],check=True,capture_output=True,text=True)
    result=json.loads(dest.read_text());assert result['source']['sha256']==digest
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    assert result['audit_scope']['checkpoint_rollout_provenance_verified'] is False
    process=subprocess.run(command+[str(SCRIPT),str(p),'--out',str(dest),'--bootstrap','30'],capture_output=True,text=True)
    assert process.returncode!=0 and 'FileExistsError' in process.stderr
