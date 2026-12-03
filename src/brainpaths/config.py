"""Read and validate the MS reference contract; not a production runner."""
from pathlib import Path
import hashlib
import json
import re
import yaml


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key, value in node.value:
        k = loader.construct_object(key)
        if k in result:
            raise ValueError(f'Duplicate configuration key: {k}')
        result[k] = loader.construct_object(value)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_reference(path):
    """Check schema and internal consistency, not scientific correctness."""
    c = yaml.load(Path(path).read_text(), Loader=UniqueLoader)
    def need(ok, message):
        if not ok: raise ValueError(message)
    need(c['schema_version']==1,'Unsupported reference schema')
    need(re.fullmatch('[0-9a-f]{64}',c['parent']['manifest_sha256']) is not None,'Invalid manifest hash')
    cohort=c['cohort']; hmm=c['hmm']; a=c['analysis']; w=c['windows']
    need(all(type(v) is int and v>0 for v in hmm['runs'].values()),'Invalid state count')
    need(hmm['reference_run'] in hmm['runs'],'Missing reference HMM')
    need(cohort['participants']==sum(cohort[g]['participants'] for g in ('HC','MS')),'Participant count mismatch')
    need(cohort['common_trials']==sum(cohort[g]['trials'] for g in ('HC','MS')),'Trial count mismatch')
    fs=hmm['sampling_hz']; need(type(fs) is int and fs>0,'Invalid sampling frequency')
    for name in ('post','baseline'):
        lo,hi=w[name+'_ms_inclusive']; intervals=(hi-lo)*fs/1000
        need(lo<=hi and intervals.is_integer() and int(intervals)+1==w[name+'_samples'],'Window/sample mismatch')
    thresholds=a['thresholds_ms']; samples=a['threshold_samples']
    need(all(type(v) is int and v>=0 for v in thresholds) and thresholds==sorted(set(thresholds)),'Invalid thresholds')
    import math
    need(samples==[max(1,math.ceil(v*fs/1000)) for v in thresholds],'Threshold/sample mismatch')
    need(a['primary_threshold_ms'] in thresholds,'Missing primary threshold')
    need(a['bridge_removed_episodes'] is False,'Reference must not bridge episodes')
    return c


def load_manifest(config, root):
    """Verify the frozen manifest bytes and core metadata before using local results."""
    name=config['parent']['output_name']
    if Path(name).name!=name or name in ('','.','..'): raise ValueError('Unsafe parent output name')
    parent=Path(root)/name
    raw=(parent/'manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=config['parent']['manifest_sha256']:
        raise ValueError('Reference manifest SHA-256 mismatch')
    m=json.loads(raw)
    if (m['status']!=config['parent']['status'] or m['runs']!=config['hmm']['runs'] or
        m['n_participants']!=config['cohort']['participants'] or m['n_common_trials']!=config['cohort']['common_trials']):
        raise ValueError('Reference manifest content mismatch')
    return parent,m
