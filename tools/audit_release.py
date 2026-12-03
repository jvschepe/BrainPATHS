#!/usr/bin/env python3
"""Read-only first-pass audit of a Git tree. Reports paths/rule labels, never matched text.
Not a substitute for human data-governance, license and secret/history review.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

DATA_SUFFIXES={'.fif','.edf','.bdf','.set','.vhdr','.vmrk','.eeg','.nii','.gz','.mat','.h5','.hdf5','.npy','.npz','.pkl','.pickle','.joblib','.parquet','.xlsx','.xls','.csv','.tsv','.zip','.tar','.7z','.log','.pdf','.png','.jpg','.jpeg','.svg','.pt','.pth','.ckpt','.safetensors'}
CACHE_DIRS={'__pycache__','.pytest_cache','.venv','venv','.mypy_cache','.ruff_cache','node_modules'}
PATTERNS={
 'machine-specific path':re.compile(rb'/(?:datananas|home|Users)/[^\s\x22\x27]+'),
 'private-key marker':re.compile(rb'-----BEGIN (?:OPENSSH |RSA |EC |DSA )?PRIVATE KEY-----'),
 'token-like string':re.compile(rb'\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b'),
 'email-like string':re.compile(rb'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b'),
}

def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args])


def audit(root,ref='HEAD'):
    commit=git(root,'rev-parse','--verify',ref+'^{commit}').decode().strip()
    records=git(root,'ls-tree','-r','-l','-z',commit).split(b'\0');findings=[];n=0
    for record in records:
        if not record:continue
        header,rawpath=record.split(b'\t',1);mode,kind,oid,size=header.split();path=rawpath.decode('utf-8','surrogateescape');p=Path(path);flags=[];n+=1
        if mode in (b'120000',b'160000'):flags.append('symlink or submodule; review external target')
        if any(part in CACHE_DIRS for part in p.parts):flags.append('cache/environment path')
        if p.suffix.lower() in DATA_SUFFIXES:flags.append('data/archive/figure-like extension; review')
        if p.name.lower() in {'.env','id_ed25519','id_rsa','credentials.json','.netrc'}:flags.append('credential-like filename')
        if size!=b'-' and int(size)>1024**2:flags.append('blob larger than 1 MiB')
        if kind==b'blob' and int(size)<=1024**2 and mode!=b'120000' and path!='tools/audit_release.py':
            data=git(root,'cat-file','blob',oid.decode())
            if b'\0' not in data:
                for name,pattern in PATTERNS.items():
                    if pattern.search(data):flags.append(name)
            elif p.suffix.lower() not in DATA_SUFFIXES:flags.append('binary content; review')
        if flags:findings.append(dict(path=path,flags=flags))
    ignored=git(root,'ls-files','--others','--ignored','--exclude-standard','-z','--','src','tests','hmm','motif_analysis','ms_vs_hc').split(b'\0')
    ignored_py=[p.decode('utf-8','surrogateescape') for p in ignored if p.endswith(b'.py') and not any(part in CACHE_DIRS for part in Path(p.decode('utf-8','surrogateescape')).parts)]
    status=git(root,'status','--porcelain','-z')
    return dict(commit=commit,tracked_entries=n,working_tree_clean=not bool(status),findings=findings,ignored_python_files_in_worktree=ignored_py,scope='Selected committed tree and local ignored Python paths only; no full Git history, binary secret, large blob content, license or data-governance clearance. Review every flag manually.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--ref',default='HEAD');p.add_argument('--out',type=Path);a=p.parse_args();root=Path(git(Path.cwd(),'rev-parse','--show-toplevel').decode().strip())
    r=audit(root,a.ref);txt=json.dumps(r,indent=2,ensure_ascii=True)+'\n'
    if a.out:
        out=a.out.resolve()
        if out.is_relative_to(root):p.error('Keep audit report outside the repository')
        with out.open('x',encoding='utf-8') as f:f.write(txt)
    else:print(txt,end='')
    print(f"Reviewed {r['tracked_entries']} entries; {len(r['findings'])} flagged paths; {len(r['ignored_python_files_in_worktree'])} ignored Python paths. Manual review required.",file=sys.stderr)

if __name__=='__main__':main()
