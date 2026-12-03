"""Check curated documentation source; does not build Zensical or scan private data."""
from pathlib import Path
import re
import sys
import tomllib
from urllib.parse import urlsplit, unquote
from xml.etree import ElementTree

ROOT=Path(__file__).resolve().parents[1]

def check():
    cfg=tomllib.loads((ROOT/'zensical.toml').read_text(encoding='utf-8'))['project']
    site=(ROOT/cfg['docs_dir']).resolve()
    if site != ROOT/'website': raise ValueError('Only website/ may be published')
    pages=set(site.rglob('*.md'))
    nav=set()
    def walk(v):
        if isinstance(v,list):
            for i in v: walk(i)
        elif isinstance(v,dict):
            for i in v.values(): walk(i)
        elif isinstance(v,str): nav.add((site/v).resolve())
        else: raise ValueError('Unexpected nav entry')
    walk(cfg['nav'])
    if pages != nav: raise ValueError(f'Navigation mismatch: {pages ^ nav}')
    links=0
    for p in pages | {ROOT/'README.md'}:
        text=p.read_text(encoding='utf-8')
        text=re.sub(r'```.*?```','',text,flags=re.S)
        for dest in re.findall(r'\]\(([^)]+)\)',text):
            url=urlsplit(dest)
            if url.scheme or url.netloc or not url.path: continue
            target=(p.parent/unquote(url.path)).resolve()
            boundary=ROOT if p==ROOT/'README.md' else site
            if not target.is_relative_to(boundary) or not target.exists():
                raise ValueError(f'{p.relative_to(ROOT)}: invalid link {dest}')
            links+=1
    figures=list(site.rglob('*.svg'))
    for p in figures: ElementTree.parse(p)
    for name in cfg.get('extra_css',[])+[cfg['theme']['logo'],cfg['theme']['favicon']]:
        if not (site/name).is_file(): raise ValueError(f'Missing configured asset: {name}')
    print(f'PASS: {len(pages)} pages, {links} relative Markdown links, {len(figures)} SVGs; navigation complete')
    print('Source checks only; run zensical build --clean --strict separately.')

if __name__=='__main__':
    try: check()
    except (OSError,ValueError,KeyError) as e: sys.exit(str(e))
