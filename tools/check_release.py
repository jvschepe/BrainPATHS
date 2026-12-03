#!/usr/bin/env python3
"""Read-only structural release checks, not scientific/privacy/legal approval."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile
import tomllib
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote

ROOT = Path(__file__).resolve().parents[1]
INVENTORIES = ()  # Historical inventories are retained in the private reference tree.
CACHE = {'.cache', '__pycache__', '.pytest_cache', '.ruff_cache', 'build', 'dist', '.venv', 'venv'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def contained(base, name):
    rel = Path(name)
    require(not rel.is_absolute() and '..' not in rel.parts, f'Unsafe path: {name}')
    path = base / rel
    require(path.resolve().is_relative_to(base.resolve()), f'Escaping path: {name}')
    require(not any(p.is_symlink() for p in (path, *path.parents) if p != base and p.is_relative_to(base)), f'Symlink: {name}')
    return path


def inventory(root, manifest, directory):
    base = root / directory
    p = root / manifest
    if p.suffix == '.json':
        entries = json.loads(p.read_text(encoding='utf-8'))
    else:
        rows = [line.split(maxsplit=1) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
        entries = {name: digest for digest, name in rows}
        require(len(entries) == len(rows), f'Duplicate inventory path: {manifest}')
    require(isinstance(entries, dict) and entries, f'Empty/invalid inventory: {manifest}')
    for name, digest in entries.items():
        require(isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest), f'Invalid digest: {manifest}:{name}')
        path = contained(base, name)
        require(path.is_file(), f'Missing file: {directory}/{name}')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Changed file: {directory}/{name}')
    print(f'PASS {manifest}: {len(entries)} hashes')
    return len(entries)


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args])


def check_git(root):
    require(Path(git(root, 'rev-parse', '--show-toplevel').decode().strip()).resolve() == root.resolve(), 'Not the root of its own Git repository')
    require(not git(root, 'status', '--porcelain', '--untracked-files=all'), 'Git working tree is not clean')
    tracked = {x.decode() for x in git(root, 'ls-files', '-z').split(b'\0') if x}
    required = {'pyproject.toml', 'src/brainpaths/motifs/general_cli.py', 'README.md', 'zensical.toml', 'tools/check_release.py', '.github/workflows/tests.yml', '.github/workflows/documentation.yml'}
    for manifest, directory in INVENTORIES:
        required.add(manifest)
        p = root / manifest
        entries = json.loads(p.read_text()) if p.suffix == '.json' else {line.split(maxsplit=1)[1] for line in p.read_text().splitlines() if line.strip()}
        required.update(str(Path(directory) / x) for x in entries)
    for directory in ('src', 'tests', 'motif_analysis', 'website', 'tools'):
        required.update(str(p.relative_to(root)) for p in (root/directory).rglob('*') if p.is_file() and not CACHE.intersection(p.relative_to(root).parts) and not any(part.endswith('.egg-info') for part in p.relative_to(root).parts) and p.suffix not in ('.pyc', '.nbc', '.nbi'))
    require(not any(Path(x).parts[0] in ('hmm', 'ms_vs_hc', 'configs') or '/reference/' in x for x in tracked), 'Private reference subtree tracked')
    require(required <= tracked, f'Required paths not tracked: {sorted(required - tracked)}')
    ignored = [x.decode() for x in git(root, 'ls-files', '--others', '--ignored', '--exclude-standard', '-z', '--', 'src', 'tests', 'hmm', 'motif_analysis', 'ms_vs_hc').split(b'\0') if x]
    missing = [x for x in ignored if x.endswith('.py') and not CACHE.intersection(Path(x).parts)]
    require(not missing, f'Ignored Python source paths: {missing}')
    require(not any(CACHE.intersection(Path(x).parts) or Path(x).parts[0]=='site' for x in tracked), 'Generated caches or site tracked')
    print(f'PASS clean Git checkout: {len(tracked)} tracked files')


def check_website_source(root):
    cfg = tomllib.loads((root/'zensical.toml').read_text(encoding='utf-8'))['project']
    require(cfg['docs_dir'] == 'website' and cfg['site_dir'] == 'site', 'Unexpected website source or output directory')
    allowed = {'.md', '.svg', '.css', '.html'}
    for p in (root/'website').rglob('*'):
        require(not p.is_symlink(), f'Symlink in website: {p.relative_to(root)}')
        require(not any(part.startswith('.') for part in p.relative_to(root/'website').parts), f'Hidden website path: {p.relative_to(root)}')
        if p.is_file():
            require(p.suffix.lower() in allowed, f'Unexpected website asset: {p.relative_to(root)}')
    subprocess.run([sys.executable, str(root/'tools/check_website.py')], cwd=root, check=True)
    return cfg


class Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in {'href', 'src'} and value:
                self.links.append(value)


def check_site(root, cfg):
    site = root/'site'
    require(site.is_dir() and not site.is_symlink(), 'Missing or unsafe generated site')
    require((site/'index.html').is_file(), 'Missing homepage')
    for p in (root/'website').rglob('*.md'):
        rel = p.relative_to(root/'website')
        target = rel.with_suffix('.html') if not cfg.get('use_directory_urls', True) or rel.name=='index.md' else rel.with_suffix('')/'index.html'
        require((site/target).is_file(), f'Missing built page: {target}')
    for p in (root/'website'/'assets').rglob('*'):
        if p.is_file():
            require((site/p.relative_to(root/'website')).is_file(), f'Missing built asset: {p.name}')
    n = 0
    for p in site.rglob('*'):
        require(not p.is_symlink(), f'Symlink in built site: {p.relative_to(site)}')
        rel = p.relative_to(site)
        require(rel.parts[0] not in {'docs', 'src', 'tests', 'hmm', 'ms_vs_hc', 'motif_analysis', '.git'}, f'Unexpected built site subtree: {rel}')
        if p.suffix.lower() != '.html':
            continue
        links = Links()
        links.feed(p.read_text(encoding='utf-8'))
        for href in links.links:
            url = urlsplit(href)
            if url.scheme or url.netloc or not url.path:
                continue
            # The generated 404 page is served at arbitrary missing URLs,
            # so Zensical intentionally uses root-relative links there.
            # Resolve those links against the configured deployment prefix,
            # or the domain root for a local preview without site_url.
            if url.path.startswith('/'):
                require(rel == Path('404.html'), f'Root-relative link in {rel}: {href}')
                prefix = unquote(urlsplit(cfg.get('site_url') or '').path).rstrip('/')
                path = unquote(url.path)
                require(not prefix or path == prefix or path.startswith(prefix + '/'),
                        f'404 link outside configured site prefix in {rel}: {href}')
                target = (site / path[len(prefix):].lstrip('/')).resolve()
            else:
                target = (p.parent/unquote(url.path)).resolve()
            require(target.is_relative_to(site.resolve()) and (target.is_file() or (target/'index.html').is_file()), f'Broken local link in {rel}: {href}')
            n += 1
    print(f'PASS generated site: {n} local href/src links; fragments and external URLs not checked')


def check_distribution(root, archive, kind):
    """Verify source modules byte-for-byte, and reject unexpected payload paths."""
    expected = {p.relative_to(root/'src').as_posix(): p.read_bytes()
                for p in (root/'src'/'brainpaths').rglob('*.py')}
    require(expected, 'No reusable package modules')
    seen = set()
    modules = set()
    version = tomllib.loads((root/'pyproject.toml').read_text())['project']['version']
    prefix = 'brainpaths-' + version

    def member(name, read):
        path = Path(name)
        require(not path.is_absolute() and '..' not in path.parts and name not in seen,
                f'Unsafe or duplicate archive member: {name}')
        seen.add(name)
        if kind == 'wheel':
            rel = name
            if rel in expected:
                modules.add(rel)
                require(read() == expected[rel], f'Wheel module differs: {rel}')
                return
            metadata = f'{prefix}.dist-info/'
            allowed = {'METADATA', 'WHEEL', 'RECORD', 'entry_points.txt', 'top_level.txt', 'LICENSE', 'licenses/LICENSE', 'NOTICE', 'licenses/NOTICE'}
            require(rel.startswith(metadata) and rel[len(metadata):] in allowed, f'Unexpected wheel member: {rel}')
        else:
            require(name.startswith(prefix + '/'), f'Unexpected sdist root: {name}')
            rel = name[len(prefix)+1:]
            if rel.startswith('src/') and rel[4:] in expected:
                modules.add(rel[4:])
                require(read() == expected[rel[4:]], f'Sdist module differs: {rel}')
                return
            allowed = {'MANIFEST.in', 'PKG-INFO', 'README.md', 'pyproject.toml', 'setup.cfg', 'LICENSE', 'NOTICE', 'CITATION.cff'}
            egg = 'src/brainpaths.egg-info/'
            egg_allowed = {'PKG-INFO', 'SOURCES.txt', 'dependency_links.txt', 'entry_points.txt', 'requires.txt', 'top_level.txt'}
            require(rel in allowed or (rel.startswith(egg) and rel[len(egg):] in egg_allowed), f'Unexpected sdist member: {rel}')
    if kind == 'wheel':
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                require((info.external_attr >> 16) & 0o170000 != 0o120000, f'Symlink in wheel: {info.filename}')
                if not info.is_dir(): member(info.filename, lambda: z.read(info))
            require(f'{prefix}.dist-info/METADATA' in seen and f'{prefix}.dist-info/entry_points.txt' in seen, 'Wheel missing metadata or entry points')
    else:
        with tarfile.open(archive, 'r:gz') as t:
            for info in t:
                require(info.isfile() or info.isdir(), f'Unexpected tar member type: {info.name}')
                if info.isfile(): member(info.name, lambda: t.extractfile(info).read())
            require(all(prefix+'/'+x in seen for x in ('pyproject.toml','README.md','PKG-INFO')), 'Sdist missing build metadata')
    require(modules == set(expected), f'Missing {kind} modules: {sorted(set(expected)-modules)}')
    print(f'PASS {kind}: {len(modules)} byte-identical modules; {len(seen)} allowed files')


def check_metadata(root):
    for name in ('LICENSE', 'CITATION.cff'):
        require((root/name).is_file() and (root/name).stat().st_size > 0, f'Missing release metadata: {name}')
    version = tomllib.loads((root/'pyproject.toml').read_text())['project']['version']
    require(re.fullmatch(r'\d+\.\d+\.\d+', version), 'Final release version required')
    req = [x.strip() for x in (root/'environments/website_requirements.txt').read_text().splitlines() if x.strip() and not x.lstrip().startswith('#')]
    require(len(req)==1 and re.fullmatch(r'zensical==[0-9][A-Za-z0-9.\-+]*', req[0]), 'Pin the tested Zensical version before deployment')
    print('PASS release metadata presence (not legal/citation verification)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--git', action='store_true', help='Require clean committed candidate and tracked source inventories')
    p.add_argument('--site', action='store_true', help='Check a separately built site/')
    p.add_argument('--release-metadata', action='store_true', help='Check metadata presence and final version; not approval')
    p.add_argument('--wheel', type=Path, help='Check a built wheel without extracting it')
    p.add_argument('--sdist', type=Path, help='Check a built tar.gz source distribution')
    a = p.parse_args()
    try:
        total = sum(inventory(ROOT, *i) for i in INVENTORIES)
        print('Public scope: historical source inventories remain private; not revalidated here')
        cfg = check_website_source(ROOT)
        if a.git: check_git(ROOT)
        if a.site: check_site(ROOT, cfg)
        if a.release_metadata: check_metadata(ROOT)
        if a.wheel: check_distribution(ROOT, a.wheel, 'wheel')
        if a.sdist: check_distribution(ROOT, a.sdist, 'sdist')
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, zipfile.BadZipFile, tarfile.TarError) as e:
        p.exit(1, f'FAIL: {e}\n')
    print('Structural checks passed. Run software tests and manual privacy, provenance and license review separately.')


if __name__ == '__main__':
    main()
