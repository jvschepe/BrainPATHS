"""Structural release checker tests; no research datasets or GitHub credentials."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('release_check', Path(__file__).resolve().parents[1]/'check_release.py')
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)


class ReleaseChecks(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write(self, name, content):
        p = self.root/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding='utf-8')
        return p

    def test_inventory_match_and_tamper(self):
        p = self.write('ref/code.py', 'x = 1\n')
        self.write('manifest.json', json.dumps({'code.py': hashlib.sha256(p.read_bytes()).hexdigest()}))
        self.assertEqual(rc.inventory(self.root, 'manifest.json', 'ref'), 1)
        p.write_text('x = 2\n')
        with self.assertRaisesRegex(ValueError, 'Changed file'):
            rc.inventory(self.root, 'manifest.json', 'ref')
        p.unlink()
        with self.assertRaisesRegex(ValueError, 'Missing file'):
            rc.inventory(self.root, 'manifest.json', 'ref')

    def test_text_inventory(self):
        p = self.write('ref/source.py', 'pass\n')
        self.write('manifest.txt', hashlib.sha256(p.read_bytes()).hexdigest() + '  source.py\n')
        self.assertEqual(rc.inventory(self.root, 'manifest.txt', 'ref'), 1)

    def test_path_escape(self):
        self.write('ref/code.py', 'pass\n')
        self.write('manifest.json', json.dumps({'../manifest.json': '0'*64}))
        with self.assertRaisesRegex(ValueError, 'Unsafe path'):
            rc.inventory(self.root, 'manifest.json', 'ref')

    def test_symlink(self):
        p = self.write('ref/original.py', 'pass\n')
        (p.parent/'alias.py').symlink_to(p)
        self.write('manifest.json', json.dumps({'alias.py': hashlib.sha256(p.read_bytes()).hexdigest()}))
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            rc.inventory(self.root, 'manifest.json', 'ref')

    def make_site(self):
        self.write('website/index.md', '# Home')
        self.write('website/methods/index.md', '# Methods')
        self.write('website/assets/figure.svg', '<svg/>')
        self.write('site/index.html', '<a href="methods/index.html">Methods</a>')
        self.write('site/methods/index.html', '<img src="../assets/figure.svg"><a href="https://example.org">External</a>')
        self.write('site/assets/figure.svg', '<svg/>')
        return {'use_directory_urls': False}

    def test_site_valid(self):
        rc.check_site(self.root, self.make_site())

    def test_site_broken_link(self):
        cfg = self.make_site()
        self.write('site/index.html', '<a href="absent.html">Missing</a>')
        with self.assertRaisesRegex(ValueError, 'Broken local link'):
            rc.check_site(self.root, cfg)

    def test_site_root_relative_link(self):
        cfg = self.make_site()
        self.write('site/index.html', '<a href="/methods/index.html">Wrong subpath</a>')
        with self.assertRaisesRegex(ValueError, 'Root-relative'):
            rc.check_site(self.root, cfg)

    def test_site_404_root_relative_at_domain_root(self):
        cfg = self.make_site()
        self.write('site/404.html', '<img src="/assets/figure.svg"><a href="/">Home</a>')
        rc.check_site(self.root, cfg)

    def test_site_404_root_relative_at_project_prefix(self):
        cfg = self.make_site()
        cfg['site_url'] = 'https://example.org/BrainPATHS/'
        self.write('site/404.html', '<img src="/BrainPATHS/assets/figure.svg"><a href="/BrainPATHS/">Home</a>')
        rc.check_site(self.root, cfg)

    def test_site_404_rejects_wrong_prefix(self):
        cfg = self.make_site()
        cfg['site_url'] = 'https://example.org/BrainPATHS/'
        self.write('site/404.html', '<img src="/assets/figure.svg">')
        with self.assertRaisesRegex(ValueError, 'outside configured site prefix'):
            rc.check_site(self.root, cfg)

    def test_site_404_rejects_missing_asset(self):
        cfg = self.make_site()
        self.write('site/404.html', '<img src="/assets/missing.svg">')
        with self.assertRaisesRegex(ValueError, 'Broken local link'):
            rc.check_site(self.root, cfg)

    def test_site_404_rejects_path_escape(self):
        cfg = self.make_site()
        self.write('outside.html', 'outside site')
        self.write('site/404.html', '<a href="/%2e%2e/outside.html">Outside</a>')
        with self.assertRaisesRegex(ValueError, 'Broken local link'):
            rc.check_site(self.root, cfg)

    def test_site_private_subtree(self):
        cfg = self.make_site()
        self.write('site/docs/internal.txt', 'Not for publication')
        with self.assertRaisesRegex(ValueError, 'Unexpected built site subtree'):
            rc.check_site(self.root, cfg)

    def test_wheel_content_and_tamper(self):
        self.write('pyproject.toml', '[project]\nversion="0.1.0"\n')
        source = self.write('src/brainpaths/__init__.py', 'pass\n')
        wheel = self.root/'candidate.whl'
        def make(extra=False):
            with zipfile.ZipFile(wheel, 'w') as z:
                z.write(source, 'brainpaths/__init__.py')
                z.writestr('brainpaths-0.1.0.dist-info/METADATA', 'test')
                z.writestr('brainpaths-0.1.0.dist-info/entry_points.txt', 'test')
                if extra: z.writestr('private.csv', 'fixture')
        make()
        rc.check_distribution(self.root, wheel, 'wheel')
        source.write_text('x=2\n')
        with self.assertRaisesRegex(ValueError, 'module differs'):
            rc.check_distribution(self.root, wheel, 'wheel')
        make(extra=True)
        with self.assertRaisesRegex(ValueError, 'Unexpected wheel member'):
            rc.check_distribution(self.root, wheel, 'wheel')

    def test_metadata_gate(self):
        with self.assertRaisesRegex(ValueError, 'Missing release metadata'):
            rc.check_metadata(self.root)
        self.write('LICENSE', 'test fixture only')
        self.write('CITATION.cff', 'test fixture only')
        self.write('pyproject.toml', '[project]\nversion="0.1.0.dev0"\n')
        with self.assertRaisesRegex(ValueError, 'Final release version'):
            rc.check_metadata(self.root)
        self.write('pyproject.toml', '[project]\nversion="0.1.0"\n')
        self.write('environments/website_requirements.txt', 'zensical\n')
        with self.assertRaisesRegex(ValueError, 'Pin the tested'):
            rc.check_metadata(self.root)
        self.write('environments/website_requirements.txt', 'zensical==1.2.3\n')
        rc.check_metadata(self.root)


if __name__ == '__main__':
    unittest.main()
