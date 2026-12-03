# Local website preview

From the repository root, create a separate environment:

```bash
DOCENV=$(mktemp -d)
python3.11 -m venv "$DOCENV/venv"
"$DOCENV/venv/bin/python" -m pip install -r environments/website_requirements.txt
"$DOCENV/venv/bin/zensical" build --clean --strict
python3.11 tools/check_release.py --site
"$DOCENV/venv/bin/zensical" serve --dev-addr 127.0.0.1:8001
```

Open the printed local URL. Stop with Ctrl+C. Keep generated `site/` and caches out of Git. Only `website/` is the documentation source. Deploy only reviewed commits using the opt-in Pages workflow. The configured URL is https://jvschepe.github.io/BrainPATHS/.
