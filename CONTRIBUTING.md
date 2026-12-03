# Contributing to BrainPATHS

BrainPATHS is research software. This release candidate is not yet approved
for redistribution; the final license and contribution terms are pending.
After publication, please use the public repository's issue tracker and pull
requests for software feedback. Contact the maintainers privately about
potential security or privacy issues rather than posting sensitive details.

## Report an issue

Include the version or commit, operating system, Python/dependency versions,
command, expected and actual behaviour, and a minimal **synthetic** reproducer.
Do not attach MEG/EEG data, clinical metadata, participant identifiers, trained
models, credentials, private paths or unpublished research outputs. Sanitise
logs before sharing them.

## Work on a change

Use an isolated Python 3.11 environment and install `.[test]` for CPU tests.
Read the [installation guide](docs/INSTALLATION.md) and
[validation overview](website/validation/index.md). Keep changes focused;
separate algorithm changes from refactoring and document scientific assumptions.
Add regression tests based on independent, small synthetic examples. Preserve
trial boundaries, time units and state-numbering conventions. Document any
changes to numerical results or defaults.

```bash
python -m pip install '.[test]'
python -m pytest -q
python tools/check_release.py
python -m unittest discover -s tools/tests -v
```

The public candidate tests reusable functionality only. The full private historical suites are separate. Document source changes transparently.

## Documentation

Edit `website/` for the public site, `README.md` for the entry point, and
`docs/` for technical records. Keep examples synthetic and label illustrative
figures. Use relative links; do not include private manuscript results. Build
locally with a separate documentation environment:

```bash
python tools/check_website.py
zensical build --clean --strict
python tools/check_release.py --site
```

Keep generated site files and caches out of Git. The project is undergoing
methodological validation; passing software tests does not establish a general
statistical or clinical claim.
