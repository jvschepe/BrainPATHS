# Contributing to BrainPATHS

Contributions to BrainPATHS are welcome, including bug reports, methodological suggestions, documentation improvements and new scientific applications.

BrainPATHS is developed at Vrije Universiteit Brussel (VUB) as a research software framework for investigating the temporal organisation of brain activity.

## Reporting issues

Please use [GitHub Issues](https://github.com/jvschepe/BrainPATHS/issues) to report bugs or suggest improvements. Where possible, include:

- A description of the issue.
- The BrainPATHS and Python versions used.
- A minimal reproducible example using synthetic data.
- The expected and observed behaviour.

Please do not upload confidential research data or participant-level information.

## Contributing code

For substantial changes, particularly those affecting scientific methodology, please open an issue before submitting a pull request.

Contributions should:

- Include appropriate tests.
- Document changes to scientific assumptions or numerical behaviour.
- Preserve reproducibility wherever possible.
- Update the relevant documentation.

To install the development dependencies and run the test suite from the repository root:

```bash
python -m pip install '.[test]'
python -m pytest -q
```

## Contributing documentation

The [scientific website](https://jvschepe.github.io/BrainPATHS/) is maintained in the `website/` directory. Contributions to tutorials, methodological explanations and scientific illustrations are particularly welcome.

Please edit the documentation source files rather than the generated HTML.

## Scientific collaborations

We welcome discussions about new methodological developments and applications of BrainPATHS in neuroscience.

For scientific collaborations, please contact the project maintainer, [Jeroen Van Schependom](https://jeroenvanschependom.be), at Vrije Universiteit Brussel.

## License

BrainPATHS is distributed under the Apache License 2.0. Contributions must be compatible with this license.
