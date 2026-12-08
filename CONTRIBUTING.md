# Contributing to bio2zarr

## Development setup

We use [uv](https://docs.astral.sh/uv/) for dependency management.

Clone the repository and install all development dependencies:

```bash
git clone https://github.com/sgkit-dev/bio2zarr.git
cd bio2zarr
uv sync --group dev
```

## Running tests

```bash
uv run pytest
```

### BGEN exporter interoperability

With a compatible `vcztools` exporter installed in the test environment, run
the optional cross-repository BGEN suite explicitly:

```bash
uv run --no-sync python -m pytest integration -v --no-cov
```

## Linting

We use [prek](https://github.com/prek-dev/prek) for pre-commit linting,
configured in `prek.toml`. Install it as a pre-commit hook:

```bash
uv run prek install
```

Run all checks manually:

```bash
uv run --only-group=lint prek -c prek.toml run --all-files
```

If local results differ from CI, run `uv run prek cache clean`.

## Building documentation

```bash
cd docs && make
```

## Pull requests

- Create a branch from `main`
- Ensure all CI checks pass
- Add a changelog entry if appropriate
- Say in the pull request what you were doing with bio2zarr when you needed
  the change (see [AI-assisted contributions](#ai-assisted-contributions))

## AI-assisted contributions

You are welcome to use LLMs to generate code contributions. Contributions of
any kind from bio2zarr users are welcome if it helps you do your work better.
However, as a rule we discourage automated contributions based purely on code
scanning, because these create a significant maintainer overhead and are often
solving "problems" that don't really exist. Please limit such contributions to
clear bug fixes in documented workflows.

We expect contributions to come from your own use of bio2zarr, or from wanting
to get involved in the project and learn how it works. This applies to open
issues too: an open issue is not an invitation to submit a fix for it. Many
issues are notes between developers or need discussion before any code is
written, and the limiting factor is usually maintainer time for review, not
writing the code. Pull requests that pick issues from the tracker without
either motivation take more of that time than they save, however well
intentioned, and we may close them without a detailed review. If you would
like to get involved you are very welcome: start with one issue, and comment
on it in your own words to say what interests you before opening a pull
request. We will help you find a good place to start.

You must fully understand and take responsibility for everything you submit,
including any AI-generated material. Review the entire change yourself and
be ready to explain why it is needed and how you checked it. Address
feedback from reviewers.

If you use a coding agent, [AGENTS.md](AGENTS.md) has the instructions it
needs for working in this repository.
