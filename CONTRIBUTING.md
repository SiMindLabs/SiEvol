# Contributing to SiEvol

For a replay or export bug, include the SiEvol revision, DSH version, operating system, Python and Node.js versions, and the expected and actual decision or sample. Use a small synthetic trace that reproduces the issue. Keep real conversations, credentials and exported training data private.

Run `make check` for Python changes. Run `make release-check` to verify replay and dataset reconstruction in a clean copy. For plugin changes, follow the [DSH installation checks](docs/trajectory.md#dsh-插件安装验证).

Include a regression test for changed behavior. When editing sample construction, verify that later observations stay out of model inputs and that export still requires explicit consent.
