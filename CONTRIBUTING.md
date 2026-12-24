# Contributing to SiEvol

For a replay or export bug, include the SiEvol revision, DSH version, operating system, Python and Node.js versions, and the expected and actual decision or sample. Use a small synthetic trace that reproduces the issue. Keep real conversations, credentials and exported training data private.

Run `make check` for Python changes. Run `make release-check` to verify replay and dataset reconstruction in a clean copy. For DSH plugin changes, follow the [DSH installation checks](docs/trajectory.md#dsh-插件安装验证).

Include a regression test for changed behavior. When editing sample construction, verify that later observations stay out of model inputs and that export still requires explicit consent.

## Codex marketplace

The [marketplace](.agents/plugins/marketplace.json) installs only `plugins/codex/bundle`. Its `review.pyz` contains Python source and the license. After editing `plugins/codex/review.py`, the shared modules in `plugins/dsh/modules.txt`, `sievol/codex.py` or the license, regenerate the archive and include it with the source changes.

```sh
python3 plugins/codex/pack.py --refresh
python3 -m unittest discover -s tests -p test_codex_plugin.py
```

For an installation check, set `CODEX_HOME` to an empty temporary directory, run `codex plugin marketplace add .` from the repository root, then run `codex plugin add sievol@simindlabs` and `codex plugin list -m simindlabs`. Keep the temporary configuration separate from your personal Codex settings.

## Desktop directory submission

Run `python3 plugins/codex/pack.py --submission` to create a skills-only review ZIP in `local/directory/`. This command never uploads files. The ZIP contains the same public Python sources as the Git marketplace bundle, expanded for inspection. The skill calls the local interpreter and returns its report to the host conversation. See the [privacy policy](docs/codex-privacy.md).

Before submitting, verify the published privacy link and publisher identity. Test a clean desktop installation with a synthetic rollout, an ambiguous thread and an invalid file. Check that help works without a session, reports omit raw content, and requests to approve or export samples produce no files. Follow the [desktop submission instructions](https://developers.openai.com/plugins/deploy/desktop-only) and [directory review process](https://developers.openai.com/plugins/deploy/submission).
