# Maintainer checklist

Things that live in the GitHub repository settings or outside the code, so no pull request can do them. Tick them off as you go.

## Repository settings

- [ ] **Topics** (About, the gear icon): `pytorch`, `machine-learning`, `deep-learning`, `neural-networks`, `model-benchmarking`, `python`,
  `research`. Add `architecture-search` only if you implement it; it is on the [roadmap](ROADMAP.md), not built.
- [ ] **Social preview**: Settings, General, Social preview, upload `docs/assets/social-preview.png` (1280 x 640).
- [ ] **GitHub Pages**: Settings, Pages, Source: *GitHub Actions*. Then run the *Docs* workflow once. The site will be at
  `https://christopherdarien-3.github.io/SaturnCube/` (the `site_url` in `mkdocs.yml`).
- [ ] **Private vulnerability reporting**: Settings, Code security, enable it (the [security policy](https://github.com/ChristopherDarien-3/SaturnCube/blob/main/SECURITY.md) points to it).
- [ ] **Discussions**: enable them if you want a place for questions; then add a contact link to `.github/ISSUE_TEMPLATE/config.yml`.
- [ ] **Good first issues**: open three or four small, concrete issues and label them `good first issue` (for example: run the tests on Windows and
  report; add a tutorial for one model family; add a Sentinel profile for one skipped family).
- [ ] Remove the stray build folder from the repository if it is tracked: `git rm -r --cached saturncube.egg-info` (it is already in `.gitignore`).

## Before the first PyPI release

- [ ] Read the logs of the *Platforms (experimental)* workflow and the *CI* run on the release commit.
- [ ] Follow `RELEASING.md` (TestPyPI first, then the pending publisher on pypi.org, then a GitHub release).
- [ ] After the release exists: replace the install instructions in the README and `docs/INSTALL.md` with `pip install saturncube`, and add the PyPI
  badge. Do not add the badge earlier: it would show "not found".
- [ ] Replace the author name in `CITATION.cff` with your real name if you want it cited that way (it currently uses your GitHub handle).

## What this checklist does not cover

Writing articles, finding first users and announcing the project. Those are best done once the install works from PyPI and a few people have tried
the tutorials; show real code, the [benchmarks](BENCHMARKS.md) including the unfavourable results, and the limits.
