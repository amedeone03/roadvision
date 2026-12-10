# Release checklist — RoadVision v2.0.0

## Current state

- [x] Tag `v2.0.0` exists on GitHub (do **not** move, delete, or recreate it)
- [ ] GitHub **Release** object published with notes/assets (verify on the Releases page)
- [ ] Portfolio media PR (`docs/portfolio-media`) reviewed and merged if you want screenshots on `main`

## Verification before publishing notes/media

- [ ] `python -m pytest tests -q`
- [ ] `cd frontend && npm test && npm run typecheck && npm run build`
- [ ] `docker compose config`
- [ ] README image/link paths resolve (`assets/portfolio/…`)
- [ ] No `.env`, keys, plaintext passwords, or private videos staged
- [ ] Azure VM **deallocated**

## Publish GitHub Release for the existing tag

Suggested title: `RoadVision v2.0.0 — Web app, security, Docker, and Azure verification`  
Notes file: [GITHUB_RELEASE_v2.0.0.md](GITHUB_RELEASE_v2.0.0.md)

```bash
# Only after approval — attaches a Release to the EXISTING tag
gh release create v2.0.0 \
  --title "RoadVision v2.0.0 — Web app, security, Docker, and Azure verification" \
  --notes-file docs/GITHUB_RELEASE_v2.0.0.md \
  assets/portfolio/demo-walkthrough.mp4
```

If GitHub already has a Release for `v2.0.0`, **do not overwrite blindly** — edit notes in the UI or `gh release edit v2.0.0`.

Never run `git tag -f v2.0.0` or delete the tag.

## Optional Release assets

- `assets/portfolio/demo-walkthrough.mp4`
- Selected PNGs from `assets/portfolio/`
- Do not attach `.env`, SSH keys, or evaluation raw video

## Repository settings (manual in GitHub UI)

- About description: see [PORTFOLIO.md](PORTFOLIO.md)
- Topics: `computer-vision`, `yolo`, `fastapi`, `react`, `docker`, `mlops`, `azure`, `typescript`, `pytorch`, `portfolio`
- Homepage URL: repository README or docs site if you add one
- Pin the repository on your profile if desired

## Post-publish

- [ ] Confirm Actions badge green on `main`
- [ ] Confirm `v1.0.0` still listed
- [ ] Update CV/LinkedIn links
- [ ] Keep Azure deallocated
