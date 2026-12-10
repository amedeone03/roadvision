# Release checklist — RoadVision v2.0.0

Do **not** create the Git tag or GitHub release until this list is reviewed and approved.

## Pre-release verification

- [ ] Branch `docs/portfolio-release-v2` reviewed and merged to `main` via PR
- [ ] `python -m pytest tests -q` passes
- [ ] `cd frontend && npm test && npm run typecheck && npm run build` passes
- [ ] `docker compose config` validates
- [ ] `docker compose -f docker-compose.yml -f docker-compose.azure.yml config` validates
- [ ] No `.env`, private keys, plaintext passwords, or private videos staged
- [ ] README links resolve; Demo section only references media that exist in Git (or release assets)
- [ ] Evaluation wording still separates proxy metrics from verified accuracy
- [ ] Azure VM left **deallocated** unless a live demo is intentionally scheduled

## Draft tag / release

Suggested tag: `v2.0.0`  
Suggested title: `RoadVision v2.0.0 — Web application, security, and Azure deployment`

Use the body in [CHANGELOG_v2.0.0.md](CHANGELOG_v2.0.0.md).

Commands (run only after explicit approval):

```bash
git checkout main
git pull
git tag -a v2.0.0 -m "RoadVision v2.0.0"
git push origin v2.0.0
gh release create v2.0.0 --title "RoadVision v2.0.0 — Web application, security, and Azure deployment" --notes-file docs/CHANGELOG_v2.0.0.md
```

## Optional release assets

- Sanitized demo MP4 or additional PNGs from [DEMO.md](DEMO.md)
- Do not attach `.env`, SSH keys, or evaluation raw video

## Post-release

- [ ] Confirm GitHub Actions badge is green on `main`
- [ ] Confirm `v1.0.0` remains available for history
- [ ] Update LinkedIn/CV links to README + [PORTFOLIO.md](PORTFOLIO.md)
- [ ] Keep Azure resources deallocated; delete RG only if permanently retiring the demo
