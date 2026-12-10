# Demo and screenshot guide

## Checked-in portfolio media (v2 presentation)

Generated on the local Docker stack and stored under [`assets/portfolio/`](../assets/portfolio/):

| Asset | Role |
|---|---|
| `01-login.png` … `06-downloads.png` | UI stills |
| `demo-walkthrough.mp4` | ~30s real browser walkthrough |
| `architecture-overview.svg` | Architecture graphic for README |

Older assets kept as-is: `assets/demo.gif`, `assets/architecture.svg`, `assets/limitations.png`.

### How the walkthrough was captured

1. Local Compose UI on `http://127.0.0.1:18080` (port chosen to avoid unrelated local services on `8080`).
2. Login screen recorded with **empty** credential fields.
3. Authenticated steps used a **short-lived signed session cookie** minted inside the API container — the administrator password was **not** typed, displayed, or saved into media.
4. Upload used the local smoke clip `.smoke/short.mp4` (~3 s, 1080p).
5. Closing card summarizes the architecture/stack (no Azure portal, no secrets).

### Privacy checklist used

- [x] No passwords or filled password fields
- [x] No session cookie values in screenshots/docs
- [x] No SSH keys, subscription IDs, or Azure portal blades
- [x] No `.env` contents
- [x] Disclaimer visible in UI frames

## Optional longer 60–90s recording (manual)

If you want a fuller voiceover demo for LinkedIn/YouTube:

1. **0–10 s** — Title + one-line pitch from `docs/PORTFOLIO.md`
2. **10–20 s** — Login UI (do not show password; cut after username or use OS password manager off-screen)
3. **20–35 s** — Select MP4 → Upload and Analyze
4. **35–55 s** — Processing badge / optional sanitized worker logs
5. **55–80 s** — Play/seek annotated video, show summary + downloads
6. **80–90 s** — Architecture slide + evaluation disclaimer

Prefer OBS or QuickTime browser-window capture. Keep the export under ~25 MB if attaching to GitHub Releases; otherwise host externally and link from the README.

## Recommended GitHub placement

| Asset | Placement |
|---|---|
| PNGs + short MP4 + SVG | `assets/portfolio/` in git |
| Longer MP4 | GitHub Release asset for `v2.0.0` (optional) |
