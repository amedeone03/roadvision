# Demo and screenshot guide

Use this checklist to produce portfolio-safe demo media for RoadVision v2. Do **not** invent screenshots or claim features that are not in the UI.

Existing checked-in media:

| File | Use |
|---|---|
| `assets/demo.gif` | Short CLI/annotated-output loop (already in README) |
| `assets/architecture.svg` | Static architecture graphic |
| `assets/limitations.png` | Lane `UNKNOWN` limitation example |

Web UI stills and a screen recording are **not** committed yet. Capture them locally, then place sanitized files under `assets/` (or GitHub release assets) before publishing v2.0.0 if you want them in the README.

## Privacy and redaction

Never include:

- Passwords, session cookies, CSRF tokens, or `.env` contents
- SSH private keys or Azure credentials
- Subscription IDs, tenant IDs, or billing account numbers
- Real full names, faces you are not allowed to publish, license plates, or home addresses
- Private evaluation videos or held-out dataset frames
- Absolute machine paths that reveal a personal username (prefer `~/roadvision` or redact)

Prefer a short clip you own or a clearly synthetic/demo dashcam segment. Blur plates and faces if needed before recording the UI.

## Screens to capture (still images)

Capture at ~1440×900 or 1920×1080. Use the Docker UI at `http://127.0.0.1:8080` after `docker compose up`.

| # | Screen | Notes |
|---|---|---|
| 1 | Login | Administrator sign-in card; empty password field; no filled secrets |
| 2 | Upload / dashboard | Authenticated home with Upload + Processing cards |
| 3 | Processing | Badge showing Queued or Running; spinner visible; job id OK |
| 4 | Annotated playback | Results with HTML5 video prominent; avoid sensitive scene content |
| 5 | Summary + downloads | Metric cards and the four download links |

Suggested filenames if you add them later:

```text
assets/demo-login.png
assets/demo-upload.png
assets/demo-processing.png
assets/demo-playback.png
assets/demo-results.png
```

Update the README Demo section to reference the new files only after they exist in Git.

## 60–90 second recording structure

Record the browser window only (no desktop notifications).

1. **0–10 s** — Title card or README one-liner: “RoadVision — experimental dashcam analysis (portfolio demo).”
2. **10–20 s** — Login screen → sign in (type password out of frame or use OS password manager autofill hidden).
3. **20–35 s** — Select a short MP4 → Upload and Analyze.
4. **35–55 s** — Processing badge transitions; briefly show worker logs in a second pane *optional* and sanitized.
5. **55–80 s** — Completed results: play annotated video, scrub/seek once, show episode count, click one download.
6. **80–90 s** — Closing disclaimer: image-space evidence only; not a collision warning system.

Export as MP4 (H.264) under ~25 MB for GitHub README/release attachment friendliness, or host externally and link from the README.

## Recommended GitHub placement

| Asset type | Placement |
|---|---|
| Still PNGs / short GIF | `assets/` in the repository |
| Longer MP4 demo | GitHub Release `v2.0.0` asset, or compressed GIF in `assets/` |
| Architecture | Keep Mermaid in docs + optional `assets/architecture.svg` |

## Local recording commands (examples)

```bash
# Start the private stack
docker compose up --build

# Optional: prepare a short owned clip (replace with your file)
ffprobe -hide_banner your_demo_clip.mp4
```

Use QuickTime, OBS, or `asciinema` only for terminal portions. Prefer OBS browser-window capture for the UI demo.

## Checklist before publishing media

- [ ] No secrets visible in the frame or video description
- [ ] No Azure portal subscription blades
- [ ] Disclaimer spoken or on-screen once
- [ ] Filenames and README links match
- [ ] Media rights are clear for a public GitHub repo
