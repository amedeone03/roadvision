# Demo and screenshot guide

## Checked-in portfolio media (v2 presentation)

Generated on the local Docker stack and stored under [`assets/portfolio/`](../assets/portfolio/):

| Asset | Role |
|---|---|
| `01-login.png` … `06-downloads.png` | UI stills |
| `demo-walkthrough.mp4`, `.gif` | 43 s real browser walkthrough of v2.1. The GIF plays in the README |
| `architecture-overview.svg` | Architecture graphic for README |

Older assets kept as-is: `assets/demo.gif`, `assets/limitations.png`.

### How the walkthrough was captured

1. A separate local Compose stack with empty storage and a throwaway `demo` account, deleted afterwards. The password field shows dots only.
2. Chrome was driven by a script, which added the captions and the mouse pointer. Everything else is the real app at v2.1.0.
3. The clip is 8 seconds of the local reference drive. Number plates were blurred before upload, so the results differ slightly from the unblurred drive.
4. The wait for processing is sped up about 5.6 times and labeled in the video. It ran in Docker on an Apple M4, on the CPU.

The stills come from the earlier v2.0 interface, which had no list of past jobs.

### Privacy checklist used

- [x] No real passwords. The walkthrough shows a throwaway password as dots
- [x] No session cookie values in screenshots/docs
- [x] No SSH keys, subscription IDs, or Azure portal blades
- [x] No `.env` contents
- [x] Disclaimer visible in UI frames
- [x] No readable number plates in the walkthrough

## Optional longer 60–90s recording (manual)

If you want a fuller voiceover demo for LinkedIn/YouTube:

1. **0–10 s** — Title + one-sentence summary from the README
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
