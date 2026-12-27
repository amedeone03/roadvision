# Demo and screenshot guide

## Public demo

The public demo is the app's own results page, opened on one saved analysis. It is a set of static files: no sign-in, no uploads, no API and no server to pay for. The page says that the results are saved, and links to the code, the measured accuracy and the limitations.

Try it on your machine:

```bash
cd frontend
npm ci
npm run build:demo && npm run preview:demo
```

### Publish it

Nothing is published by merging. The [Publish demo](../.github/workflows/demo.yml) workflow runs only when someone starts it.

1. Once: in the repository settings, under **Pages**, set **Source** to **GitHub Actions**.
2. In the **Actions** tab, open **Publish demo** and choose **Run workflow** on `main`.

The site appears at <https://amedeone03.github.io/roadvision/>. To take it down, use **Unpublish site** in the same Pages settings.

### Footage

| | |
|---|---|
| Source | [2020-04-16 원주시 도로주행.webm](https://commons.wikimedia.org/wiki/File:2020-04-16_%EC%9B%90%EC%A3%BC%EC%8B%9C_%EB%8F%84%EB%A1%9C%EC%A3%BC%ED%96%89.webm), a drive through Wonju, South Korea, by Choi Kwang-mo |
| License | CC0 1.0: reuse and changes are allowed, and credit is not required. The demo gives it anyway |
| Used | Frames 241 to 840, 25 seconds at 1920×1080 |
| Changed | Number plates and a phone number reflected in the windshield are blurred, using the hand-made regions in [`demo/blur_regions.json`](../demo/blur_regions.json) |

The recording is a time-lapse. Its on-screen clock runs about 5.7 times faster than real time, so vehicles also grow faster in the image than they would in a normal recording. The 25 seconds were chosen because they contain approach-evidence episodes. They illustrate the output and say nothing about accuracy.

### Rebuild the saved results

Download the original file from the source page, then run this from the repository root:

```bash
python scripts/build_demo.py path/to/2020-04-16_wonju.webm --device cpu
```

It cuts and blurs the clip, runs the default pipeline, and rewrites [`demo/results/`](../demo/results/). The published results were made on an Apple M4 GPU (`--device mps`). The number of episodes is sensitive to small changes in the picture: earlier versions of the same clip, differing only in blur and compression, gave four or five. Check every close vehicle for readable plates again if you change the clip, the frames or the regions.

## Checked-in portfolio media

Captured on 2026-12-27 from the web app and stored under [`assets/portfolio/`](../assets/portfolio/):

| Asset | Role |
|---|---|
| `01-login.png` … `06-downloads.png` | UI stills |
| `demo-walkthrough.mp4`, `.gif` | 43 s real browser walkthrough. The GIF plays in the README |
| `architecture-overview.svg` | Architecture graphic for README |

### How the walkthrough was captured

1. The API, worker and interface ran locally [without Docker](DEVELOPMENT.md#run-the-web-app-without-docker), with empty storage and a throwaway `demo` account, deleted afterwards. The password field shows dots only.
2. Chrome was driven by a script, which added the captions and the mouse pointer. Everything else is the real app.
3. The clip is the [public demo’s](#footage), a time-lapse. A caption says so while it plays. The run gave the same counts as the saved demo results: 1,430 observations and 4 episodes.
4. The wait for processing is sped up about 5.8 times and labeled in the video. It ran on an Apple M4 GPU.

Earlier media showed a highway video found online whose license is unknown. It was replaced, and `assets/demo.gif` and `assets/limitations.png` were removed for the same reason. Older versions remain in the Git history.

### Privacy checklist used

- [x] No real passwords. The walkthrough shows a throwaway password as dots
- [x] No session cookie values in screenshots/docs
- [x] No SSH keys, subscription IDs, or Azure portal blades
- [x] No `.env` contents
- [x] Disclaimer visible in UI frames
- [x] No readable number plates in the walkthrough or the stills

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
