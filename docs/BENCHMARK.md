# Speed benchmark

The figures on this page were measured with `yolo11n.pt` at 640 pixels, the default until 27 December 2026. The current default is slower: see the [model comparison](../evaluation/argoverse_hd.md#speed). To measure the old one, set `model` and `image_size` in a copy of the plan, or `ROADVISION_DETECTOR: nano-640` under `environment` for worker jobs.

One command measures the pipeline and the web worker several times and saves a raw JSON file. The report is generated from that file alone. This measures speed, not detection accuracy.

## Results on 24 December 2026

Measured on an Apple M4 with 16 GiB, on battery power, at commit `1099256`. All 25 runs succeeded. Figures are medians of five runs, with the lowest and highest in brackets. The [full report](benchmarks/2026-12-24-apple-m4.md) is generated from the [raw JSON](benchmarks/2026-12-24-apple-m4.json).

| Setup | Video | Startup, s | Steady rate, FPS | Pipeline rate, FPS |
|---|---|---:|---:|---:|
| PyTorch on the GPU (`mps`) | Public clip, 600 frames | 2.69 (2.59–2.89) | 33.48 (32.91–34.85) | 31.01 (30.58–32.30) |
| PyTorch on the CPU | Public clip, 600 frames | 1.93 (1.80–2.29) | 28.92 (26.51–29.18) | 27.16 (24.67–27.22) |
| PyTorch on the GPU (`mps`) | Reference drive, 1,728 frames | 2.18 (2.05–2.87) | 38.23 (37.31–39.16) | 36.93 (36.48–38.31) |
| ONNX Runtime with Core ML | Reference drive, 1,728 frames | 2.67 (2.63–2.99) | 48.14 (46.25–49.32) | 45.72 (43.66–46.75) |

- **Core ML compared with PyTorch on the GPU:** 1.26 times the steady rate and 1.24 times the pipeline rate, with no overlap between the ranges. The earlier single pair of runs gave 1.157 times the pipeline rate (42.99 against 37.15 FPS). The two backends still do not produce the same result: 2,668 observations against 2,656 on this drive.
- **Worker job on the public clip:** 25.87 s (25.11–26.57) from queued to completed. Analysis took 20.30 s and H.264 packaging 4.87 s. The idle worker’s polling added 0.18 to 1.80 s.
- **Largest stages on the public clip with `mps`:** inference and tracking 14.24 ms per frame, lane detection 8.74 ms, writing the first video 5.34 ms, of 29.87 ms in total.
- **Repeatability:** within each setup, all five runs wrote identical observations and events.

Eight of the 25 runs started with less than 85% idle CPU. Four of those were `mps` on the public clip and one was on the reference drive. Docker Desktop was open, with idle RoadVision and CVAT containers. Treat these as figures for a laptop in normal use, not for an isolated machine.

These figures do not apply to Azure. The documented [Azure run](AZURE_PERFORMANCE.md) is still a single run on another video.

## Faster web jobs, 25 December 2026

Two changes make a web job finish sooner without changing its data: the pipeline no longer draws a lane overlay that it discarded, and the worker encodes the annotated video once, with a faster x264 preset, instead of twice. The versions took turns, five runs each, on the public clip. Figures are medians, with the lowest and highest run in brackets.

| Queued to completed, s | Before | One encode, no overlay | Also `veryfast` (current) | Gain |
|---|---:|---:|---:|---:|
| Mac, `mps` | 23.88 (23.13–24.71) | 19.85 (18.96–20.63) | 19.14 (18.20–19.76) | 1.25 times |
| Linux container, CPU | 82.18 (81.84–83.77) | 74.18 (73.25–74.70) | 63.67 (62.02–64.53) | 1.29 times |

- **Same data:** on each machine, every version wrote identical `observations.csv` and `events.csv` files.
- **Clear gains:** before and current do not overlap on either machine. In the container, the preset alone is also a clear gain. On the Mac its total times overlap those of the previous step, although analysis alone does not (17.70–18.07 s against 18.71–18.78 s).
- **Overlay alone:** the steady rate on `mps` rose from 35.82 (35.28–35.99) to 37.29 (37.15–37.42) FPS, 1.04 times. In a whole web job this step is too small to separate from the spread.
- **Threads:** limiting PyTorch to one thread to fit the 1.5 CPU quota made no clear difference, so the Compose files are unchanged.
- **Cost:** `annotated.mp4` is now H.264 instead of mp4v, so the download is more compressed. On this clip its SSIM against a lossless encode is 0.988, against 0.991 before, and it takes 19 MB instead of 54 MB. `playback.mp4` stays at 0.988 SSIM, with a PSNR of 40.9 dB against 41.3 dB. The command line still writes mp4v by default.

The container had the worker limits of `docker-compose.azure.yml`: a 1.5 CPU quota on two CPUs, and 2500 MB. It ran on an Apple M4, so it shows the effect of the limits and not the speed of the Azure VM, which was not measured. The Mac was on battery throughout. Raw data: [Mac report](benchmarks/2026-12-25-web-job-mac.md) and [JSON](benchmarks/2026-12-25-web-job-mac.json), [container report](benchmarks/2026-12-25-web-job-linux.md) and [JSON](benchmarks/2026-12-25-web-job-linux.json).

## Run it

The benchmark needs FFmpeg, the project’s Python environment and `yolo11s.pt` and `yolo11n.pt` in the repository root.

1. Download the source video, [2020-04-16 원주시 도로주행.webm](https://commons.wikimedia.org/wiki/File:2020-04-16_%EC%9B%90%EC%A3%BC%EC%8B%9C_%EB%8F%84%EB%A1%9C%EC%A3%BC%ED%96%89.webm) by Choi Kwang-mo, CC0 1.0. It is not committed, because plates and people are visible.
2. Cut the public clip. The command checks the source checksum, then encodes source frames 901–1500 as H.264, 1920×1080 at 24 FPS.

   ```bash
   python scripts/benchmark_pipeline.py clip --source path/to/video.webm
   ```

3. Close other programs, then measure.

   ```bash
   python scripts/benchmark_pipeline.py run --only mps --only cpu --only worker-mps --label "My machine" --output runs/benchmark/result.json
   ```

4. Build the report.

   ```bash
   python scripts/benchmark_pipeline.py report runs/benchmark/result.json --output runs/benchmark/result.md
   ```

Without `--only`, every configuration in [`configs/benchmark.yaml`](../configs/benchmark.yaml) runs. The two `drive-` configurations need the reference drive, a video found online whose source is unknown, so it is not published, and `drive-coreml` also needs the exported ONNX file and its own environment ([setup](optional_coreml_backend.md)). On Linux, copy the plan, set `device: cpu`, and pass the copy with `--plan`.

With FFmpeg 9.1 the clip’s SHA-256 is `593112c7b7d71d7123ef878508afddd2a308a4e59ddd404fb1bdd162b841771b`. Another x264 build can produce different bytes from the same frames. Compare two results only when their clip checksums match, or copy the clip between the machines.

## Compare two versions

Clone the repository once per version, check out the commit, and copy both model files into each clone. In a copy of the plan, give each configuration a `checkout` folder. The versions then take turns in one run, and the report says whether they wrote the same observations and events. `environment` sets variables, such as `OMP_NUM_THREADS`, for one configuration.

## What is measured

| Figure | Meaning |
|---|---|
| Whole process | Wall clock of `python -m roadvision run --profile`, seen from outside |
| Steady rate | Frames after the first, divided by their summed frame time |
| Startup | Whole process minus the steady part: imports, model loading, the slow first frame and the short finalization |
| Pipeline rate | The rate in `metadata.json`, as quoted in earlier documents |
| Queue | From inserting the job to the idle worker claiming it. This is polling delay, not waiting behind other jobs |
| Analysis, packaging | Stage durations that the worker writes to `timings.json` in the job folder |
| Queued to completed | From inserting the job to seeing it completed, without upload or browser polling |

The pipeline rate depends on the device in one hidden way. With `mps`, PyTorch is imported before its clock starts; with `cpu`, the import is inside the clock. Compare devices by steady rate and whole-process time instead.

## How it stays comparable

- Each run is a new process, and each worker job gets its own worker, database and folders.
- Configurations take turns, so slow drift of the machine affects all of them. There is a pause between runs.
- The JSON stores the commit, hardware, software versions, and checksums of the model, tracker settings and video. It has no host name, user name or local path.
- Idle CPU and the power source are recorded before every run. The report flags runs that started on a busy machine.
- Failed runs stay in the JSON and are counted in the report. Results are never overwritten.
- Checksums of the observations and events show whether a speed change also changed the output.
- The report compares two configurations only with at least five runs each, and says whether their ranges overlap.

## Limits

- Five runs show the spread on one machine on one day. They do not support a confidence interval.
- Idle CPU is sampled before a run, not during it.
- `--profile` adds timers and, on `mps`, one synchronization per frame. The `worker-mps` jobs run without it.
