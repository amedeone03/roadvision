# Speed benchmark

One command measures the pipeline and the web worker several times and saves a raw JSON file. The report is generated from that file alone. This measures speed, not detection accuracy.

## Run it

The benchmark needs FFmpeg, the project’s Python environment and `yolo11n.pt` in the repository root.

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

Without `--only`, every configuration in [`configs/benchmark.yaml`](../configs/benchmark.yaml) runs. The two `drive-` configurations need the private reference drive, and `drive-coreml` also needs the exported ONNX file and its own environment ([setup](optional_coreml_backend.md)). On Linux, copy the plan, set `device: cpu`, and pass the copy with `--plan`.

With FFmpeg 9.1 the clip’s SHA-256 is `593112c7b7d71d7123ef878508afddd2a308a4e59ddd404fb1bdd162b841771b`. Another x264 build can produce different bytes from the same frames. Compare two results only when their clip checksums match, or copy the clip between the machines.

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
