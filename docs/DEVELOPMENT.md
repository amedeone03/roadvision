# Development

You need Python 3.12, Node.js 22 and FFmpeg. Set up Python from the repository root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app without Docker

Create `.env` as described in the [README](../README.md#web-app). The backend reads environment variables, not the file itself, so load it in each terminal that runs Python.

1. Start the API.

   ```bash
   source .venv/bin/activate
   set -a; source .env; set +a
   python -m uvicorn backend.main:app --port 8000
   ```

2. Start the worker in a second terminal.

   ```bash
   source .venv/bin/activate
   set -a; source .env; set +a
   python -m backend.worker
   ```

   `.env.example` sets `ROADVISION_WORKER_DEVICE=cpu`. Change it to `mps` to use an Apple GPU. `ROADVISION_DETECTOR=nano-640` selects the faster model that finds fewer objects.

3. Start the interface in a third terminal, then open <http://localhost:5173>.

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

Uploads go to `data/uploads/`, the job database to `data/api/`, and results to `runs/jobs/`. Git ignores all three.

`python -m backend.cleanup` lists old jobs that could be deleted. It deletes nothing unless you add `--apply`.

## Check a change

CI runs all of these on every pull request.

```bash
pip install ruff==0.17.8
ruff check .
python -m pytest tests -q
```

```bash
python evaluation/tools/experiments.py check --base origin/main
python evaluation/tools/model_output_check.py check
```

These two compare the detector settings with their [recorded scores](../evaluation/experiments/README.md) and run the models on a test scene. The second downloads the two model files if they are missing.

```bash
cd frontend
npm test
npm run typecheck
npm run build
```

```bash
python3 docker/smoke_test.py
```

The last command needs Docker with Compose 2.24 or later. It builds the images and tests them from sign-in to playback, with its own containers, volumes and credentials. It does not touch your `.env`.

Five Python tests are skipped in a fresh clone, because they need recordings or annotation files that are not in Git.

## Compare speed or output

- [Speed benchmark](BENCHMARK.md) measures a change repeatedly and shows whether the output files changed.
- `--profile` on `python -m roadvision run` writes per-stage timings.
