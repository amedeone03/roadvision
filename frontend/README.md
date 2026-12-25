# RoadVision frontend

React, TypeScript and Vite interface for signing in, uploading a video, following its job, and viewing the results. It never runs the model.

[Development](../docs/DEVELOPMENT.md) explains how to run it with the API and worker. The Vite server forwards `/api` and `/health` to `http://127.0.0.1:8000`.

| Command | Purpose |
|---|---|
| `npm run dev` | Development server on port 5173 |
| `npm test` | Vitest |
| `npm run typecheck` | TypeScript check |
| `npm run build` | Production build in `dist/` |

| File | Contents |
|---|---|
| `src/App.tsx` | Session, upload and page layout |
| `src/useJob.ts` | Job creation, polling and reconnecting |
| `src/JobHistory.tsx`, `src/ResultsPanel.tsx`, `src/LoginForm.tsx` | Past jobs, results, sign-in |
| `src/api.ts` | API calls and CSRF token |
