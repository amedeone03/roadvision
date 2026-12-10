import { useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'
import { createJob, getJob, getSession, logout, uploadVideo } from './api'
import LoginForm from './LoginForm'
import ResultsPanel from './ResultsPanel'
import type { AuthPhase, JobStatusResponse, UiPhase } from './types'
import { ApiError } from './types'

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024
const POLL_INTERVAL_MS = 2000

function formatBytes(size: number): string {
  if (size < 1024) {
    return `${size} B`
  }
  if (size < 1024 * 1024) {
    return `${(size / 1024).toFixed(1)} KB`
  }
  return `${(size / (1024 * 1024)).toFixed(1)} MB`
}

function formatTimestamp(value: string | null | undefined): string {
  if (!value) {
    return '—'
  }
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) {
    return value
  }
  return date.toLocaleString()
}

function isMp4File(file: File): boolean {
  const lower = file.name.toLowerCase()
  return lower.endsWith('.mp4') || file.type === 'video/mp4'
}

function statusLabel(phase: UiPhase): string {
  switch (phase) {
    case 'uploading':
      return 'Uploading'
    case 'creating_job':
      return 'Starting analysis'
    case 'queued':
      return 'Queued'
    case 'running':
      return 'Running'
    case 'completed':
      return 'Completed'
    case 'failed':
      return 'Failed'
    default:
      return 'Waiting for a video'
  }
}

function isBusy(phase: UiPhase): boolean {
  return (
    phase === 'uploading' ||
    phase === 'creating_job' ||
    phase === 'queued' ||
    phase === 'running'
  )
}

export default function App() {
  const [authPhase, setAuthPhase] = useState<AuthPhase>('checking')
  const [username, setUsername] = useState<string | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [phase, setPhase] = useState<UiPhase>('idle')
  const [job, setJob] = useState<JobStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [authError, setAuthError] = useState<string | null>(null)
  const mountedRef = useRef(true)
  const pollingRef = useRef(false)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    void getSession()
      .then((session) => {
        if (cancelled || !mountedRef.current) {
          return
        }
        if (session.authenticated && session.username) {
          setUsername(session.username)
          setAuthPhase('authenticated')
        } else {
          setUsername(null)
          setAuthPhase('anonymous')
        }
      })
      .catch((err: unknown) => {
        if (cancelled || !mountedRef.current) {
          return
        }
        setAuthPhase('anonymous')
        setAuthError(
          err instanceof ApiError
            ? err.message
            : 'Could not restore the session.',
        )
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!job || (job.status !== 'queued' && job.status !== 'running')) {
      return
    }

    let cancelled = false

    const poll = async () => {
      if (cancelled || pollingRef.current || !mountedRef.current) {
        return
      }
      pollingRef.current = true
      try {
        const next = await getJob(job.job_id)
        if (cancelled || !mountedRef.current) {
          return
        }
        setJob(next)
        setPhase(next.status)
        if (next.status === 'failed') {
          setError(next.error || 'Processing failed.')
        }
        if (next.status === 'completed') {
          setError(null)
        }
      } catch (err) {
        if (cancelled || !mountedRef.current) {
          return
        }
        if (err instanceof ApiError && err.status === 401) {
          setAuthPhase('anonymous')
          setUsername(null)
          setAuthError('Session expired. Please sign in again.')
          setPhase('idle')
          setJob(null)
          return
        }
        const message =
          err instanceof ApiError
            ? err.message
            : 'Could not refresh job status.'
        setError(message)
        setPhase('failed')
      } finally {
        pollingRef.current = false
      }
    }

    void poll()
    const timer = window.setInterval(() => {
      void poll()
    }, POLL_INTERVAL_MS)

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [job?.job_id, job?.status])

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null
    setValidationError(null)
    setError(null)

    if (!file) {
      setSelectedFile(null)
      return
    }

    if (!isMp4File(file)) {
      setSelectedFile(null)
      setValidationError('Please choose an MP4 video (.mp4).')
      event.target.value = ''
      return
    }

    if (file.size > MAX_UPLOAD_BYTES) {
      setSelectedFile(null)
      setValidationError(
        `This file is ${formatBytes(file.size)}. The default upload limit is 100 MB.`,
      )
      event.target.value = ''
      return
    }

    setSelectedFile(file)
    if (phase === 'completed' || phase === 'failed' || phase === 'idle') {
      setPhase('idle')
      setJob(null)
    }
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedFile || isBusy(phase)) {
      return
    }

    setError(null)
    setValidationError(null)
    setJob(null)

    try {
      setPhase('uploading')
      const uploaded = await uploadVideo(selectedFile)
      if (!mountedRef.current) {
        return
      }

      setPhase('creating_job')
      const created = await createJob(uploaded.video_id)
      if (!mountedRef.current) {
        return
      }

      setJob({
        job_id: created.job_id,
        video_id: created.video_id,
        status: created.status,
        created_at: created.created_at,
        started_at: null,
        finished_at: null,
        error: null,
        artifacts: [],
        playback_available: false,
      })
      setPhase(created.status)
    } catch (err) {
      if (!mountedRef.current) {
        return
      }
      if (err instanceof ApiError && err.status === 401) {
        setAuthPhase('anonymous')
        setUsername(null)
        setAuthError('Session expired. Please sign in again.')
        setPhase('idle')
        return
      }
      const message =
        err instanceof ApiError ? err.message : 'Upload or analysis could not start.'
      setError(message)
      setPhase('failed')
    }
  }

  async function onLogout() {
    setAuthError(null)
    try {
      await logout()
    } catch {
      // Local UI still clears; next API call will require login.
    }
    setUsername(null)
    setAuthPhase('anonymous')
    setSelectedFile(null)
    setJob(null)
    setPhase('idle')
    setError(null)
  }

  const busy = isBusy(phase)
  const showResults = phase === 'completed' && job?.status === 'completed'

  if (authPhase === 'checking') {
    return (
      <div className="page">
        <header className="hero">
          <p className="eyebrow">RoadVision</p>
          <h1>Experimental dashcam video analysis</h1>
          <p className="lede" role="status" aria-live="polite">
            Checking session…
          </p>
        </header>
      </div>
    )
  }

  if (authPhase !== 'authenticated') {
    return (
      <div className="page">
        <header className="hero">
          <p className="eyebrow">RoadVision</p>
          <h1>Experimental dashcam video analysis</h1>
          <p className="lede">
            Sign in with the configured administrator account for this private
            portfolio demo.
          </p>
        </header>
        {authError ? (
          <p className="message error" role="alert">
            {authError}
          </p>
        ) : null}
        <LoginForm
          onSuccess={(name) => {
            setUsername(name)
            setAuthPhase('authenticated')
            setAuthError(null)
          }}
        />
        <footer className="notice">
          Private single-admin demo with session authentication. Prefer SSH
          tunneling or trusted networks; do not publish this HTTP UI to the open
          internet without TLS and further review.
        </footer>
      </div>
    )
  }

  const processingHint = (() => {
    switch (phase) {
      case 'uploading':
        return 'Uploading the video to the API…'
      case 'creating_job':
        return 'Creating an analysis job…'
      case 'queued':
        return 'Waiting for the worker to claim the job…'
      case 'running':
        return 'Worker is running detection, tracking, and packaging…'
      case 'failed':
        return 'Analysis failed. Review the error below, then try another clip.'
      case 'completed':
        return 'Analysis finished. Annotated playback is below.'
      default:
        return 'Choose an MP4 to start a job. Only one worker processes jobs on this host.'
    }
  })()

  return (
    <div className="page">
      <header className="hero">
        <div className="hero-top">
          <p className="eyebrow">RoadVision</p>
          <div className="session-bar">
            <span className="muted" data-testid="signed-in-user">
              Signed in as {username}
            </span>
            <button type="button" className="button-secondary" onClick={() => void onLogout()}>
              Sign out
            </button>
          </div>
        </div>
        <h1>Experimental dashcam video analysis</h1>
        <p className="lede">
          Upload an MP4 to run the RoadVision pipeline asynchronously, then
          review annotated playback and download the analysis artifacts.
        </p>
      </header>

      <main className="layout">
        <section className="card" aria-labelledby="upload-title">
          <div className="card-header">
            <h2 id="upload-title">Upload</h2>
            <p>MP4 only. Default maximum size: 100 MB.</p>
          </div>

          <form className="upload-form" onSubmit={onSubmit}>
            <label className="file-label" htmlFor="video-file">
              Choose MP4 video
            </label>
            <input
              id="video-file"
              type="file"
              accept=".mp4,video/mp4"
              onChange={onFileChange}
              disabled={busy}
              aria-describedby="upload-help"
            />

            {selectedFile ? (
              <p className="file-meta" data-testid="selected-file" id="upload-help">
                Selected: <strong>{selectedFile.name}</strong> (
                {formatBytes(selectedFile.size)})
              </p>
            ) : (
              <p className="file-meta muted" id="upload-help">
                No file selected yet.
              </p>
            )}

            {validationError ? (
              <p className="message error" role="alert">
                {validationError}
              </p>
            ) : null}

            <button type="submit" disabled={!selectedFile || busy}>
              {busy ? 'Working…' : 'Upload and Analyze'}
            </button>
          </form>
        </section>

        <section className="card" aria-labelledby="status-title" aria-live="polite">
          <div className="card-header">
            <h2 id="status-title">Processing</h2>
            <p>{processingHint}</p>
          </div>

          <div className="status-row">
            <span className={`badge badge-${phase}`}>{statusLabel(phase)}</span>
            {busy ? (
              <span className="spinner" role="status" aria-label="Processing" />
            ) : null}
          </div>

          {job ? (
            <dl className="details">
              {job.finished_at ? (
                <div>
                  <dt>Finished</dt>
                  <dd>{formatTimestamp(job.finished_at)}</dd>
                </div>
              ) : job.started_at ? (
                <div>
                  <dt>Started</dt>
                  <dd>{formatTimestamp(job.started_at)}</dd>
                </div>
              ) : (
                <div>
                  <dt>Created</dt>
                  <dd>{formatTimestamp(job.created_at)}</dd>
                </div>
              )}
              <div>
                <dt>Job ID</dt>
                <dd data-testid="job-id">{job.job_id}</dd>
              </div>
            </dl>
          ) : (
            <p className="muted">No analysis job yet.</p>
          )}

          {error ? (
            <p className="message error" role="alert">
              {error}
            </p>
          ) : null}
        </section>
      </main>

      {showResults && job ? <ResultsPanel job={job} /> : null}

      <footer className="notice">
        RoadVision provides experimental image-space analysis. Approach-evidence
        episodes are not validated collision warnings, near-miss labels, or
        physical time-to-collision estimates. Do not use RoadVision for
        driving-safety decisions.
      </footer>
    </div>
  )
}
