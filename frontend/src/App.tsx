import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent } from 'react'
import { createJob, getSession, logout, repackageJob, uploadVideo } from './api'
import { formatTimestamp } from './format'
import JobHistory from './JobHistory'
import LoginForm from './LoginForm'
import ResultsPanel from './ResultsPanel'
import type { AuthPhase, SubmitPhase, UiPhase } from './types'
import { ApiError } from './types'
import { isActive, useJob } from './useJob'

const MAX_UPLOAD_BYTES = 100 * 1024 * 1024

function formatBytes(size: number): string {
  if (size < 1024) {
    return `${size} B`
  }
  if (size < 1024 * 1024) {
    return `${(size / 1024).toFixed(1)} KB`
  }
  return `${(size / (1024 * 1024)).toFixed(1)} MB`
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
    case 'loading':
      return 'Loading'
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

export default function App() {
  const [authPhase, setAuthPhase] = useState<AuthPhase>('checking')
  const [username, setUsername] = useState<string | null>(null)
  const [selectedFile, setSelectedFile] = useState<File | null>(null)
  const [validationError, setValidationError] = useState<string | null>(null)
  const [submitPhase, setSubmitPhase] = useState<SubmitPhase>('idle')
  const [submitError, setSubmitError] = useState<string | null>(null)
  const [retrying, setRetrying] = useState(false)
  const [retryError, setRetryError] = useState<string | null>(null)
  const [authError, setAuthError] = useState<string | null>(null)
  const mountedRef = useRef(true)

  const onSessionExpired = useCallback(() => {
    setAuthPhase('anonymous')
    setUsername(null)
    setAuthError('Session expired. Please sign in again.')
    setSubmitPhase('idle')
    setSubmitError(null)
  }, [])
  const { jobId, job, reconnecting, notFound, openJob, trackJob, closeJob } = useJob({
    enabled: authPhase === 'authenticated',
    onSessionExpired,
  })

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

  function onFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null
    setValidationError(null)
    setSubmitError(null)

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
    setSubmitPhase('idle')
    onCloseJob()
  }

  function onOpenJob(id: string) {
    setSubmitPhase('idle')
    setSubmitError(null)
    setRetryError(null)
    openJob(id)
  }

  function onCloseJob() {
    setRetryError(null)
    closeJob()
  }

  async function onRetryPackaging(id: string) {
    setRetrying(true)
    setRetryError(null)
    try {
      trackJob(await repackageJob(id))
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        onSessionExpired()
        return
      }
      setRetryError(
        err instanceof ApiError ? err.message : 'Packaging could not be retried.',
      )
    } finally {
      setRetrying(false)
    }
  }

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedFile || busy) {
      return
    }

    setSubmitError(null)
    setValidationError(null)
    onCloseJob()

    try {
      setSubmitPhase('uploading')
      const uploaded = await uploadVideo(selectedFile)
      if (!mountedRef.current) {
        return
      }

      setSubmitPhase('creating_job')
      const created = await createJob(uploaded.video_id)
      if (!mountedRef.current) {
        return
      }

      trackJob({
        job_id: created.job_id,
        video_id: created.video_id,
        status: created.status,
        created_at: created.created_at,
        started_at: null,
        finished_at: null,
        error: null,
        artifacts: [],
        playback_available: false,
        filename: uploaded.filename,
      })
      setSubmitPhase('idle')
    } catch (err) {
      if (!mountedRef.current) {
        return
      }
      if (err instanceof ApiError && err.status === 401) {
        onSessionExpired()
        return
      }
      const message =
        err instanceof ApiError ? err.message : 'Upload or analysis could not start.'
      setSubmitError(message)
      setSubmitPhase('failed')
    }
  }

  async function onLogout() {
    setAuthError(null)
    try {
      await logout()
    } catch (err) {
      // The server session is still valid, so do not pretend otherwise.
      const reason = err instanceof ApiError ? ` ${err.message}` : ''
      setAuthError(`Sign-out failed, so you are still signed in.${reason}`)
      return
    }
    setUsername(null)
    setAuthPhase('anonymous')
    setSelectedFile(null)
    onCloseJob()
    setSubmitPhase('idle')
    setSubmitError(null)
  }

  const phase: UiPhase = job ? job.status : jobId ? 'loading' : submitPhase
  const submitting = submitPhase === 'uploading' || submitPhase === 'creating_job'
  const busy = submitting || isActive(job)
  const showResults =
    job?.status === 'completed' ||
    (job?.status === 'failed' && job.results_available === true)
  const error =
    submitError ??
    (job?.status === 'failed' ? job.error || 'Processing failed.' : null) ??
    (notFound ? 'That job was not found. It may have been removed.' : null)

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
    if (job?.status === 'failed' && job.can_repackage) {
      return 'The analysis finished, but the browser video could not be created. You can retry only that step.'
    }
    if (job?.can_repackage) {
      return 'Analysis finished, but this job has no browser video yet.'
    }
    switch (phase) {
      case 'uploading':
        return 'Uploading the video to the API…'
      case 'creating_job':
        return 'Creating an analysis job…'
      case 'loading':
        return 'Loading the job…'
      case 'queued':
        return 'Waiting for the worker to claim the job…'
      case 'running':
        return 'The worker is processing this job…'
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
        {authError ? (
          <p className="message error" role="alert">
            {authError}
          </p>
        ) : null}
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

          {reconnecting ? (
            <p className="message warning" role="status">
              Reconnecting… The last status check failed. The job itself is not
              affected.
            </p>
          ) : null}

          {job ? (
            <dl className="details">
              {job.filename ? (
                <div>
                  <dt>File</dt>
                  <dd>{job.filename}</dd>
                </div>
              ) : null}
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
            <p className="muted">No job is open.</p>
          )}

          {error ? (
            <p className="message error" role="alert">
              {error}
            </p>
          ) : null}

          {job?.can_repackage ? (
            <button
              type="button"
              className="retry-button"
              disabled={retrying}
              onClick={() => void onRetryPackaging(job.job_id)}
            >
              {retrying ? 'Retrying…' : 'Retry packaging'}
            </button>
          ) : null}
          {retryError ? (
            <p className="message error" role="alert">
              {retryError}
            </p>
          ) : null}
        </section>
      </main>

      {showResults && job ? <ResultsPanel key={job.job_id} job={job} /> : null}

      <JobHistory
        refreshKey={`${job?.job_id ?? ''}:${job?.status ?? ''}`}
        currentJobId={jobId}
        disabled={submitting}
        onOpen={onOpenJob}
        onSessionExpired={onSessionExpired}
      />

      <footer className="notice">
        RoadVision provides experimental image-space analysis. Approach-evidence
        episodes are not validated collision warnings, near-miss labels, or
        physical time-to-collision estimates. Do not use RoadVision for
        driving-safety decisions.
      </footer>
    </div>
  )
}
