import { useEffect, useState } from 'react'
import { artifactUrl, getJobSummary } from './api'
import type { ArtifactName, JobStatusResponse, JobSummaryResponse } from './types'
import { ApiError } from './types'

const ARTIFACTS: { name: ArtifactName; label: string }[] = [
  { name: 'annotated.mp4', label: 'Annotated MP4' },
  { name: 'observations.csv', label: 'Observations CSV' },
  { name: 'events.csv', label: 'Events CSV' },
  { name: 'metadata.json', label: 'Metadata JSON' },
]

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

function formatDuration(seconds: number | null): string {
  if (seconds === null || Number.isNaN(seconds)) {
    return '—'
  }
  if (seconds < 60) {
    return `${seconds.toFixed(1)} s`
  }
  const minutes = Math.floor(seconds / 60)
  const remainder = seconds - minutes * 60
  return `${minutes}m ${remainder.toFixed(0)}s`
}

function formatNumber(value: number | null): string {
  if (value === null || Number.isNaN(value)) {
    return '—'
  }
  return value.toLocaleString()
}

type ResultsPanelProps = {
  job: JobStatusResponse
}

export default function ResultsPanel({ job }: ResultsPanelProps) {
  const [summary, setSummary] = useState<JobSummaryResponse | null>(null)
  const [summaryError, setSummaryError] = useState<string | null>(null)
  const [summaryLoading, setSummaryLoading] = useState(true)
  const [videoError, setVideoError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    setSummaryLoading(true)
    setSummaryError(null)
    setVideoError(null)

    void getJobSummary(job.job_id)
      .then((payload) => {
        if (!cancelled) {
          setSummary(payload)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setSummary(null)
          setSummaryError(
            err instanceof ApiError
              ? err.message
              : 'Could not load the analysis summary.',
          )
        }
      })
      .finally(() => {
        if (!cancelled) {
          setSummaryLoading(false)
        }
      })

    return () => {
      cancelled = true
    }
  }, [job.job_id])

  const playbackReady =
    job.playback_available === true ||
    summary?.playback_available === true ||
    job.artifacts.includes('playback.mp4')
  const videoSrc = playbackReady
    ? artifactUrl(job.job_id, 'playback.mp4')
    : null

  return (
    <section className="results" aria-labelledby="results-title">
      <div className="card results-hero">
        <div className="card-header">
          <h2 id="results-title">Results</h2>
          <p>
            Experimental image-space analysis for this completed job.
            Approach-evidence episodes are algorithmic patterns, not collisions
            or physical risk warnings.
          </p>
        </div>

        <div className="status-row">
          <span className="badge badge-completed">Completed</span>
          <span className="muted">
            Finished {formatTimestamp(job.finished_at ?? job.created_at)}
          </span>
        </div>

        <dl className="details compact-details">
          <div>
            <dt>Created</dt>
            <dd>{formatTimestamp(job.created_at)}</dd>
          </div>
          {job.started_at ? (
            <div>
              <dt>Started</dt>
              <dd>{formatTimestamp(job.started_at)}</dd>
            </div>
          ) : null}
          <div>
            <dt>Job ID</dt>
            <dd data-testid="results-job-id">{job.job_id}</dd>
          </div>
        </dl>
      </div>

      <div className="card">
        <div className="card-header">
          <h3>Annotated video</h3>
          <p>
            Browser playback uses the H.264 <code>playback.mp4</code> package.
            The original OpenCV <code>annotated.mp4</code> remains available in
            Downloads.
          </p>
        </div>
        {videoSrc ? (
          <video
            className="result-video"
            controls
            preload="metadata"
            src={videoSrc}
            data-testid="annotated-video"
            onError={() =>
              setVideoError(
                'Browser-compatible playback could not be loaded. Try downloading annotated.mp4, or regenerate playback with python -m backend.package_playback <job_id>.',
              )
            }
          >
            Your browser does not support HTML5 video.
          </video>
        ) : (
          <p className="message error" role="status" data-testid="playback-missing">
            Browser-compatible playback is not available for this job yet. Keep
            the four analysis downloads below, then run{' '}
            <code>python -m backend.package_playback {job.job_id}</code> to
            generate playback.mp4 without re-running inference.
          </p>
        )}
        {videoError ? (
          <p className="message error" role="alert">
            {videoError}
          </p>
        ) : null}
      </div>

      <div className="card">
        <div className="card-header">
          <h3>Analysis summary</h3>
          <p>Values taken from metadata.json for this job.</p>
        </div>

        {summaryLoading ? (
          <p className="muted" data-testid="summary-loading">
            Loading summary…
          </p>
        ) : null}

        {summaryError ? (
          <p className="message error" role="alert">
            {summaryError}
          </p>
        ) : null}

        {summary ? (
          <div className="metric-grid" data-testid="summary-grid">
            <article className="metric-card">
              <h4>Frames processed</h4>
              <p>{formatNumber(summary.frames_processed)}</p>
            </article>
            <article className="metric-card">
              <h4>Tracked observations</h4>
              <p>{formatNumber(summary.observation_count)}</p>
            </article>
            <article className="metric-card">
              <h4>Approach-evidence episodes</h4>
              <p>{formatNumber(summary.episode_count)}</p>
            </article>
            <article className="metric-card">
              <h4>Processing duration</h4>
              <p>{formatDuration(summary.elapsed_seconds)}</p>
            </article>
            <article className="metric-card">
              <h4>Video size</h4>
              <p>
                {summary.video_width && summary.video_height
                  ? `${summary.video_width}×${summary.video_height}`
                  : '—'}
              </p>
            </article>
            <article className="metric-card">
              <h4>Source FPS</h4>
              <p>
                {summary.video_fps === null
                  ? '—'
                  : summary.video_fps.toLocaleString(undefined, {
                      maximumFractionDigits: 2,
                    })}
              </p>
            </article>
            <article className="metric-card">
              <h4>Model</h4>
              <p>{summary.model_name ?? '—'}</p>
            </article>
            <article className="metric-card">
              <h4>Backend / device</h4>
              <p>
                {[summary.backend, summary.device].filter(Boolean).join(' · ') ||
                  '—'}
              </p>
            </article>
          </div>
        ) : null}
      </div>

      <div className="card">
        <div className="card-header">
          <h3>Downloads</h3>
          <p>All four RoadVision artifacts for this job.</p>
        </div>
        <ul className="download-list">
          {ARTIFACTS.map((artifact) => (
            <li key={artifact.name}>
              <div>
                <strong>{artifact.label}</strong>
                <p className="muted">{artifact.name}</p>
              </div>
              <a
                className="download-link"
                href={artifactUrl(job.job_id, artifact.name, { download: true })}
                download={artifact.name}
              >
                Download
              </a>
            </li>
          ))}
        </ul>
      </div>
    </section>
  )
}
