import { useEffect, useRef, useState } from 'react'
import { artifactUrl, getJobSummary } from './api'
import EpisodeReview from './EpisodeReview'
import { formatTimestamp } from './format'
import type { ArtifactName, JobStatusResponse, JobSummaryResponse } from './types'
import { ApiError } from './types'

const ARTIFACTS: { name: ArtifactName; label: string }[] = [
  { name: 'annotated.mp4', label: 'Annotated MP4' },
  { name: 'observations.csv', label: 'Observations CSV' },
  { name: 'events.csv', label: 'Events CSV' },
  { name: 'metadata.json', label: 'Metadata JSON' },
]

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
  const videoRef = useRef<HTMLVideoElement>(null)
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
    job.status === 'completed' &&
    !job.can_repackage &&
    (job.playback_available === true ||
      summary?.playback_available === true ||
      job.artifacts.includes('playback.mp4'))
  const videoSrc = playbackReady
    ? artifactUrl(job.job_id, 'playback.mp4')
    : null

  return (
    <section className="results" aria-labelledby="results-title">
      <div className="card results-video-card">
        <div className="card-header">
          <div className="results-title-row">
            <h2 id="results-title">Annotated video</h2>
            <span className={`badge badge-${job.status}`}>
              {job.status === 'completed' ? 'Completed' : 'Packaging failed'}
            </span>
          </div>
          <p>
            H.264 browser playback for this job. Approach-evidence overlays are
            algorithmic image-space patterns, not collision or physical risk
            warnings. Finished{' '}
            {formatTimestamp(job.finished_at ?? job.created_at)}.
          </p>
        </div>
        {videoSrc ? (
          <video
            ref={videoRef}
            className="result-video"
            controls
            playsInline
            preload="metadata"
            src={videoSrc}
            data-testid="annotated-video"
            onError={() =>
              setVideoError(
                'Browser-compatible playback could not be loaded. Try downloading annotated.mp4, or run python -m backend.package_playback --force <job_id> on the host.',
              )
            }
          >
            Your browser does not support HTML5 video.
          </video>
        ) : (
          <p className="message error" role="status" data-testid="playback-missing">
            Browser-compatible playback is not available for this job yet. The
            downloads below still work.
            {job.can_repackage
              ? ' Use “Retry packaging” above to create it without running the analysis again.'
              : null}
          </p>
        )}
        {videoError ? (
          <p className="message error" role="alert">
            {videoError}
          </p>
        ) : null}
        {videoSrc ? (
          <EpisodeReview key={job.job_id} jobId={job.job_id} videoRef={videoRef} />
        ) : null}
      </div>

      <div className="card">
        <div className="card-header">
          <h3>Analysis summary</h3>
          <p>Values taken from metadata.json for this job.</p>
        </div>

        {summaryLoading ? (
          <p className="muted" data-testid="summary-loading" role="status">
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
