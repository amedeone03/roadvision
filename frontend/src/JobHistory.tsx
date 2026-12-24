import { useCallback, useEffect, useRef, useState } from 'react'
import { listJobs } from './api'
import { formatTimestamp } from './format'
import type { JobListResponse } from './types'
import { ApiError } from './types'

type JobHistoryProps = {
  /** The list reloads when this changes, for example when a job finishes. */
  refreshKey: string
  currentJobId: string | null
  disabled: boolean
  onOpen: (jobId: string) => void
  onSessionExpired: () => void
}

const STATUS_LABELS = {
  queued: 'Queued',
  running: 'Running',
  completed: 'Completed',
  failed: 'Failed',
}

export default function JobHistory({
  refreshKey,
  currentJobId,
  disabled,
  onOpen,
  onSessionExpired,
}: JobHistoryProps) {
  const [list, setList] = useState<JobListResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const latestRequest = useRef(0)

  const load = useCallback(async () => {
    const request = ++latestRequest.current
    try {
      const next = await listJobs()
      if (request === latestRequest.current) {
        setList(next)
        setError(null)
      }
    } catch (err) {
      if (request !== latestRequest.current) {
        return
      }
      if (err instanceof ApiError && err.status === 401) {
        onSessionExpired()
        return
      }
      setError(err instanceof ApiError ? err.message : 'Could not load past jobs.')
    }
  }, [onSessionExpired])

  useEffect(() => {
    void load()
    return () => {
      latestRequest.current += 1
    }
  }, [load, refreshKey])

  return (
    <section className="card history" aria-labelledby="history-title">
      <div className="card-header history-header">
        <h2 id="history-title">Past jobs</h2>
        <button type="button" className="button-secondary" onClick={() => void load()}>
          Refresh list
        </button>
      </div>

      {error ? (
        <p className="message error" role="alert">
          {error}
        </p>
      ) : null}
      {!list && !error ? <p className="muted">Loading past jobs…</p> : null}
      {list && list.jobs.length === 0 ? <p className="muted">No past jobs yet.</p> : null}

      {list && list.jobs.length > 0 ? (
        <ul className="history-list">
          {list.jobs.map((job) => {
            const name = job.filename ?? `Job ${job.job_id.slice(0, 8)}`
            return (
              <li key={job.job_id} aria-current={job.job_id === currentJobId || undefined}>
                <div>
                  <strong>{name}</strong>
                  <p className="muted">{formatTimestamp(job.created_at)}</p>
                </div>
                <span className={`badge badge-${job.status}`}>{STATUS_LABELS[job.status]}</span>
                <button
                  type="button"
                  className="button-secondary"
                  disabled={disabled || job.job_id === currentJobId}
                  aria-label={`Open ${name}, ${formatTimestamp(job.created_at)}`}
                  onClick={() => onOpen(job.job_id)}
                >
                  {job.job_id === currentJobId ? 'Open now' : 'Open'}
                </button>
              </li>
            )
          })}
        </ul>
      ) : null}
      {list && list.total > list.jobs.length ? (
        <p className="muted">
          Showing the newest {list.jobs.length} of {list.total} jobs.
        </p>
      ) : null}
    </section>
  )
}
