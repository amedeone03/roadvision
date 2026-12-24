import { useCallback, useEffect, useState } from 'react'
import { getJob } from './api'
import type { JobStatusResponse } from './types'
import { ApiError } from './types'

const POLL_INTERVAL_MS = 2000
const JOB_ID_PATTERN = /^[0-9a-f-]{36}$/i

/** The open job lives in the address (#job=<id>), so a refresh brings it back. */
function jobIdFromAddress(): string | null {
  const id = new URLSearchParams(window.location.hash.slice(1)).get('job')
  return id && JOB_ID_PATTERN.test(id) ? id : null
}

function writeJobIdToAddress(jobId: string | null) {
  const { pathname, search } = window.location
  const hash = jobId ? `#job=${encodeURIComponent(jobId)}` : ''
  window.history.replaceState(null, '', `${pathname}${search}${hash}`)
}

export function isActive(job: JobStatusResponse | null): boolean {
  return job?.status === 'queued' || job?.status === 'running'
}

type UseJobOptions = {
  enabled: boolean
  onSessionExpired: () => void
}

export function useJob({ enabled, onSessionExpired }: UseJobOptions) {
  const [jobId, setJobId] = useState<string | null>(jobIdFromAddress)
  const [job, setJob] = useState<JobStatusResponse | null>(null)
  const [reconnecting, setReconnecting] = useState(false)
  const [notFound, setNotFound] = useState(false)
  // Changes whenever polling must start again for the same job.
  const [pollRun, setPollRun] = useState(0)

  const show = useCallback((nextId: string | null, known: JobStatusResponse | null) => {
    writeJobIdToAddress(nextId)
    setJobId(nextId)
    setJob(known)
    setReconnecting(false)
    setNotFound(false)
    setPollRun((run) => run + 1)
  }, [])

  const openJob = useCallback((id: string) => show(id, null), [show])
  const trackJob = useCallback((known: JobStatusResponse) => show(known.job_id, known), [show])
  const closeJob = useCallback(() => show(null, null), [show])

  useEffect(() => {
    const onHashChange = () => show(jobIdFromAddress(), null)
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [show])

  useEffect(() => {
    if (!enabled || !jobId) {
      return
    }

    let cancelled = false
    let timer: number | undefined

    const poll = async () => {
      try {
        const next = await getJob(jobId)
        if (cancelled) {
          return
        }
        setJob(next)
        setReconnecting(false)
        if (!isActive(next)) {
          return
        }
      } catch (err) {
        if (cancelled) {
          return
        }
        const status = err instanceof ApiError ? err.status : 0
        if (status === 401) {
          onSessionExpired()
          return
        }
        if (status === 400 || status === 404) {
          show(null, null)
          setNotFound(true)
          return
        }
        // A failed status check says nothing about the job, so keep its last status.
        setReconnecting(true)
      }
      timer = window.setTimeout(() => void poll(), POLL_INTERVAL_MS)
    }

    void poll()
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [enabled, jobId, pollRun, onSessionExpired, show])

  return { jobId, job, reconnecting, notFound, openJob, trackJob, closeJob }
}
