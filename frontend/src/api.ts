import { ApiError } from './types'
import type {
  ArtifactName,
  JobCreateResponse,
  JobEventsResponse,
  JobListResponse,
  JobStatusResponse,
  JobSummaryResponse,
  SessionResponse,
  VideoUploadResponse,
} from './types'

/** The public demo has no API. It reads saved results from static files. */
export const DEMO = import.meta.env.MODE === 'demo'

let csrfToken: string | null = null

export function getCsrfToken(): string | null {
  return csrfToken
}

export function setCsrfToken(token: string | null) {
  csrfToken = token
}

async function readErrorMessage(response: Response): Promise<string> {
  try {
    const payload = (await response.json()) as { detail?: unknown }
    if (typeof payload.detail === 'string') {
      return payload.detail
    }
    if (Array.isArray(payload.detail)) {
      return payload.detail
        .map((item) => {
          if (typeof item === 'string') {
            return item
          }
          if (item && typeof item === 'object' && 'msg' in item) {
            return String((item as { msg: unknown }).msg)
          }
          return JSON.stringify(item)
        })
        .join('; ')
    }
  } catch {
    // Fall through to status text.
  }

  if (response.status === 401) {
    return 'Authentication required. Please sign in again.'
  }
  if (response.status === 403) {
    return 'The request was rejected by security checks.'
  }
  if (response.status === 413) {
    return 'Upload exceeds the maximum size of 100 MB.'
  }
  if (response.status === 422) {
    return 'The request was incomplete or invalid.'
  }
  if (response.status === 404) {
    return 'The requested resource was not found.'
  }
  if (response.status === 409) {
    return 'The job is not ready for results yet.'
  }
  if (response.status === 429) {
    return 'Too many attempts. Please wait and try again.'
  }
  if (response.status === 503) {
    return 'The service is busy or unavailable. Try again later.'
  }
  if (response.status === 507) {
    return 'Storage quota exceeded. Free space or raise the configured limit.'
  }
  if (response.status >= 500) {
    return 'The server encountered an error. Try again later.'
  }
  return response.statusText || `Request failed with status ${response.status}`
}

function withCredentials(init?: RequestInit): RequestInit {
  const headers = new Headers(init?.headers ?? undefined)
  if (
    init?.method &&
    init.method.toUpperCase() !== 'GET' &&
    init.method.toUpperCase() !== 'HEAD' &&
    csrfToken
  ) {
    headers.set('X-CSRF-Token', csrfToken)
  }
  return {
    ...init,
    credentials: 'include',
    headers,
  }
}

const CSRF_ERROR = 'csrf validation failed'

async function requestJson<T>(
  input: string,
  init?: RequestInit,
  canRefreshCsrf = true,
): Promise<T> {
  let response: Response
  try {
    response = await fetch(input, withCredentials(init))
  } catch {
    throw new ApiError(
      0,
      DEMO
        ? 'Network error. The saved results could not be loaded.'
        : 'Network error. Check that the API is running.',
    )
  }

  if (!response.ok) {
    const message = await readErrorMessage(response)
    // Signing in or out in another tab replaces the token. The API rejected this
    // request before acting on it, so it is safe to send it again.
    if (response.status === 403 && message === CSRF_ERROR && canRefreshCsrf) {
      await fetchCsrf()
      return requestJson<T>(input, init, false)
    }
    throw new ApiError(response.status, message)
  }

  return (await response.json()) as T
}

export async function fetchCsrf(): Promise<string> {
  const payload = await requestJson<SessionResponse>('/api/auth/csrf')
  csrfToken = payload.csrf_token
  return payload.csrf_token
}

export async function getSession(): Promise<SessionResponse> {
  const payload = await requestJson<SessionResponse>('/api/auth/session')
  csrfToken = payload.csrf_token
  return payload
}

export async function login(
  username: string,
  password: string,
): Promise<SessionResponse> {
  if (!csrfToken) {
    await fetchCsrf()
  }
  const payload = await requestJson<SessionResponse>('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  })
  csrfToken = payload.csrf_token
  return payload
}

export async function logout(): Promise<void> {
  if (!csrfToken) {
    await fetchCsrf()
  }
  await requestJson<{ detail: string }>('/api/auth/logout', {
    method: 'POST',
  })
  csrfToken = null
}

export async function uploadVideo(file: File): Promise<VideoUploadResponse> {
  if (!csrfToken) {
    await fetchCsrf()
  }
  const body = new FormData()
  body.append('file', file)
  return requestJson<VideoUploadResponse>('/api/videos', {
    method: 'POST',
    body,
  })
}

export async function createJob(videoId: string): Promise<JobCreateResponse> {
  if (!csrfToken) {
    await fetchCsrf()
  }
  return requestJson<JobCreateResponse>('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_id: videoId }),
  })
}

function demoFile(name: string): string {
  return `${import.meta.env.BASE_URL}${name}`
}

export async function getJob(jobId: string): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(
    DEMO ? demoFile('job.json') : `/api/jobs/${jobId}`,
  )
}

export async function listJobs(): Promise<JobListResponse> {
  return requestJson<JobListResponse>('/api/jobs')
}

export async function repackageJob(jobId: string): Promise<JobStatusResponse> {
  if (!csrfToken) {
    await fetchCsrf()
  }
  return requestJson<JobStatusResponse>(`/api/jobs/${jobId}/repackage`, {
    method: 'POST',
  })
}

export async function getJobSummary(jobId: string): Promise<JobSummaryResponse> {
  return requestJson<JobSummaryResponse>(
    DEMO ? demoFile('summary.json') : `/api/jobs/${jobId}/summary`,
  )
}

export async function getJobEvents(jobId: string): Promise<JobEventsResponse> {
  return requestJson<JobEventsResponse>(
    DEMO ? demoFile('events.json') : `/api/jobs/${jobId}/events`,
  )
}

export function artifactUrl(
  jobId: string,
  artifactName: ArtifactName,
  options?: { download?: boolean },
): string {
  if (DEMO) {
    // One file serves both, so visitors and the repository carry the video once.
    return demoFile(artifactName === 'annotated.mp4' ? 'playback.mp4' : artifactName)
  }
  const params = options?.download ? '?download=true' : ''
  return `/api/jobs/${jobId}/artifacts/${artifactName}${params}`
}
