import { ApiError } from './types'
import type {
  ArtifactName,
  JobCreateResponse,
  JobStatusResponse,
  JobSummaryResponse,
  VideoUploadResponse,
} from './types'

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
  if (response.status >= 500) {
    return 'The server encountered an error. Try again later.'
  }
  return response.statusText || `Request failed with status ${response.status}`
}

async function requestJson<T>(input: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(input, init)
  } catch {
    throw new ApiError(0, 'Network error. Check that the API is running.')
  }

  if (!response.ok) {
    throw new ApiError(response.status, await readErrorMessage(response))
  }

  return (await response.json()) as T
}

export async function uploadVideo(file: File): Promise<VideoUploadResponse> {
  const body = new FormData()
  body.append('file', file)
  return requestJson<VideoUploadResponse>('/api/videos', {
    method: 'POST',
    body,
  })
}

export async function createJob(videoId: string): Promise<JobCreateResponse> {
  return requestJson<JobCreateResponse>('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_id: videoId }),
  })
}

export async function getJob(jobId: string): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(`/api/jobs/${jobId}`)
}

export async function getJobSummary(jobId: string): Promise<JobSummaryResponse> {
  return requestJson<JobSummaryResponse>(`/api/jobs/${jobId}/summary`)
}

export function artifactUrl(
  jobId: string,
  artifactName: ArtifactName,
  options?: { download?: boolean },
): string {
  const params = options?.download ? '?download=true' : ''
  return `/api/jobs/${jobId}/artifacts/${artifactName}${params}`
}
