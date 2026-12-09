export type JobStatus = 'queued' | 'running' | 'completed' | 'failed'

export type VideoUploadResponse = {
  video_id: string
  filename: string
  size_bytes: number
  status: string
}

export type JobCreateResponse = {
  job_id: string
  video_id: string
  status: JobStatus
  created_at: string
}

export type JobStatusResponse = {
  job_id: string
  video_id: string
  status: JobStatus
  created_at: string
  started_at: string | null
  finished_at: string | null
  error: string | null
  artifacts: string[]
}

export type UiPhase =
  | 'idle'
  | 'uploading'
  | 'creating_job'
  | 'queued'
  | 'running'
  | 'completed'
  | 'failed'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}
