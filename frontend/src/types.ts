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
  playback_available?: boolean
  filename?: string | null
  results_available?: boolean
  can_repackage?: boolean
}

export type JobListResponse = {
  jobs: JobStatusResponse[]
  total: number
}

export type JobSummaryResponse = {
  job_id: string
  frames_processed: number | null
  observation_count: number | null
  episode_count: number | null
  accepted_lane_frames: number | null
  elapsed_seconds: number | null
  processing_fps: number | null
  video_width: number | null
  video_height: number | null
  video_fps: number | null
  model_name: string | null
  device: string | null
  backend: string | null
  playback_available?: boolean
}

/** Image-space evidence for one tracked vehicle, not a collision warning. */
export type ApproachEvidenceEpisode = {
  track_id: number
  vehicle_type: string | null
  start_frame: number
  end_frame: number
  start_seconds: number
  end_seconds: number
}

export type JobEventsResponse = {
  job_id: string
  video_duration_seconds: number | null
  events: ApproachEvidenceEpisode[]
}

export type ArtifactName =
  | 'annotated.mp4'
  | 'playback.mp4'
  | 'observations.csv'
  | 'events.csv'
  | 'metadata.json'

export type SessionResponse = {
  authenticated: boolean
  username: string | null
  csrf_token: string
}

/** Progress of a new upload, before the API has a job for it. */
export type SubmitPhase = 'idle' | 'uploading' | 'creating_job' | 'failed'

export type UiPhase = SubmitPhase | 'loading' | JobStatus

export type AuthPhase = 'checking' | 'anonymous' | 'authenticated'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}
