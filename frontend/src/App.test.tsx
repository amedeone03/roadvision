import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import * as api from './api'
import { ApiError } from './types'
import type {
  JobCreateResponse,
  JobEventsResponse,
  JobStatusResponse,
  JobSummaryResponse,
  SessionResponse,
  VideoUploadResponse,
} from './types'

vi.mock('./api', async () => {
  const actual = await vi.importActual<typeof import('./api')>('./api')
  return {
    ...actual,
    getSession: vi.fn(),
    login: vi.fn(),
    logout: vi.fn(),
    fetchCsrf: vi.fn(),
    uploadVideo: vi.fn(),
    createJob: vi.fn(),
    getJob: vi.fn(),
    getJobSummary: vi.fn(),
    getJobEvents: vi.fn(),
    listJobs: vi.fn(),
    repackageJob: vi.fn(),
  }
})

const mockedApi = api as unknown as {
  getSession: ReturnType<typeof vi.fn>
  login: ReturnType<typeof vi.fn>
  logout: ReturnType<typeof vi.fn>
  uploadVideo: ReturnType<typeof vi.fn>
  createJob: ReturnType<typeof vi.fn>
  getJob: ReturnType<typeof vi.fn>
  getJobSummary: ReturnType<typeof vi.fn>
  getJobEvents: ReturnType<typeof vi.fn>
  listJobs: ReturnType<typeof vi.fn>
  repackageJob: ReturnType<typeof vi.fn>
  artifactUrl: typeof api.artifactUrl
}

function makeFile(name: string, size: number, type = 'video/mp4'): File {
  const content = new Uint8Array(Math.min(size, 16))
  const file = new File([content], name, { type })
  Object.defineProperty(file, 'size', { value: size })
  return file
}

function chooseFile(file: File) {
  const input = screen.getByLabelText(/choose mp4 video/i) as HTMLInputElement
  Object.defineProperty(input, 'files', {
    configurable: true,
    value: file ? [file] : [],
  })
  fireEvent.change(input)
  return input
}

const authenticatedSession: SessionResponse = {
  authenticated: true,
  username: 'admin',
  csrf_token: 'csrf-token',
}

const anonymousSession: SessionResponse = {
  authenticated: false,
  username: null,
  csrf_token: 'csrf-token',
}

const summaryFixture: JobSummaryResponse = {
  job_id: '22222222-2222-2222-2222-222222222222',
  frames_processed: 30,
  observation_count: 40,
  episode_count: 2,
  accepted_lane_frames: 12,
  elapsed_seconds: 3.5,
  processing_fps: 10,
  video_width: 1280,
  video_height: 720,
  video_fps: 29.97,
  model_name: 'yolo11n.pt',
  device: 'mps',
  backend: 'pytorch',
  playback_available: true,
}

const eventsFixture: JobEventsResponse = {
  job_id: summaryFixture.job_id,
  video_duration_seconds: 1,
  events: [],
}

async function renderAuthenticatedApp() {
  mockedApi.getSession.mockResolvedValue(authenticatedSession)
  render(<App />)
  expect(await screen.findByTestId('signed-in-user')).toHaveTextContent('admin')
}

describe('RoadVision frontend', () => {
  beforeEach(() => {
    mockedApi.getSession.mockReset()
    mockedApi.login.mockReset()
    mockedApi.logout.mockReset()
    mockedApi.uploadVideo.mockReset()
    mockedApi.createJob.mockReset()
    mockedApi.getJob.mockReset()
    mockedApi.getJobSummary.mockReset()
    mockedApi.getJobSummary.mockResolvedValue(summaryFixture)
    mockedApi.getJobEvents.mockResolvedValue(eventsFixture)
    mockedApi.listJobs.mockReset()
    mockedApi.listJobs.mockResolvedValue({ jobs: [], total: 0 })
    mockedApi.repackageJob.mockReset()
    window.history.replaceState(null, '', '/')
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    vi.useRealTimers()
  })

  it('shows the login screen when anonymous', async () => {
    mockedApi.getSession.mockResolvedValue(anonymousSession)
    render(<App />)
    expect(
      await screen.findByRole('heading', { name: /administrator sign-in/i }),
    ).toBeInTheDocument()
    expect(screen.getByLabelText(/username/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/password/i)).toBeInTheDocument()
  })

  it('signs in from the login form', async () => {
    const user = userEvent.setup()
    mockedApi.getSession.mockResolvedValue(anonymousSession)
    mockedApi.login.mockResolvedValue(authenticatedSession)
    render(<App />)
    await screen.findByRole('heading', { name: /administrator sign-in/i })
    await user.type(screen.getByLabelText(/username/i), 'admin')
    await user.type(screen.getByLabelText(/password/i), 'secret')
    await user.click(screen.getByRole('button', { name: /sign in/i }))
    expect(await screen.findByTestId('signed-in-user')).toHaveTextContent('admin')
  })

  it('renders the initial authenticated page', async () => {
    await renderAuthenticatedApp()
    expect(screen.getByText('RoadVision')).toBeInTheDocument()
    expect(
      screen.getByRole('heading', {
        name: /experimental dashcam video analysis/i,
      }),
    ).toBeInTheDocument()
    expect(
      screen.getByRole('button', { name: /upload and analyze/i }),
    ).toBeDisabled()
    expect(
      screen.getByText(/not validated collision warnings/i),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('annotated-video')).not.toBeInTheDocument()
  })

  it('rejects non-mp4 files before upload', async () => {
    await renderAuthenticatedApp()
    chooseFile(makeFile('notes.txt', 128, 'text/plain'))
    expect(screen.getByRole('alert')).toHaveTextContent(/mp4/i)
    expect(
      screen.getByRole('button', { name: /upload and analyze/i }),
    ).toBeDisabled()
    expect(mockedApi.uploadVideo).not.toHaveBeenCalled()
  })

  it('rejects oversized files before upload', async () => {
    await renderAuthenticatedApp()
    chooseFile(makeFile('huge.mp4', MAX_OVERSIZE))
    expect(screen.getByRole('alert')).toHaveTextContent(/100 mb/i)
    expect(mockedApi.uploadVideo).not.toHaveBeenCalled()
  })

  it('uploads, creates a job, polls, and shows results with playback', async () => {
    const user = userEvent.setup()
    await renderAuthenticatedApp()

    const uploaded: VideoUploadResponse = {
      video_id: '11111111-1111-1111-1111-111111111111',
      filename: 'clip.mp4',
      size_bytes: 2048,
      status: 'uploaded',
    }
    const created: JobCreateResponse = {
      job_id: '22222222-2222-2222-2222-222222222222',
      video_id: uploaded.video_id,
      status: 'queued',
      created_at: '2026-01-01T00:00:00+00:00',
    }
    const completed: JobStatusResponse = {
      job_id: created.job_id,
      video_id: created.video_id,
      status: 'completed',
      created_at: created.created_at,
      started_at: '2026-01-01T00:00:01+00:00',
      finished_at: '2026-01-01T00:00:05+00:00',
      error: null,
      artifacts: [
        'annotated.mp4',
        'observations.csv',
        'events.csv',
        'metadata.json',
        'playback.mp4',
      ],
      playback_available: true,
    }

    mockedApi.uploadVideo.mockResolvedValue(uploaded)
    mockedApi.createJob.mockResolvedValue(created)
    mockedApi.getJob.mockResolvedValue(completed)

    chooseFile(makeFile('clip.mp4', 2048))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(await screen.findByTestId('job-id')).toHaveTextContent(created.job_id)
    expect(await screen.findByTestId('annotated-video')).toHaveAttribute(
      'src',
      `/api/jobs/${created.job_id}/artifacts/playback.mp4`,
    )
    const downloadLinks = screen.getAllByRole('link', { name: /download/i })
    expect(downloadLinks[0]).toHaveAttribute(
      'href',
      `/api/jobs/${created.job_id}/artifacts/annotated.mp4?download=true`,
    )
    expect(downloadLinks[1]).toHaveAttribute(
      'href',
      `/api/jobs/${created.job_id}/artifacts/observations.csv?download=true`,
    )
    expect(await screen.findByTestId('summary-grid')).toBeInTheDocument()
    expect(screen.getByText(/analysis finished/i)).toBeInTheDocument()
  })

  it('shows a failure message when the job fails', async () => {
    const user = userEvent.setup()
    await renderAuthenticatedApp()

    mockedApi.uploadVideo.mockResolvedValue({
      video_id: '11111111-1111-1111-1111-111111111111',
      filename: 'clip.mp4',
      size_bytes: 1024,
      status: 'uploaded',
    })
    mockedApi.createJob.mockResolvedValue({
      job_id: '22222222-2222-2222-2222-222222222222',
      video_id: '11111111-1111-1111-1111-111111111111',
      status: 'queued',
      created_at: '2026-01-01T00:00:00+00:00',
    })
    mockedApi.getJob.mockResolvedValue({
      job_id: '22222222-2222-2222-2222-222222222222',
      video_id: '11111111-1111-1111-1111-111111111111',
      status: 'failed',
      created_at: '2026-01-01T00:00:00+00:00',
      started_at: '2026-01-01T00:00:01+00:00',
      finished_at: '2026-01-01T00:00:02+00:00',
      error: 'processing timed out after 5 seconds',
      artifacts: [],
      playback_available: false,
    })

    chooseFile(makeFile('clip.mp4', 1024))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(
      await screen.findByText(/processing timed out after 5 seconds/i),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('annotated-video')).not.toBeInTheDocument()
  })

  it('surfaces upload API errors', async () => {
    const user = userEvent.setup()
    await renderAuthenticatedApp()
    mockedApi.uploadVideo.mockRejectedValue(new ApiError(413, 'upload exceeds the maximum size'))
    chooseFile(makeFile('clip.mp4', 1024))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))
    expect(
      await screen.findByText(/upload exceeds the maximum size/i),
    ).toBeInTheDocument()
  })

  it('signs out and returns to login', async () => {
    const user = userEvent.setup()
    await renderAuthenticatedApp()
    mockedApi.logout.mockResolvedValue(undefined)
    await user.click(screen.getByRole('button', { name: /sign out/i }))
    expect(
      await screen.findByRole('heading', { name: /administrator sign-in/i }),
    ).toBeInTheDocument()
  })

  it('stays signed in when sign-out fails', async () => {
    const user = userEvent.setup()
    await renderAuthenticatedApp()
    mockedApi.logout.mockRejectedValue(new ApiError(0, 'Network error.'))
    await user.click(screen.getByRole('button', { name: /sign out/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/still signed in/i)
    expect(screen.getByTestId('signed-in-user')).toBeInTheDocument()
  })
})

describe('Job recovery', () => {
  const JOB_ID = '22222222-2222-2222-2222-222222222222'
  const OTHER_ID = '33333333-3333-3333-3333-333333333333'

  function makeJob(overrides: Partial<JobStatusResponse> = {}): JobStatusResponse {
    return {
      job_id: JOB_ID,
      video_id: '11111111-1111-1111-1111-111111111111',
      status: 'completed',
      created_at: '2026-01-01T00:00:00+00:00',
      started_at: '2026-01-01T00:00:01+00:00',
      finished_at: '2026-01-01T00:00:05+00:00',
      error: null,
      artifacts: ['annotated.mp4', 'observations.csv', 'events.csv', 'metadata.json'],
      playback_available: true,
      results_available: true,
      can_repackage: false,
      filename: 'commute.mp4',
      ...overrides,
    }
  }

  const failedPackaging = makeJob({
    status: 'failed',
    error: 'browser packaging failed: ffmpeg failed',
    playback_available: false,
    can_repackage: true,
  })

  beforeEach(() => {
    vi.resetAllMocks()
    mockedApi.getJobSummary.mockResolvedValue(summaryFixture)
    mockedApi.getJobEvents.mockResolvedValue(eventsFixture)
    mockedApi.listJobs.mockResolvedValue({ jobs: [], total: 0 })
    window.history.replaceState(null, '', '/')
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
  })

  it('restores the open job after a refresh', async () => {
    mockedApi.listJobs.mockResolvedValue({ jobs: [makeJob()], total: 1 })
    mockedApi.getJob.mockResolvedValue(makeJob())
    await renderAuthenticatedApp()
    fireEvent.click(await screen.findByRole('button', { name: /open commute\.mp4/i }))
    expect(await screen.findByTestId('annotated-video')).toBeInTheDocument()
    expect(window.location.hash).toBe(`#job=${JOB_ID}`)

    cleanup() // A refresh drops everything except the address.
    await renderAuthenticatedApp()
    expect(await screen.findByTestId('annotated-video')).toBeInTheDocument()
    expect(screen.getByTestId('job-id')).toHaveTextContent(JOB_ID)
  })

  it('lists past jobs and falls back to the ID without a filename', async () => {
    mockedApi.listJobs.mockResolvedValue({
      jobs: [failedPackaging, makeJob({ job_id: OTHER_ID, filename: null })],
      total: 80,
    })
    await renderAuthenticatedApp()
    expect(await screen.findByText('commute.mp4')).toBeInTheDocument()
    expect(screen.getByText('Job 33333333')).toBeInTheDocument()
    expect(screen.getByText(/newest 2 of 80/i)).toBeInTheDocument()
  })

  it('explains when the job in the address no longer exists', async () => {
    window.history.replaceState(null, '', `/#job=${JOB_ID}`)
    mockedApi.getJob.mockRejectedValue(new ApiError(404, 'unknown job_id'))
    await renderAuthenticatedApp()
    expect(await screen.findByRole('alert')).toHaveTextContent(/not found/i)
    expect(window.location.hash).toBe('')
  })

  it('ignores an address that is not a job ID', async () => {
    window.history.replaceState(null, '', '/#job=../auth/csrf')
    await renderAuthenticatedApp()
    expect(mockedApi.getJob).not.toHaveBeenCalled()
  })

  it('keeps the job running and the form locked after a failed poll', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    window.history.replaceState(null, '', `/#job=${JOB_ID}`)
    mockedApi.getJob
      .mockResolvedValueOnce(makeJob({ status: 'running', playback_available: false }))
      .mockRejectedValueOnce(new ApiError(0, 'Network error.'))
      .mockResolvedValue(makeJob())
    await renderAuthenticatedApp()
    expect(await screen.findByText('Running')).toBeInTheDocument()

    await act(() => vi.advanceTimersByTimeAsync(2000))
    expect(screen.getByText(/reconnecting/i)).toBeInTheDocument()
    expect(screen.getByText('Running')).toBeInTheDocument()
    expect(screen.queryByText('Failed')).not.toBeInTheDocument()
    expect(screen.getByLabelText(/choose mp4 video/i)).toBeDisabled()

    await act(() => vi.advanceTimersByTimeAsync(2000))
    expect(screen.queryByText(/reconnecting/i)).not.toBeInTheDocument()
    expect(await screen.findByTestId('annotated-video')).toBeInTheDocument()
  })

  it('returns to sign-in when the session expires, then reopens the job', async () => {
    window.history.replaceState(null, '', `/#job=${JOB_ID}`)
    mockedApi.getJob
      .mockRejectedValueOnce(new ApiError(401, 'authentication required'))
      .mockResolvedValue(makeJob())
    mockedApi.login.mockResolvedValue(authenticatedSession)
    mockedApi.getSession.mockResolvedValue(authenticatedSession)
    render(<App />)
    expect(await screen.findByText(/session expired/i)).toBeInTheDocument()

    const user = userEvent.setup()
    await user.type(screen.getByLabelText(/username/i), 'admin')
    await user.type(screen.getByLabelText(/password/i), 'secret')
    await user.click(screen.getByRole('button', { name: /sign in/i }))
    expect(await screen.findByTestId('annotated-video')).toBeInTheDocument()
  })

  it('offers downloads and retries only packaging after it failed', async () => {
    window.history.replaceState(null, '', `/#job=${JOB_ID}`)
    mockedApi.getJob.mockResolvedValue(failedPackaging)
    await renderAuthenticatedApp()
    const retry = await screen.findByRole('button', { name: /retry packaging/i })
    expect(screen.getAllByRole('link', { name: /download/i })).toHaveLength(4)
    expect(screen.queryByTestId('annotated-video')).not.toBeInTheDocument()

    mockedApi.repackageJob.mockResolvedValue(
      makeJob({ status: 'queued', playback_available: false, results_available: false }),
    )
    mockedApi.getJob.mockResolvedValue(makeJob())
    fireEvent.click(retry)
    expect(await screen.findByTestId('annotated-video')).toBeInTheDocument()
    expect(mockedApi.repackageJob).toHaveBeenCalledExactlyOnceWith(JOB_ID)
    expect(mockedApi.createJob).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /retry packaging/i })).not.toBeInTheDocument()
  })

  it('shows why a packaging retry was refused', async () => {
    window.history.replaceState(null, '', `/#job=${JOB_ID}`)
    mockedApi.getJob.mockResolvedValue(failedPackaging)
    mockedApi.repackageJob.mockRejectedValue(new ApiError(503, 'too many active jobs'))
    await renderAuthenticatedApp()
    fireEvent.click(await screen.findByRole('button', { name: /retry packaging/i }))
    expect(await screen.findByText('too many active jobs')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /retry packaging/i })).toBeEnabled()
  })
})

const MAX_OVERSIZE = 100 * 1024 * 1024 + 1
