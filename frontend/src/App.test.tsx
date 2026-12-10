import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import * as api from './api'
import { ApiError } from './types'
import type {
  JobCreateResponse,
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
})

const MAX_OVERSIZE = 100 * 1024 * 1024 + 1
