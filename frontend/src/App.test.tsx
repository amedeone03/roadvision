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
  VideoUploadResponse,
} from './types'

vi.mock('./api', async () => {
  const actual = await vi.importActual<typeof import('./api')>('./api')
  return {
    ...actual,
    uploadVideo: vi.fn(),
    createJob: vi.fn(),
    getJob: vi.fn(),
    getJobSummary: vi.fn(),
  }
})

const mockedApi = api as unknown as {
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

describe('RoadVision frontend', () => {
  beforeEach(() => {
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

  it('renders the initial page', () => {
    render(<App />)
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

  it('rejects non-mp4 files before upload', () => {
    render(<App />)
    chooseFile(makeFile('notes.txt', 128, 'text/plain'))

    expect(
      screen.getByText(/please choose an mp4 video/i),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('selected-file')).not.toBeInTheDocument()
    expect(mockedApi.uploadVideo).not.toHaveBeenCalled()
  })

  it('uploads a file, creates a job, and shows results after completion', async () => {
    const user = userEvent.setup()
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
      created_at: '2026-12-09T00:00:00+00:00',
    }
    const completed: JobStatusResponse = {
      job_id: created.job_id,
      video_id: created.video_id,
      status: 'completed',
      created_at: created.created_at,
      started_at: '2026-12-09T00:00:02+00:00',
      finished_at: '2026-12-09T00:00:10+00:00',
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

    render(<App />)
    chooseFile(makeFile('clip.mp4', 2048))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(await screen.findByTestId('annotated-video')).toHaveAttribute(
      'src',
      `/api/jobs/${created.job_id}/artifacts/playback.mp4`,
    )
    expect(screen.getAllByText('Completed').length).toBeGreaterThan(0)
    expect(await screen.findByTestId('summary-grid')).toHaveTextContent('40')
    expect(
      screen.getByRole('heading', { name: /approach-evidence episodes/i }),
    ).toBeInTheDocument()

    const downloads = screen.getAllByRole('link', { name: /download/i })
    expect(downloads).toHaveLength(4)
    expect(downloads[0]).toHaveAttribute(
      'href',
      `/api/jobs/${created.job_id}/artifacts/annotated.mp4?download=true`,
    )
    expect(downloads[1]).toHaveAttribute(
      'href',
      `/api/jobs/${created.job_id}/artifacts/observations.csv?download=true`,
    )

    expect(screen.getByTestId('results-job-id')).toHaveTextContent(created.job_id)
    expect(document.body.textContent).not.toContain('2026-12-09T00:00:10+00:00')
  })

  it('shows backend errors when upload fails', async () => {
    const user = userEvent.setup()
    mockedApi.uploadVideo.mockRejectedValue(
      new ApiError(413, 'Upload exceeds the maximum size of 100 MB.'),
    )

    render(<App />)
    chooseFile(makeFile('clip.mp4', 1024))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(
      await screen.findByText(/upload exceeds the maximum size of 100 mb/i),
    ).toBeInTheDocument()
    expect(screen.getByText('Failed')).toBeInTheDocument()
    expect(screen.queryByTestId('annotated-video')).not.toBeInTheDocument()
    expect(mockedApi.createJob).not.toHaveBeenCalled()
  })

  it('shows a failed job error and hides results', async () => {
    const user = userEvent.setup()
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
      created_at: '2026-12-09T00:00:00+00:00',
    })
    mockedApi.getJob.mockResolvedValue({
      job_id: '22222222-2222-2222-2222-222222222222',
      video_id: '11111111-1111-1111-1111-111111111111',
      status: 'failed',
      created_at: '2026-12-09T00:00:00+00:00',
      started_at: '2026-12-09T00:00:01+00:00',
      finished_at: '2026-12-09T00:00:02+00:00',
      error: 'roadvision exited with code 2: model weights missing',
      artifacts: [],
    })

    render(<App />)
    chooseFile(makeFile('clip.mp4', 1024))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(
      await screen.findByText(/model weights missing/i),
    ).toBeInTheDocument()
    expect(screen.queryByTestId('annotated-video')).not.toBeInTheDocument()
    expect(mockedApi.getJobSummary).not.toHaveBeenCalled()
  })

  it('shows a summary error when metadata cannot be loaded', async () => {
    const user = userEvent.setup()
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
      created_at: '2026-12-09T00:00:00+00:00',
    })
    mockedApi.getJob.mockResolvedValue({
      job_id: '22222222-2222-2222-2222-222222222222',
      video_id: '11111111-1111-1111-1111-111111111111',
      status: 'completed',
      created_at: '2026-12-09T00:00:00+00:00',
      started_at: '2026-12-09T00:00:01+00:00',
      finished_at: '2026-12-09T00:00:02+00:00',
      error: null,
      artifacts: [
        'annotated.mp4',
        'observations.csv',
        'events.csv',
        'metadata.json',
        'playback.mp4',
      ],
      playback_available: true,
    })
    mockedApi.getJobSummary.mockRejectedValue(
      new ApiError(422, 'metadata.json is missing or malformed'),
    )

    render(<App />)
    chooseFile(makeFile('clip.mp4', 1024))
    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    expect(
      await screen.findByText(/metadata.json is missing or malformed/i),
    ).toBeInTheDocument()
    expect(screen.getByTestId('annotated-video')).toBeInTheDocument()
  })
})
