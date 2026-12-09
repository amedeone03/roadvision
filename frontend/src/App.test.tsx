import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import * as api from './api'
import { ApiError } from './types'
import type { JobCreateResponse, JobStatusResponse, VideoUploadResponse } from './types'

vi.mock('./api', () => ({
  uploadVideo: vi.fn(),
  createJob: vi.fn(),
  getJob: vi.fn(),
}))

const mockedApi = api as unknown as {
  uploadVideo: ReturnType<typeof vi.fn>
  createJob: ReturnType<typeof vi.fn>
  getJob: ReturnType<typeof vi.fn>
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

describe('RoadVision frontend', () => {
  beforeEach(() => {
    mockedApi.uploadVideo.mockReset()
    mockedApi.createJob.mockReset()
    mockedApi.getJob.mockReset()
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
      screen.getByText(/not a validated collision-warning system/i),
    ).toBeInTheDocument()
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

  it('uploads a file, creates a job, and stops polling on completion', async () => {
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
    const running: JobStatusResponse = {
      job_id: created.job_id,
      video_id: created.video_id,
      status: 'running',
      created_at: created.created_at,
      started_at: '2026-12-09T00:00:02+00:00',
      finished_at: null,
      error: null,
      artifacts: [],
    }
    const completed: JobStatusResponse = {
      ...running,
      status: 'completed',
      finished_at: '2026-12-09T00:00:10+00:00',
      artifacts: [
        'annotated.mp4',
        'observations.csv',
        'events.csv',
        'metadata.json',
      ],
    }

    mockedApi.uploadVideo.mockResolvedValue(uploaded)
    mockedApi.createJob.mockResolvedValue(created)
    mockedApi.getJob
      .mockResolvedValueOnce(running)
      .mockResolvedValueOnce(completed)

    render(<App />)
    chooseFile(makeFile('clip.mp4', 2048))
    expect(screen.getByTestId('selected-file')).toHaveTextContent('clip.mp4')

    await user.click(screen.getByRole('button', { name: /upload and analyze/i }))

    await waitFor(() => {
      expect(mockedApi.uploadVideo).toHaveBeenCalledTimes(1)
      expect(mockedApi.createJob).toHaveBeenCalledWith(uploaded.video_id)
    })

    expect(await screen.findByTestId('job-id')).toHaveTextContent(created.job_id)

    await waitFor(() => {
      expect(screen.getByText('Completed')).toBeInTheDocument()
    })

    expect(screen.getByText(/analysis completed/i)).toBeInTheDocument()

    const callsAfterCompletion = mockedApi.getJob.mock.calls.length
    await new Promise((resolve) => {
      window.setTimeout(resolve, 2200)
    })
    expect(mockedApi.getJob.mock.calls.length).toBe(callsAfterCompletion)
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
    expect(mockedApi.createJob).not.toHaveBeenCalled()
  })

  it('shows a failed job error from polling', async () => {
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
    expect(screen.getByText('Failed')).toBeInTheDocument()
  })
})
