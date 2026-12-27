import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import EpisodeReview from './EpisodeReview'
import { getJobEvents } from './api'
import { formatVideoTime } from './format'
import { ApiError } from './types'
import type { ApproachEvidenceEpisode } from './types'

vi.mock('./api', () => ({ getJobEvents: vi.fn() }))
const mockedGetJobEvents = vi.mocked(getJobEvents)
const play = vi.fn(() => Promise.resolve())

function episode(
  track_id: number,
  vehicle_type: string | null,
  start_seconds: number,
): ApproachEvidenceEpisode {
  return {
    track_id,
    vehicle_type,
    start_seconds,
    end_seconds: start_seconds + 0.3,
    start_frame: start_seconds * 10 + 1,
    end_frame: start_seconds * 10 + 3,
  }
}

function Harness() {
  const videoRef = useRef<HTMLVideoElement>(null)
  return (
    <>
      <video ref={videoRef} data-testid="video" />
      <EpisodeReview jobId="job" videoRef={videoRef} />
    </>
  )
}

async function renderEpisodes(events: ApproachEvidenceEpisode[]) {
  mockedGetJobEvents.mockResolvedValue({
    job_id: 'job',
    video_duration_seconds: 100,
    events,
  })
  render(<Harness />)
  await screen.findByRole('list')
  return screen.getByTestId('video') as HTMLVideoElement
}

const rows = () => within(screen.getByRole('list')).getAllByRole('button')
const marks = () => screen.getByTestId('timeline').querySelectorAll('button')

describe('EpisodeReview', () => {
  beforeEach(() => {
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockImplementation(play)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    play.mockClear()
  })

  it('plays from shortly before the episode chosen in the list', async () => {
    const video = await renderEpisodes([episode(2, 'car', 1), episode(7, 'truck', 50)])
    fireEvent.click(screen.getByRole('button', { name: /0:50\.0.*truck, track 7/i }))
    expect(video.currentTime).toBe(48.5)
    expect(play).toHaveBeenCalledOnce()
    expect(rows()[1]).toHaveAttribute('aria-current', 'true')

    fireEvent.click(rows()[0]) // Too close to the start for the full lead-in.
    expect(video.currentTime).toBe(0)
  })

  it('jumps from a timeline mark and moves the playhead', async () => {
    const video = await renderEpisodes([episode(7, 'truck', 50)])
    fireEvent.click(marks()[0])
    expect(video.currentTime).toBe(48.5)
    fireEvent.timeUpdate(video)
    const playhead = screen
      .getByTestId('timeline')
      .querySelector<HTMLElement>('.timeline-playhead')
    expect(playhead?.style.left).toBe('48.5%')
  })

  it('seeks to the clicked point of the timeline', async () => {
    const video = await renderEpisodes([episode(7, 'truck', 50)])
    const timeline = screen.getByTestId('timeline')
    vi.spyOn(timeline, 'getBoundingClientRect').mockReturnValue(
      new DOMRect(100, 0, 200, 30),
    )
    fireEvent.click(timeline, { clientX: 150 })
    expect(video.currentTime).toBe(25)
  })

  it('filters the list and the timeline together', async () => {
    await renderEpisodes([
      episode(2, 'car', 10),
      episode(3, 'car', 20),
      episode(7, 'truck', 30),
      episode(9, null, 40),
    ])
    const type = screen.getByLabelText(/vehicle type/i)
    const track = screen.getByLabelText(/tracked vehicle/i)

    fireEvent.change(type, { target: { value: 'car' } })
    expect(rows()).toHaveLength(2)
    expect(marks()).toHaveLength(2)
    expect(screen.getByText('Showing 2 of 4')).toBeInTheDocument()
    expect(within(track).queryByText('Track 7')).not.toBeInTheDocument()

    fireEvent.change(track, { target: { value: '3' } })
    expect(rows()).toHaveLength(1)

    // Track 3 is not a truck, so changing the type must clear that choice.
    fireEvent.change(type, { target: { value: 'truck' } })
    expect(rows()).toHaveLength(1)
    expect(rows()[0]).toHaveTextContent('Truck, track 7')

    fireEvent.change(type, { target: { value: 'unknown' } })
    expect(rows()[0]).toHaveTextContent('Unknown type, track 9')
  })

  it('explains an empty result and a failed request', async () => {
    mockedGetJobEvents.mockResolvedValue({
      job_id: 'job',
      video_duration_seconds: 100,
      events: [],
    })
    render(<Harness />)
    expect(await screen.findByText(/no episodes were recorded/i)).toBeInTheDocument()
    cleanup()

    mockedGetJobEvents.mockRejectedValue(new ApiError(422, 'events.csv is malformed'))
    render(<Harness />)
    expect(await screen.findByRole('alert')).toHaveTextContent('events.csv is malformed')
  })
})

describe('formatVideoTime', () => {
  it('shows minutes, seconds and tenths', () => {
    expect(formatVideoTime(0)).toBe('0:00.0')
    expect(formatVideoTime(2.3)).toBe('0:02.3')
    expect(formatVideoTime(59.99)).toBe('0:59.9')
    expect(formatVideoTime(64.5)).toBe('1:04.5')
  })
})
