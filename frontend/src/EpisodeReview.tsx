import { useEffect, useRef, useState } from 'react'
import type { MouseEvent, RefObject } from 'react'
import { getJobEvents } from './api'
import { formatVideoTime } from './format'
import type { ApproachEvidenceEpisode, JobEventsResponse } from './types'
import { ApiError } from './types'

/** Most episodes last under half a second, so playback starts a little earlier. */
export const LEAD_IN_SECONDS = 1.5

const ALL = 'all'
const UNKNOWN = 'unknown'

function typeOf(episode: ApproachEvidenceEpisode): string {
  return episode.vehicle_type ?? UNKNOWN
}

function typeLabel(type: string): string {
  return type === UNKNOWN
    ? 'Unknown type'
    : type.charAt(0).toUpperCase() + type.slice(1)
}

function keyOf(episode: ApproachEvidenceEpisode): string {
  return `${episode.track_id}-${episode.start_frame}`
}

type EpisodeReviewProps = {
  jobId: string
  videoRef: RefObject<HTMLVideoElement | null>
}

/** Timeline, filters and list of episodes. Mount with a key per job. */
export default function EpisodeReview({ jobId, videoRef }: EpisodeReviewProps) {
  const [data, setData] = useState<JobEventsResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [vehicleType, setVehicleType] = useState(ALL)
  const [track, setTrack] = useState(ALL)
  const [selected, setSelected] = useState<string | null>(null)
  const playheadRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    let cancelled = false
    getJobEvents(jobId)
      .then((payload) => {
        if (!cancelled) {
          setData(payload)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError ? err.message : 'Could not load the episodes.',
          )
        }
      })
    return () => {
      cancelled = true
    }
  }, [jobId])

  const duration = data?.video_duration_seconds ?? 0

  // Moved directly, because rendering the whole list on every tick is wasteful.
  useEffect(() => {
    const video = videoRef.current
    if (!video || duration <= 0) {
      return
    }
    const move = () => {
      if (playheadRef.current) {
        const share = Math.min(1, video.currentTime / duration)
        playheadRef.current.style.left = `${share * 100}%`
      }
    }
    move()
    video.addEventListener('timeupdate', move)
    video.addEventListener('seeking', move)
    return () => {
      video.removeEventListener('timeupdate', move)
      video.removeEventListener('seeking', move)
    }
  }, [videoRef, duration])

  function openEpisode(episode: ApproachEvidenceEpisode) {
    setSelected(keyOf(episode))
    const video = videoRef.current
    if (!video) {
      return
    }
    video.currentTime = Math.max(0, episode.start_seconds - LEAD_IN_SECONDS)
    video.scrollIntoView?.({ block: 'nearest' })
    // Browsers may refuse to start playback. The jump still worked.
    video.play()?.catch(() => {})
  }

  function seekTo(event: MouseEvent<HTMLDivElement>) {
    const box = event.currentTarget.getBoundingClientRect()
    if (videoRef.current && box.width > 0) {
      const share = (event.clientX - box.left) / box.width
      videoRef.current.currentTime = Math.min(1, Math.max(0, share)) * duration
    }
  }

  const episodes = data?.events ?? []
  const types = [...new Set(episodes.map(typeOf))].sort()
  const ofType = episodes.filter(
    (episode) => vehicleType === ALL || typeOf(episode) === vehicleType,
  )
  const tracks = [...new Set(ofType.map((episode) => episode.track_id))].sort(
    (a, b) => a - b,
  )
  const visible = ofType.filter(
    (episode) => track === ALL || String(episode.track_id) === track,
  )

  return (
    <section className="episodes" aria-labelledby="episodes-title">
      <h3 id="episodes-title">Approach-evidence episodes</h3>
      <p className="muted">
        Moments when a tracked vehicle in the camera car’s lane appeared to grow in
        the image. Choosing one plays the video from {LEAD_IN_SECONDS} seconds
        before it.
      </p>

      {error ? (
        <p className="message error" role="alert">
          {error}
        </p>
      ) : null}
      {!data && !error ? (
        <p className="muted" role="status">
          Loading episodes…
        </p>
      ) : null}
      {data && episodes.length === 0 ? (
        <p className="muted">No episodes were recorded for this video.</p>
      ) : null}

      {episodes.length > 0 ? (
        <>
          {duration > 0 ? (
            // A pointer shortcut. The list below does the same for keyboards and
            // screen readers, so it is hidden from them.
            <div aria-hidden="true">
              <div className="timeline" data-testid="timeline" onClick={seekTo}>
                {visible.map((episode) => (
                  <button
                    key={keyOf(episode)}
                    type="button"
                    tabIndex={-1}
                    className={`timeline-mark${
                      selected === keyOf(episode) ? ' selected' : ''
                    }`}
                    title={`${formatVideoTime(episode.start_seconds)} ${typeLabel(
                      typeOf(episode),
                    )}, track ${episode.track_id}`}
                    style={{
                      left: `min(${(episode.start_seconds / duration) * 100}%, 100% - 8px)`,
                      width: `${
                        ((episode.end_seconds - episode.start_seconds) / duration) * 100
                      }%`,
                    }}
                    onClick={(event) => {
                      event.stopPropagation()
                      openEpisode(episode)
                    }}
                  />
                ))}
                <div className="timeline-playhead" ref={playheadRef} />
              </div>
              <div className="timeline-scale muted">
                <span>{formatVideoTime(0)}</span>
                <span>{formatVideoTime(duration)}</span>
              </div>
            </div>
          ) : null}

          <div className="episode-filters">
            <label>
              Vehicle type
              <select
                value={vehicleType}
                onChange={(event) => {
                  setVehicleType(event.target.value)
                  setTrack(ALL)
                }}
              >
                <option value={ALL}>All types</option>
                {types.map((type) => (
                  <option key={type} value={type}>
                    {typeLabel(type)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Tracked vehicle
              <select value={track} onChange={(event) => setTrack(event.target.value)}>
                <option value={ALL}>All vehicles</option>
                {tracks.map((id) => (
                  <option key={id} value={id}>
                    Track {id}
                  </option>
                ))}
              </select>
            </label>
            <p className="muted" role="status">
              Showing {visible.length} of {episodes.length}
            </p>
          </div>

          <ul className="episode-list">
            {visible.map((episode) => (
              <li key={keyOf(episode)}>
                <button
                  type="button"
                  aria-current={selected === keyOf(episode) ? 'true' : undefined}
                  onClick={() => openEpisode(episode)}
                >
                  <span className="episode-time">
                    {formatVideoTime(episode.start_seconds)}
                  </span>
                  <span>
                    {typeLabel(typeOf(episode))}, track {episode.track_id}
                  </span>
                  <span className="muted">
                    {(episode.end_seconds - episode.start_seconds).toFixed(1)} s
                  </span>
                </button>
              </li>
            ))}
          </ul>
        </>
      ) : null}
    </section>
  )
}
