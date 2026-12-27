import { useEffect, useState } from 'react'
import { getJob } from './api'
import ResultsPanel from './ResultsPanel'
import type { JobStatusResponse } from './types'
import { ApiError } from './types'

const REPOSITORY = 'https://github.com/amedeone03/roadvision'
const FOOTAGE =
  'https://commons.wikimedia.org/wiki/File:2020-04-16_%EC%9B%90%EC%A3%BC%EC%8B%9C_%EB%8F%84%EB%A1%9C%EC%A3%BC%ED%96%89.webm'

/** The public demo: the app's results page, opened on one saved analysis. */
export default function DemoApp() {
  const [job, setJob] = useState<JobStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    getJob('demo')
      .then((saved) => {
        if (!cancelled) {
          setJob(saved)
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(
            err instanceof ApiError
              ? err.message
              : 'The saved results could not be loaded.',
          )
        }
      })
    return () => {
      cancelled = true
    }
  }, [])

  return (
    <div className="page">
      <header className="hero">
        <p className="eyebrow">RoadVision demo</p>
        <h1>Experimental dashcam video analysis</h1>
        <p className="lede">
          RoadVision detects and tracks road users in dashcam video, relates them
          to the camera car’s lane, and marks moments when a vehicle appears to
          grow in the image.
        </p>
        <p className="message warning">
          These are saved results from one real run. Nothing is analyzed on this
          page. The full app adds sign-in, uploads and a job queue.
        </p>
        <nav className="demo-links" aria-label="Project links">
          <a href={REPOSITORY}>Source code</a>
          <a href={`${REPOSITORY}/blob/main/evaluation/argoverse_hd.md`}>
            Measured accuracy
          </a>
          <a href={`${REPOSITORY}#limitations`}>Limitations</a>
        </nav>
      </header>

      {error ? (
        <p className="message error" role="alert">
          {error}
        </p>
      ) : null}
      {!job && !error ? (
        <p className="muted" role="status">
          Loading the saved results…
        </p>
      ) : null}
      {job ? <ResultsPanel job={job} /> : null}

      <section className="notice" aria-labelledby="clip-title">
        <h2 id="clip-title">About this clip</h2>
        <ul>
          <li>
            The camera recorded a time-lapse, so traffic moves about six times
            faster than it really did. Vehicles also grow faster in the image,
            which affects the episodes.
          </li>
          <li>
            These 25 seconds were chosen because they contain episodes. They are an
            example, not a measure of accuracy.
          </li>
          <li>Number plates were blurred before the analysis.</li>
          <li>
            Footage: <a href={FOOTAGE}>drive through Wonju, South Korea</a> by
            Choi Kwang-mo, Wikimedia Commons, released under{' '}
            <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0 1.0</a>.
            Trimmed, blurred and annotated.
          </li>
        </ul>
      </section>

      <footer className="notice">
        Approach-evidence episodes are not validated collision warnings, near-miss
        labels, or physical time-to-collision estimates. Do not use RoadVision for
        driving-safety decisions.
      </footer>
    </div>
  )
}
