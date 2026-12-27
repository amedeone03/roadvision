import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import events from '../../demo/results/events.json?raw'
import job from '../../demo/results/job.json?raw'
import summary from '../../demo/results/summary.json?raw'

const SAVED: Record<string, string> = {
  './events.json': events,
  './job.json': job,
  './summary.json': summary,
}

/** Load the modules as `vite build --mode demo` does. */
async function loadDemo() {
  vi.resetModules()
  vi.stubEnv('MODE', 'demo')
  vi.stubEnv('BASE_URL', './')
  const api = await import('./api')
  const { default: DemoApp } = await import('./DemoApp')
  return { api, DemoApp }
}

describe('DemoApp', () => {
  afterEach(() => {
    cleanup()
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
    vi.resetModules()
  })

  it('shows the saved run using only static files', async () => {
    const requested: string[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => {
        requested.push(url)
        return new Response(SAVED[url])
      }),
    )
    const { DemoApp } = await loadDemo()
    render(<DemoApp />)

    expect(await screen.findByTestId('annotated-video')).toHaveAttribute(
      'src',
      './playback.mp4',
    )
    const count = JSON.parse(events).events.length
    expect(count).toBeGreaterThan(0)
    expect(
      await screen.findByText(`Showing ${count} of ${count}`),
    ).toBeInTheDocument()
    expect(await screen.findByTestId('summary-grid')).toHaveTextContent('yolo11s.pt')
    expect(requested.sort()).toEqual(['./events.json', './job.json', './summary.json'])
    expect(screen.getByText(/Nothing is analyzed on this\s+page/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /sign|upload/i })).toBeNull()
  })

  it('offers the same video file for playback and download', async () => {
    const { api } = await loadDemo()
    expect(api.artifactUrl('demo', 'annotated.mp4', { download: true })).toBe(
      './playback.mp4',
    )
    expect(api.artifactUrl('demo', 'events.csv')).toBe('./events.csv')
  })

  it('explains when the saved results cannot be loaded', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')))
    const { DemoApp } = await loadDemo()
    render(<DemoApp />)
    expect(await screen.findByRole('alert')).toHaveTextContent(
      'The saved results could not be loaded.',
    )
  })
})
