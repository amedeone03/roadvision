import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createJob, logout, setCsrfToken } from './api'

function reply(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status })
}

const csrfRejection = () => reply(403, { detail: 'csrf validation failed' })
const freshToken = () => reply(200, { authenticated: false, username: null, csrf_token: 'new' })

describe('CSRF recovery across tabs', () => {
  const fetchMock = vi.fn()

  beforeEach(() => {
    fetchMock.mockReset()
    vi.stubGlobal('fetch', fetchMock)
    setCsrfToken('old')
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    setCsrfToken(null)
  })

  it('fetches a new token and repeats the request once', async () => {
    fetchMock
      .mockResolvedValueOnce(csrfRejection())
      .mockResolvedValueOnce(freshToken())
      .mockResolvedValueOnce(reply(202, { job_id: 'job' }))
    await expect(createJob('video')).resolves.toEqual({ job_id: 'job' })
    const tokens = fetchMock.mock.calls.map(([, init]) => init.headers.get('X-CSRF-Token'))
    expect(tokens).toEqual(['old', null, 'new'])
  })

  it('gives up after one repeat', async () => {
    fetchMock
      .mockResolvedValueOnce(csrfRejection())
      .mockResolvedValueOnce(freshToken())
      .mockResolvedValueOnce(csrfRejection())
    await expect(logout()).rejects.toMatchObject({ status: 403 })
    expect(fetchMock).toHaveBeenCalledTimes(3)
  })

  it('does not repeat a request rejected for another reason', async () => {
    fetchMock.mockResolvedValueOnce(reply(403, { detail: 'invalid request origin' }))
    await expect(createJob('video')).rejects.toMatchObject({ status: 403 })
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
})
