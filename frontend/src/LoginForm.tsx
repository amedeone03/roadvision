import { useState } from 'react'
import type { FormEvent } from 'react'
import { login } from './api'
import { ApiError } from './types'

type LoginFormProps = {
  onSuccess: (username: string) => void
}

export default function LoginForm({ onSuccess }: LoginFormProps) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (loading) {
      return
    }
    setError(null)
    setLoading(true)
    try {
      const session = await login(username, password)
      if (!session.authenticated || !session.username) {
        setError('invalid credentials')
        return
      }
      onSuccess(session.username)
    } catch (err) {
      const message =
        err instanceof ApiError ? err.message : 'Sign-in failed. Try again.'
      // Keep a single generic message for auth failures.
      if (err instanceof ApiError && err.status === 401) {
        setError('invalid credentials')
      } else {
        setError(message)
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <section className="card login-card" aria-labelledby="login-title">
      <div className="card-header">
        <h2 id="login-title">Administrator sign-in</h2>
        <p>Private single-user demo. There is no public registration.</p>
      </div>
      <form className="login-form" onSubmit={onSubmit}>
        <label htmlFor="login-username">Username</label>
        <input
          id="login-username"
          name="username"
          autoComplete="username"
          value={username}
          onChange={(event) => setUsername(event.target.value)}
          disabled={loading}
          required
        />
        <label htmlFor="login-password">Password</label>
        <input
          id="login-password"
          name="password"
          type="password"
          autoComplete="current-password"
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          disabled={loading}
          required
        />
        {error ? (
          <p className="message error" role="alert">
            {error}
          </p>
        ) : null}
        <button type="submit" disabled={loading || !username || !password}>
          {loading ? 'Signing in…' : 'Sign in'}
        </button>
      </form>
    </section>
  )
}
