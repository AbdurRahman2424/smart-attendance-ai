import { useEffect, useState } from 'react'
import { api } from '../api'

export default function UploadPage() {
  const [course, setCourse] = useState('')
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10))
  const [files, setFiles] = useState([])
  const [busy, setBusy] = useState(false)
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')
  const [stats, setStats] = useState(null)
  const [health, setHealth] = useState(null)

  useEffect(() => {
    api.stats().then(setStats).catch(() => {})
    api.health().then(setHealth).catch(() => {})
  }, [])

  async function submit(e) {
    e.preventDefault()
    setError('')
    setSummary(null)
    setBusy(true)
    try {
      const res = await api.markSession(course, date, files)
      setSummary(res)
      setFiles([])
      api.stats().then(setStats).catch(() => {})
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="stack">
      {stats && (
        <div className="stat-row">
          <div className="stat"><strong>{stats.students}</strong><span>students</span></div>
          <div className="stat"><strong>{stats.present_today}</strong><span>present today</span></div>
          <div className="stat"><strong>{stats.pending_review}</strong><span>to review</span></div>
        </div>
      )}
      {health && (
        <p className="muted small">
          Pipeline: {health.detector} + {health.embedder} · liveness {health.liveness_enabled ? 'on' : 'off'}
        </p>
      )}

      <form className="card stack" onSubmit={submit}>
        <h2>Mark attendance</h2>
        <label>
          Course
          <input value={course} onChange={(e) => setCourse(e.target.value)} placeholder="AI - A" required />
        </label>
        <label>
          Date
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} />
        </label>
        <label>
          Class photos (2–3)
          <input
            type="file"
            accept="image/*"
            multiple
            capture="environment"
            onChange={(e) => setFiles([...e.target.files])}
            required
          />
        </label>
        {files.length > 0 && <p className="muted small">{files.length} photo(s) selected</p>}
        <button className="btn primary" disabled={busy}>
          {busy ? 'Processing…' : 'Mark attendance'}
        </button>
      </form>

      {error && <p className="error">{error}</p>}

      {summary && (
        <div className="card stack">
          <h3>Session result</h3>
          <p className="muted small">
            {summary.photos} photo(s) · {summary.faces_seen} faces seen
          </p>
          <p><strong className="ok">Marked:</strong> {summary.marked.join(', ') || 'none'}</p>
          {summary.already_marked.length > 0 && (
            <p><strong>Already marked:</strong> {summary.already_marked.join(', ')}</p>
          )}
          <p>
            <strong className="warn">Flagged:</strong> {summary.flagged}{' '}
            <span className="muted small">(unknown {summary.unknown}, spoof {summary.spoofs})</span>
          </p>
        </div>
      )}
    </div>
  )
}
