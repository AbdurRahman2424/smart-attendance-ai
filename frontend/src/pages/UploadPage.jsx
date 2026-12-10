import { useEffect, useState } from 'react'
import { api } from '../api'

export default function UploadPage() {
  const [course, setCourse] = useState('')
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10))
  const [files, setFiles] = useState([])
  const [previews, setPreviews] = useState([])
  const [busy, setBusy] = useState(false)
  const [summary, setSummary] = useState(null)
  const [error, setError] = useState('')
  const [stats, setStats] = useState(null)
  const [health, setHealth] = useState(null)

  useEffect(() => {
    api.stats().then(setStats).catch(() => {})
    api.health().then(setHealth).catch(() => {})
  }, [])

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f))
    setPreviews(urls)
    return () => urls.forEach((u) => URL.revokeObjectURL(u))
  }, [files])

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

      <form className="card stack" onSubmit={submit}>
        <h2>Mark attendance</h2>
        <p className="muted small">Upload 2-3 photos of the class. Enrolled students are marked automatically.</p>

        <label>
          Course
          <input value={course} onChange={(e) => setCourse(e.target.value)} placeholder="AI - A" required />
        </label>
        <label>
          Date
          <input type="date" value={date} onChange={(e) => setDate(e.target.value)} />
        </label>
        <label>
          Class photos
          <input
            type="file"
            accept="image/*"
            multiple
            capture="environment"
            onChange={(e) => setFiles([...e.target.files])}
            required
          />
        </label>

        {previews.length > 0 && (
          <div className="preview-grid">
            {previews.map((url) => <img key={url} src={url} alt="selected class photo" />)}
          </div>
        )}

        <button className="btn primary" disabled={busy}>
          {busy ? (<><span className="spinner" /> Processing…</>) : 'Mark attendance'}
        </button>
      </form>

      {error && <div className="banner error">{error}</div>}

      {summary && (
        <div className="card stack">
          <div className="row space">
            <h3>Session result</h3>
            <span className="muted small">{summary.course} · {summary.session_date}</span>
          </div>
          <p className="muted small">
            {summary.photos} photo(s) · {summary.faces_seen} faces seen
          </p>
          <div>
            <p className="small muted">Marked</p>
            <div className="chips">
              {summary.marked.length === 0 && <span className="muted small">none</span>}
              {summary.marked.map((n) => <span key={n} className="chip">{n}</span>)}
            </div>
          </div>
          {summary.already_marked.length > 0 && (
            <div>
              <p className="small muted">Already marked</p>
              <div className="chips">
                {summary.already_marked.map((n) => <span key={n} className="chip gray">{n}</span>)}
              </div>
            </div>
          )}
          {summary.absent?.length > 0 && (
            <div>
              <p className="small muted">Absent (not detected)</p>
              <div className="chips">
                {summary.absent.map((n) => <span key={n} className="chip gray">{n}</span>)}
              </div>
            </div>
          )}
          <div className="chips">
            <span className="chip amber">flagged: {summary.flagged}</span>
            <span className="chip gray">unknown: {summary.unknown}</span>
            <span className="chip gray">spoof: {summary.spoofs}</span>
          </div>
          {summary.previews?.map((pv, i) => (
            <div key={i} className="stack" style={{ gap: 6 }}>
              <img src={pv.annotated} alt={`annotated class photo ${i + 1}`} className="annotated" />
              <div className="chips">
                {pv.faces.map((f, j) => (
                  <span
                    key={j}
                    className={
                      'chip ' +
                      (f.decision === 'match' ? '' : f.decision === 'ambiguous' ? 'amber' : 'gray')
                    }
                  >
                    {f.label} {Math.round(f.confidence * 100)}%
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {health && (
        <p className="muted small" style={{ textAlign: 'center' }}>
          {health.detector} + {health.embedder} · liveness {health.liveness_enabled ? 'on' : 'off'}
        </p>
      )}
    </div>
  )
}
