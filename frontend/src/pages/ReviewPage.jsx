import { useEffect, useState } from 'react'
import { api } from '../api'

function CropImage({ itemId }) {
  const [src, setSrc] = useState('')
  useEffect(() => {
    let url = ''
    let cancelled = false
    ;(async () => {
      const headers = {}
      const key = localStorage.getItem('attendance_admin_key')
      if (key) headers['X-Admin-Key'] = key
      const res = await fetch(api.reviewCropUrl(itemId), { headers })
      if (!res.ok) return
      const blob = await res.blob()
      url = URL.createObjectURL(blob)
      if (!cancelled) setSrc(url)
      else URL.revokeObjectURL(url)
    })()
    return () => {
      cancelled = true
      if (url) URL.revokeObjectURL(url)
    }
  }, [itemId])
  return <img src={src} alt="flagged face" className="crop" />
}

export default function ReviewPage() {
  const [items, setItems] = useState([])
  const [students, setStudents] = useState([])
  const [choices, setChoices] = useState({})
  const [error, setError] = useState('')

  useEffect(() => {
    api.review().then(setItems).catch((e) => setError(e.message))
    api.students().then(setStudents).catch(() => {})
  }, [])

  async function resolve(id, action) {
    try {
      await api.resolveReview(id, action, action === 'confirm' ? Number(choices[id]) : null)
      setItems(items.filter((i) => i.id !== id))
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <div className="stack">
      <h2>Review queue</h2>
      <p className="muted small">Faces the system refused to decide. Confirm or dismiss each one.</p>
      {error && <div className="banner error">{error}</div>}
      {items.length === 0 && (
        <div className="card empty">
          <span className="big">✓</span>
          Nothing to review.
        </div>
      )}
      {items.map((item) => (
        <div key={item.id} className="card stack">
          <div className="review-head">
            <CropImage itemId={item.id} />
            <div className="stack" style={{ gap: 6 }}>
              <span className={`tag ${item.reason}`}>{item.reason}</span>
              <span className="muted small">
                score {item.confidence?.toFixed(2)} · margin {item.margin?.toFixed(2)}
              </span>
              <span className="muted small">{item.course} · {item.session_date}</span>
            </div>
          </div>
          {item.reason !== 'spoof' && (
            <select
              value={choices[item.id] ?? ''}
              onChange={(e) => setChoices({ ...choices, [item.id]: e.target.value })}
            >
              <option value="">Identify as…</option>
              {students.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}{s.roll_no ? ` (${s.roll_no})` : ''}
                </option>
              ))}
            </select>
          )}
          <div className="row">
            {item.reason !== 'spoof' && (
              <button className="btn primary" disabled={!choices[item.id]} onClick={() => resolve(item.id, 'confirm')}>
                Confirm
              </button>
            )}
            <button className="btn ghost" onClick={() => resolve(item.id, 'dismiss')}>
              Dismiss
            </button>
          </div>
        </div>
      ))}
    </div>
  )
}
