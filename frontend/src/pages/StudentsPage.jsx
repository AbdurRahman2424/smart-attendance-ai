import { useEffect, useState } from 'react'
import { api } from '../api'

function initials(name) {
  return name.split(' ').map((p) => p[0]).slice(0, 2).join('').toUpperCase()
}

export default function StudentsPage() {
  const [students, setStudents] = useState([])
  const [name, setName] = useState('')
  const [roll, setRoll] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)

  const load = () => api.students().then(setStudents).catch((e) => setError(e.message))
  useEffect(() => {
    load()
  }, [])

  async function add(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
    setNotice('')
    try {
      await api.createStudent({ name, roll_no: roll || null })
      setName('')
      setRoll('')
      load()
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function enroll(id, fileList) {
    if (!fileList?.length) return
    setError('')
    setNotice('')
    try {
      const res = await api.enroll(id, [...fileList])
      setNotice(`Stored ${res.templates_stored} template(s), skipped ${res.images_skipped}.`)
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  async function remove(id) {
    if (!confirm('Delete this student and all their biometric data?')) return
    try {
      await api.deleteStudent(id)
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <div className="stack">
      <h2>Students</h2>
      {error && <div className="banner error">{error}</div>}
      {notice && <div className="banner success">{notice}</div>}

      <form className="card stack" onSubmit={add}>
        <h3>Add student</h3>
        <div className="row" style={{ alignItems: 'flex-end' }}>
          <label style={{ flex: 2 }}>
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} required />
          </label>
          <label style={{ flex: 1 }}>
            Roll no
            <input value={roll} onChange={(e) => setRoll(e.target.value)} />
          </label>
        </div>
        <button className="btn primary" disabled={busy}>Add student</button>
      </form>

      {students.length === 0 && (
        <div className="card empty">
          <span className="big">👥</span>
          No students yet. Add one above, then enroll their photos.
        </div>
      )}

      {students.map((s) => (
        <div key={s.id} className="card stack">
          <div className="list-item">
            <div className="avatar">{initials(s.name)}</div>
            <div className="grow">
              <strong>{s.name}</strong>
              <span className="muted small">
                {s.roll_no ? `${s.roll_no} · ` : ''}{s.templates} template(s)
              </span>
            </div>
          </div>
          <div className="row">
            <label className="btn ghost" style={{ flex: 1 }}>
              Enroll photos
              <input
                type="file"
                accept="image/*"
                multiple
                hidden
                onChange={(e) => enroll(s.id, e.target.files)}
              />
            </label>
            <button className="btn danger" onClick={() => remove(s.id)}>Delete data</button>
          </div>
        </div>
      ))}
    </div>
  )
}
