import { useEffect, useState } from 'react'
import { api } from '../api'

export default function ClassesPage() {
  const [classes, setClasses] = useState([])
  const [students, setStudents] = useState([])
  const [name, setName] = useState('')
  const [code, setCode] = useState('')
  const [details, setDetails] = useState({}) // class_id -> detail
  const [pick, setPick] = useState({})       // class_id -> student_id
  const [error, setError] = useState('')

  const load = () => {
    api.classes().then(setClasses).catch((e) => setError(e.message))
    api.students().then(setStudents).catch(() => {})
  }

  useEffect(() => {
    load()
  }, [])

  async function create(e) {
    e.preventDefault()
    setError('')
    try {
      await api.createClass({ name, code })
      setName('')
      setCode('')
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  async function manage(id) {
    if (details[id]) {
      const next = { ...details }
      delete next[id]
      setDetails(next)
      return
    }
    try {
      const d = await api.classDetail(id)
      setDetails({ ...details, [id]: d })
    } catch (e) {
      setError(e.message)
    }
  }

  async function enroll(id) {
    const sid = Number(pick[id])
    if (!sid) return
    setError('')
    try {
      await api.enrollInClass(id, [sid])
      setDetails({ ...details, [id]: await api.classDetail(id) })
      setPick({ ...pick, [id]: '' })
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  async function removeStudent(classId, studentId) {
    try {
      await api.removeFromClass(classId, studentId)
      setDetails({ ...details, [classId]: await api.classDetail(classId) })
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  async function removeClass(id) {
    if (!confirm('Delete this class? Attendance records stay.')) return
    try {
      await api.deleteClass(id)
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <div className="stack">
      <h2>Classes</h2>
      <p className="muted small">Attendance is only marked for students enrolled in the selected class.</p>
      {error && <div className="banner error">{error}</div>}

      <form className="card stack" onSubmit={create}>
        <h3>Create class</h3>
        <label>
          Class name
          <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Artificial Intelligence - A" required />
        </label>
        <label>
          Code
          <input value={code} onChange={(e) => setCode(e.target.value)} placeholder="AI-A" required />
        </label>
        <button className="btn primary">Create class</button>
      </form>

      {classes.length === 0 && (
        <div className="card empty">
          <span className="big">🏫</span>
          No classes yet. Create one above.
        </div>
      )}

      {classes.map((c) => {
        const detail = details[c.id]
        const enrolledIds = new Set((detail?.students ?? []).map((s) => s.id))
        const candidates = students.filter((s) => !enrolledIds.has(s.id))
        return (
          <div key={c.id} className="card stack">
            <div className="row space">
              <div>
                <strong>{c.name}</strong>
                <div className="muted small">{c.code} · {c.students} student(s)</div>
              </div>
              <button className="btn ghost" onClick={() => manage(c.id)}>
                {detail ? 'Close' : 'Manage'}
              </button>
            </div>

            {detail && (
              <div className="stack">
                {detail.students.length === 0 && <p className="muted small">No students enrolled yet.</p>}
                {detail.students.map((s) => (
                  <div key={s.id} className="list-item">
                    <div className="grow">
                      <strong>{s.name}</strong>
                      <span className="muted small">{s.roll_no || 'no roll no'}</span>
                    </div>
                    <button className="btn ghost danger" onClick={() => removeStudent(c.id, s.id)}>Remove</button>
                  </div>
                ))}
                <div className="row">
                  <select
                    value={pick[c.id] ?? ''}
                    onChange={(e) => setPick({ ...pick, [c.id]: e.target.value })}
                    style={{ flex: 2 }}
                  >
                    <option value="">Add student…</option>
                    {candidates.map((s) => (
                      <option key={s.id} value={s.id}>{s.name}</option>
                    ))}
                  </select>
                  <button className="btn" disabled={!pick[c.id]} onClick={() => enroll(c.id)}>Add</button>
                </div>
                <button className="btn danger" onClick={() => removeClass(c.id)}>Delete class</button>
              </div>
            )}
          </div>
        )
      })}
    </div>
  )
}
