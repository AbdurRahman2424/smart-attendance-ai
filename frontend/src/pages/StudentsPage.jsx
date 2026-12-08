import { useEffect, useState } from 'react'
import { api } from '../api'

export default function StudentsPage() {
  const [students, setStudents] = useState([])
  const [name, setName] = useState('')
  const [roll, setRoll] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const load = () => api.students().then(setStudents).catch((e) => setError(e.message))
  useEffect(() => {
    load()
  }, [])

  async function add(e) {
    e.preventDefault()
    setBusy(true)
    setError('')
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
    try {
      const res = await api.enroll(id, [...fileList])
      alert(`Stored ${res.templates_stored} template(s), skipped ${res.images_skipped}`)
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
      {error && <p className="error">{error}</p>}
      <form className="card stack" onSubmit={add}>
        <h3>Add student</h3>
        <label>Name <input value={name} onChange={(e) => setName(e.target.value)} required /></label>
        <label>Roll no <input value={roll} onChange={(e) => setRoll(e.target.value)} /></label>
        <button className="btn primary" disabled={busy}>Add</button>
      </form>
      {students.map((s) => (
        <div key={s.id} className="card stack">
          <div className="row space">
            <strong>{s.name} {s.roll_no && <span className="muted">({s.roll_no})</span>}</strong>
            <span className="muted small">{s.templates} template(s)</span>
          </div>
          <label className="small">
            Enroll photos (10+, varied angles)
            <input type="file" accept="image/*" multiple onChange={(e) => enroll(s.id, e.target.files)} />
          </label>
          <button className="btn ghost danger" onClick={() => remove(s.id)}>Delete data</button>
        </div>
      ))}
      {students.length === 0 && <p className="muted">No students yet.</p>}
    </div>
  )
}
