import { useEffect, useState } from 'react'
import { api } from '../api'

export default function RecordsPage() {
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10))
  const [course, setCourse] = useState('')
  const [records, setRecords] = useState([])
  const [classes, setClasses] = useState([])
  const [students, setStudents] = useState([])
  const [classStudents, setClassStudents] = useState(null)
  const [classId, setClassId] = useState('')
  const [studentId, setStudentId] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const loadRecords = () =>
    api.records(date, course).then(setRecords).catch((e) => setError(e.message))

  useEffect(() => {
    loadRecords()
  }, [date, course])

  useEffect(() => {
    api.classes().then((cs) => {
      setClasses(cs)
      if (cs.length > 0) setClassId((prev) => prev || String(cs[0].id))
    }).catch(() => {})
    api.students().then(setStudents).catch(() => {})
  }, [])

  useEffect(() => {
    if (!classId) { setClassStudents(null); return }
    api.classDetail(classId)
      .then((detail) => {
        setClassStudents(detail.students || [])
        setStudentId((prev) => ((detail.students || []).some((s) => String(s.id) === prev) ? prev : ''))
      })
      .catch(() => setClassStudents(null))
  }, [classId])

  async function manual(action) {
    setError('')
    setNotice('')
    if (!classId || !studentId) {
      setError('Pick a class and a student.')
      return
    }
    try {
      const res = await api.manualAttendance(classId, studentId, date, action)
      setNotice(`${res.student}: ${res.result} (${res.class}, ${res.date})`)
      loadRecords()
    } catch (e) {
      setError(e.message)
    }
  }

  async function remove(id) {
    if (!confirm('Delete this attendance record?')) return
    try {
      await api.deleteRecord(id)
      loadRecords()
    } catch (e) {
      setError(e.message)
    }
  }

  async function downloadCsv() {
    setError('')
    try {
      const headers = {}
      const key = localStorage.getItem('attendance_admin_key')
      if (key) headers['X-Admin-Key'] = key
      const res = await fetch(api.exportUrl(date, course), { headers })
      if (!res.ok) throw new Error('CSV export failed')
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `attendance_${date}.csv`
      a.click()
      URL.revokeObjectURL(url)
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <div className="stack">
      <h2>Records</h2>
      {error && <div className="banner error">{error}</div>}
      {notice && <div className="banner success">{notice}</div>}
      <div className="row">
        <input type="date" value={date} onChange={(e) => setDate(e.target.value)} style={{ flex: 1 }} />
        <input
          placeholder="Course code (optional)"
          value={course}
          onChange={(e) => setCourse(e.target.value)}
          style={{ flex: 1 }}
        />
      </div>
      <button type="button" className="btn primary" onClick={downloadCsv}>Download CSV</button>

      <div className="card stack">
        <h3>Manual correction</h3>
        <p className="muted small">Teacher override for {date}. Also used to fix a wrongly marked student. Only students enrolled in the selected class can be marked.</p>
        <div className="row">
          <select value={classId} onChange={(e) => setClassId(e.target.value)} style={{ flex: 1 }}>
            {classes.length === 0 && <option value="">No classes</option>}
            {classes.map((c) => <option key={c.id} value={c.id}>{c.name} ({c.code})</option>)}
          </select>
          <select value={studentId} onChange={(e) => setStudentId(e.target.value)} style={{ flex: 1 }}>
            <option value="">Student…</option>
            {(classStudents ?? students).map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </div>
        <div className="row">
          <button className="btn" onClick={() => manual('mark')}>Mark present</button>
          <button className="btn ghost danger" onClick={() => manual('unmark')}>Remove mark</button>
        </div>
      </div>

      <div className="card">
        {records.length === 0 && (
          <div className="empty">
            <span className="big">📄</span>
            No records for this day.
          </div>
        )}
        {records.length > 0 && (
          <table>
            <thead>
              <tr><th>Name</th><th>Course</th><th>Time</th><th>Conf.</th><th>Status</th><th /></tr>
            </thead>
            <tbody>
              {records.map((r) => (
                <tr key={r.id}>
                  <td>{r.name}</td>
                  <td>{r.course}</td>
                  <td>{new Date(r.marked_at).toLocaleTimeString()}</td>
                  <td>{r.confidence != null ? r.confidence.toFixed(2) : '—'}</td>
                  <td><span className={`status-badge ${r.status}`}>{r.status}</span></td>
                  <td>
                    <button className="btn ghost danger" onClick={() => remove(r.id)} aria-label="delete record">✕</button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
