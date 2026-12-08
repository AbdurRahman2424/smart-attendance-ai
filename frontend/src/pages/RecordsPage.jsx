import { useEffect, useState } from 'react'
import { api } from '../api'

export default function RecordsPage() {
  const [date, setDate] = useState(new Date().toISOString().slice(0, 10))
  const [course, setCourse] = useState('')
  const [records, setRecords] = useState([])
  const [error, setError] = useState('')

  useEffect(() => {
    api.records(date, course).then(setRecords).catch((e) => setError(e.message))
  }, [date, course])

  return (
    <div className="stack">
      <h2>Records</h2>
      {error && <div className="banner error">{error}</div>}
      <div className="row">
        <input type="date" value={date} onChange={(e) => setDate(e.target.value)} style={{ flex: 1 }} />
        <input
          placeholder="Course (optional)"
          value={course}
          onChange={(e) => setCourse(e.target.value)}
          style={{ flex: 1 }}
        />
      </div>
      <a className="btn primary" href={api.exportUrl(date, course)}>Download CSV</a>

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
              <tr><th>Name</th><th>Course</th><th>Time</th><th>Conf.</th><th>Status</th></tr>
            </thead>
            <tbody>
              {records.map((r) => (
                <tr key={r.id}>
                  <td>{r.name}</td>
                  <td>{r.course}</td>
                  <td>{new Date(r.marked_at).toLocaleTimeString()}</td>
                  <td>{r.confidence?.toFixed(2)}</td>
                  <td><span className={`status-badge ${r.status}`}>{r.status}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  )
}
