// Thin fetch wrapper. In dev, Vite proxies /api to the FastAPI server.
const BASE = import.meta.env.VITE_API_BASE ?? ''

async function request(path, options = {}) {
  const headers = { ...(options.headers || {}) }
  const adminKey = localStorage.getItem('attendance_admin_key')
  if (adminKey) headers['X-Admin-Key'] = adminKey
  const res = await fetch(`${BASE}${path}`, { ...options, headers })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* non-JSON error body */
    }
    throw new Error(detail)
  }
  const ct = res.headers.get('content-type') ?? ''
  return ct.includes('application/json') ? res.json() : res
}

export const api = {
  health: () => request('/api/health'),
  stats: () => request('/api/stats'),

  students: () => request('/api/students'),
  createStudent: (data) =>
    request('/api/students', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  deleteStudent: (id) => request(`/api/students/${id}`, { method: 'DELETE' }),
  enroll: (id, files) => {
    const fd = new FormData()
    for (const f of files) fd.append('files', f)
    return request(`/api/students/${id}/enroll`, { method: 'POST', body: fd })
  },

  classes: () => request('/api/classes'),
  createClass: (data) =>
    request('/api/classes', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data),
    }),
  classDetail: (id) => request(`/api/classes/${id}`),
  enrollInClass: (id, studentIds) =>
    request(`/api/classes/${id}/students`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ student_ids: studentIds }),
    }),
  removeFromClass: (id, studentId) =>
    request(`/api/classes/${id}/students/${studentId}`, { method: 'DELETE' }),
  deleteClass: (id) => request(`/api/classes/${id}`, { method: 'DELETE' }),

  markSession: (classId, date, files) => {
    const fd = new FormData()
    fd.append('class_id', classId)
    fd.append('session_date', date)
    for (const f of files) fd.append('files', f)
    return request('/api/attendance/session', { method: 'POST', body: fd })
  },
  records: (date, course) =>
    request(`/api/attendance?date=${encodeURIComponent(date)}&course=${encodeURIComponent(course)}`),
  manualAttendance: (classId, studentId, date, action) =>
    request('/api/attendance/manual', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        class_id: Number(classId),
        student_id: Number(studentId),
        session_date: date,
        action,
      }),
    }),
  deleteRecord: (id) => request(`/api/attendance/${id}`, { method: 'DELETE' }),
  review: () => request('/api/attendance/review'),
  resolveReview: (id, action, studentId) =>
    request(`/api/attendance/review/${id}/resolve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action, student_id: studentId ?? null }),
    }),
  exportUrl: (date, course) =>
    `${BASE}/api/attendance/export.csv?date=${encodeURIComponent(date)}&course=${encodeURIComponent(course)}`,
  reviewCropUrl: (id) => `${BASE}/api/attendance/review/${id}/crop`,
}
