import { useState } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import UploadPage from './pages/UploadPage'
import ReviewPage from './pages/ReviewPage'
import StudentsPage from './pages/StudentsPage'
import RecordsPage from './pages/RecordsPage'
import ClassesPage from './pages/ClassesPage'

const icons = {
  camera: (
    <>
      <path d="M4 8h3l2-3h6l2 3h3v11H4z" />
      <circle cx="12" cy="13" r="3.5" />
    </>
  ),
  review: (
    <>
      <circle cx="11" cy="11" r="7" />
      <path d="m16.5 16.5 4 4" />
    </>
  ),
  users: (
    <>
      <circle cx="9" cy="8" r="3.5" />
      <path d="M3 20c0-3.3 2.7-6 6-6s6 2.7 6 6" />
      <path d="M16 4.5a3.5 3.5 0 0 1 0 7M21 20c0-2.8-2-5.2-4.5-5.8" />
    </>
  ),
  records: (
    <>
      <path d="M4 20V6a2 2 0 0 1 2-2h9l5 5v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2z" />
      <path d="M14 4v6h6" />
      <path d="M8 14h8M8 17h5" />
    </>
  ),
  classes: (
    <>
      <path d="M3 21h18" />
      <path d="M5 21V8l7-4 7 4v13" />
      <path d="M9 21v-6h6v6" />
    </>
  ),
}

function Icon({ name }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {icons[name]}
    </svg>
  )
}

const tabs = [
  { to: '/', label: 'Mark', icon: 'camera' },
  { to: '/classes', label: 'Classes', icon: 'classes' },
  { to: '/students', label: 'Students', icon: 'users' },
  { to: '/review', label: 'Review', icon: 'review' },
  { to: '/records', label: 'Records', icon: 'records' },
]

export default function App() {
  const [hasKey, setHasKey] = useState(() => Boolean(localStorage.getItem('attendance_admin_key')))

  function editAdminKey() {
    const current = localStorage.getItem('attendance_admin_key') || ''
    const next = prompt('Admin API key (leave blank to clear). Only needed if the server has ATT_ADMIN_API_KEY set.', current)
    if (next === null) return
    if (next.trim()) localStorage.setItem('attendance_admin_key', next.trim())
    else localStorage.removeItem('attendance_admin_key')
    setHasKey(Boolean(next.trim()))
    window.location.reload()
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand-dot" />
        <h1>Smart Attendance</h1>
        <div className="spacer" />
        <button type="button" className="btn ghost pill-button" onClick={editAdminKey}>
          {hasKey ? 'Admin key ✓' : 'Admin key'}
        </button>
        <span className="pill">online</span>
      </header>
      <main className="content">
        <Routes>
          <Route path="/" element={<UploadPage />} />
          <Route path="/classes" element={<ClassesPage />} />
          <Route path="/review" element={<ReviewPage />} />
          <Route path="/students" element={<StudentsPage />} />
          <Route path="/records" element={<RecordsPage />} />
        </Routes>
      </main>
      <nav className="tabbar">
        {tabs.map((t) => (
          <NavLink
            key={t.to}
            to={t.to}
            end={t.to === '/'}
            className={({ isActive }) => 'tab' + (isActive ? ' active' : '')}
          >
            <Icon name={t.icon} />
            <span>{t.label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
