import { NavLink, Route, Routes } from 'react-router-dom'
import UploadPage from './pages/UploadPage'
import ReviewPage from './pages/ReviewPage'
import StudentsPage from './pages/StudentsPage'
import RecordsPage from './pages/RecordsPage'

const tabs = [
  { to: '/', label: 'Mark', icon: '📸' },
  { to: '/review', label: 'Review', icon: '🔎' },
  { to: '/students', label: 'Students', icon: '👥' },
  { to: '/records', label: 'Records', icon: '📊' },
]

export default function App() {
  return (
    <div className="app">
      <header className="topbar">
        <h1>Smart Attendance</h1>
      </header>
      <main className="content">
        <Routes>
          <Route path="/" element={<UploadPage />} />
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
            <span className="tab-icon">{t.icon}</span>
            <span>{t.label}</span>
          </NavLink>
        ))}
      </nav>
    </div>
  )
}
