import { NavLink, Route, Routes } from "react-router-dom";
import Inspect from "./pages/Inspect.jsx";
import History from "./pages/History.jsx";
import Dashboard from "./pages/Dashboard.jsx";

export default function App() {
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <svg viewBox="0 0 32 32" aria-hidden="true">
            <circle cx="16" cy="16" r="9" />
            <path d="M16 3v6M16 23v6M3 16h6M23 16h6" />
          </svg>
          <span>Visual Anomaly Inspector</span>
        </div>
        <nav aria-label="Main">
          <NavLink to="/" end>Inspect</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/dashboard">Dashboard</NavLink>
        </nav>
      </header>
      <main className="page">
        <Routes>
          <Route path="/" element={<Inspect />} />
          <Route path="/history" element={<History />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="*" element={<p className="empty">This page doesn't exist.</p>} />
        </Routes>
      </main>
    </div>
  );
}
