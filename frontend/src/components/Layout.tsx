import { NavLink, Outlet } from 'react-router-dom'

export function Layout() {
  return (
    <div className="app-shell">
      <header className="topnav">
        <NavLink to="/" className="brand">
          Signal<span>Weaver</span>
        </NavLink>
        <nav className="nav-links">
          <NavLink
            to="/"
            end
            className={({ isActive }) => (isActive ? 'active' : undefined)}
          >
            Analyze
          </NavLink>
          <NavLink
            to="/search"
            className={({ isActive }) => (isActive ? 'active' : undefined)}
          >
            Search
          </NavLink>
        </nav>
      </header>
      <Outlet />
    </div>
  )
}
