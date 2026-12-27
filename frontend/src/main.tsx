import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import DemoApp from './DemoApp'
import { DEMO } from './api'
import './App.css'

const root = document.getElementById('root')
if (!root) {
  throw new Error('Root element #root was not found')
}

createRoot(root).render(
  <StrictMode>
    {DEMO ? <DemoApp /> : <App />}
  </StrictMode>,
)
