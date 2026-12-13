import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import './prism/shared/arc/free/foundation.css'
import './style.css'
import './periods.css'
import './controls.css'
import './gpu.css'

createRoot(document.getElementById('root')!).render(<App />)
