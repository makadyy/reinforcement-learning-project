import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import './index.css'
import App from './App'
import { SimProvider } from './stores/sim'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <SimProvider>
        <App />
      </SimProvider>
    </BrowserRouter>
  </StrictMode>,
)
