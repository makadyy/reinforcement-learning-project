import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import './index.css'
import App from './App'
import { SimProvider } from './stores/sim'
import { OmniProvider } from './stores/omni'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <BrowserRouter>
      <SimProvider>
        <OmniProvider>
          <App />
        </OmniProvider>
      </SimProvider>
    </BrowserRouter>
  </StrictMode>,
)
