import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

const api = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')
type Mode = 'mnist' | 'defect'
type Device = 'cpu' | 'cuda'
type Result = { prediction: number; label: string | number; mode: Mode; confidence: number; model_version: string; device: Device; latency_ms: number }
type Limits = { max_bytes: number; max_pixels: number }
type Health = { cuda_available: boolean; modes: Record<Mode, { ready: boolean; error: string }>; limits: Limits }
const defaultLimits: Limits = { max_bytes: 10485760, max_pixels: 25000000 }

function usePrediction(mode: Mode) {
  const [device, setDevice] = useState<Device>('cpu')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<Result | null>(null)
  const [timings, setTimings] = useState<Partial<Record<Device, number>>>({})
  const [error, setError] = useState('')
  const active = useRef<AbortController | null>(null)
  useEffect(() => () => active.current?.abort(), [])

  function reset() {
    active.current?.abort()
    active.current = null
    setLoading(false); setResult(null); setTimings({}); setError('')
  }

  async function submit(file: Blob, name: string) {
    if (active.current) return
    const controller = new AbortController()
    active.current = controller
    setLoading(true); setError(''); setResult(null)
    try {
      const form = new FormData()
      form.append('file', file, name); form.append('device', device); form.append('mode', mode)
      const response = await fetch(`${api}/predict`, { method: 'POST', body: form, signal: controller.signal })
      if (!response.ok) {
        const body = await response.json().catch(() => null)
        throw new Error(typeof body?.detail === 'string' ? body.detail : `Prediction failed (${response.status}).`)
      }
      const prediction = await response.json() as Result
      if (controller.signal.aborted) return
      if (prediction.mode !== mode || !Number.isFinite(prediction.confidence) || prediction.confidence < 0 || prediction.confidence > 1 || !Number.isFinite(prediction.latency_ms) || !['string', 'number'].includes(typeof prediction.label)) {
        throw new Error('The backend returned an invalid prediction.')
      }
      setResult(prediction)
      setTimings(previous => ({ ...previous, [device]: prediction.latency_ms }))
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Could not reach the backend.')
    } finally {
      if (active.current === controller) { active.current = null; setLoading(false) }
    }
  }
  return { device, setDevice, loading, result, timings, error, setError, reset, submit }
}
type PredictionState = ReturnType<typeof usePrediction>

function DeviceControl({ prediction, cudaAvailable }: { prediction: PredictionState; cudaAvailable: boolean }) {
  return <label className="device">Compute device <select value={prediction.device} disabled={prediction.loading} onChange={event => prediction.setDevice(event.target.value as Device)}>
    <option value="cpu">CPU</option><option value="cuda" disabled={!cudaAvailable}>GPU (CUDA){!cudaAvailable ? ' — unavailable' : ''}</option>
  </select></label>
}

function ResultPanel({ prediction, mode }: { prediction: PredictionState; mode: Mode }) {
  const { loading, result, timings, error } = prediction
  return <div className="result-panel"><span className="step">02 / RESULT</span><h2>Prediction</h2>
    <div className={`result ${mode === 'defect' ? 'defect-result' : ''}`} aria-live="polite" aria-busy={loading}>
      {loading ? <><span className="result-label">{mode === 'mnist' ? 'ANALYZING DRAWING' : 'CLASSIFYING IMAGE'}</span><span className="placeholder">···</span></> : result ? <>
        <span className="result-label">THE MODEL PREDICTS</span><strong>{mode === 'mnist' ? result.prediction : result.label}</strong>
        {mode === 'mnist' && String(result.label) !== String(result.prediction) && <small>Class: {result.label}</small>}
        <p className="confidence">{(result.confidence * 100).toFixed(1)}% <span>confidence</span></p>
        <small>Model version {result.model_version} · {result.device === 'cuda' ? 'GPU' : 'CPU'}</small>
      </> : <><span className="placeholder">?</span><p>Your prediction will<br />appear here.</p></>}
    </div>
    <div className="timings" aria-live="polite"><div className="timings-heading"><span className="step">INFERENCE TIME</span><span>Latest run on this {mode === 'mnist' ? 'drawing' : 'image'}</span></div>
      <div className="timing-grid">{(['cpu', 'cuda'] as const).map(item => <div className="timing" key={item}><span>{item === 'cpu' ? 'CPU' : 'GPU'}</span><strong>{timings[item] === undefined ? '—' : `${timings[item].toFixed(2)} ms`}</strong></div>)}</div>
      <p>Includes preprocessing and prediction; excludes model transfer. First runs may be slower.</p>
    </div>{error && <p className="error" role="alert">{error}</p>}
  </div>
}

type ModeProps = { ready: boolean; unavailable: string; cudaAvailable: boolean }
function DigitMode({ ready, unavailable, cudaAvailable }: ModeProps) {
  const prediction = usePrediction('mnist')
  const canvas = useRef<HTMLCanvasElement>(null)
  const drawing = useRef(false)
  const [hasInk, setHasInk] = useState(false)
  const [encoding, setEncoding] = useState(false)
  const loading = prediction.loading || encoding

  function clear() {
    const element = canvas.current
    if (!element) return
    const ctx = element.getContext('2d')!
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, element.width, element.height)
    drawing.current = false; setHasInk(false); prediction.reset()
  }
  useEffect(() => { clear() }, [])

  function point(event: PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    return { x: (event.clientX - rect.left) * event.currentTarget.width / rect.width, y: (event.clientY - rect.top) * event.currentTarget.height / rect.height }
  }
  function start(event: PointerEvent<HTMLCanvasElement>) {
    if (loading || (event.pointerType === 'mouse' && event.button !== 0)) return
    event.currentTarget.setPointerCapture(event.pointerId)
    drawing.current = true
    const ctx = event.currentTarget.getContext('2d')!
    const { x, y } = point(event)
    ctx.strokeStyle = '#fff'; ctx.fillStyle = '#fff'; ctx.lineWidth = 22; ctx.lineCap = 'round'; ctx.lineJoin = 'round'
    ctx.beginPath(); ctx.arc(x, y, 11, 0, Math.PI * 2); ctx.fill()
    ctx.beginPath(); ctx.moveTo(x, y)
    setHasInk(true); prediction.reset()
  }
  function move(event: PointerEvent<HTMLCanvasElement>) {
    if (!drawing.current) return
    const ctx = event.currentTarget.getContext('2d')!
    const { x, y } = point(event)
    ctx.lineTo(x, y); ctx.stroke()
  }
  function stop() { drawing.current = false }
  async function submit() {
    if (!canvas.current || !hasInk || loading) return
    drawing.current = false; setEncoding(true)
    try {
      const blob = await new Promise<Blob>((resolve, reject) => canvas.current!.toBlob(value => value ? resolve(value) : reject(new Error('Could not create the image.')), 'image/png'))
      await prediction.submit(blob, 'digit.png')
    } catch (cause) { prediction.setError(cause instanceof Error ? cause.message : 'Could not create the image.') }
    finally { setEncoding(false) }
  }
  return <><section className="intro"><p className="kicker">HANDWRITTEN DIGIT RECOGNITION</p><h1>Draw a digit.<br /><em>See what the model sees.</em></h1><p>Write a single digit from 0 to 9 in the canvas, then ask the model for its prediction.</p></section>
    <section className="workspace"><div className="drawing-panel"><div className="panel-heading"><div><span className="step">01 / INPUT</span><h2>Your drawing</h2></div><span className="hint">Use mouse or touch</span></div>
      <canvas ref={canvas} width={280} height={280} aria-label="Digit drawing canvas" onPointerDown={start} onPointerMove={move} onPointerUp={stop} onPointerCancel={stop} onLostPointerCapture={stop} />
      <DeviceControl prediction={prediction} cudaAvailable={cudaAvailable} />
      {!ready && <p className="error" role="status">{unavailable}</p>}
      <div className="actions"><button className="secondary" onClick={clear} disabled={loading}>Clear</button><button className="primary" onClick={submit} disabled={!ready || !hasInk || loading}>{loading ? 'Predicting…' : 'Predict digit'} <span>↗</span></button></div>
    </div><ResultPanel prediction={prediction} mode="mnist" /></section></>
}

function DefectMode({ ready, unavailable, cudaAvailable, limits }: ModeProps & { limits: Limits }) {
  const prediction = usePrediction('defect')
  const [candidate, setCandidate] = useState<File | null>(null)
  const [upload, setUpload] = useState<{ file: File; url: string } | null>(null)
  const [validating, setValidating] = useState(false)
  const [uploadError, setUploadError] = useState('')

  useEffect(() => {
    if (!candidate) return
    let active = true
    const url = URL.createObjectURL(candidate)
    const image = new Image()
    setValidating(true)
    async function validate() {
      try {
        if (candidate!.size === 0 || candidate!.size > limits.max_bytes) throw new Error(`Choose a nonempty image up to ${(limits.max_bytes / 1048576).toFixed(1)} MiB.`)
        if (!['image/png', 'image/jpeg'].includes(candidate!.type)) throw new Error('Choose a PNG or JPEG image.')
        const signature = new Uint8Array(await candidate!.slice(0, 8).arrayBuffer())
        const png = [137, 80, 78, 71, 13, 10, 26, 10].every((byte, index) => signature[index] === byte)
        const jpeg = signature[0] === 255 && signature[1] === 216 && signature[2] === 255
        if (!png && !jpeg) throw new Error('This file is not a PNG or JPEG image.')
        if (!active) return
        await new Promise<void>((resolve, reject) => {
          image.onload = () => resolve()
          image.onerror = () => reject(new Error('This image could not be opened. Choose another PNG or JPEG.'))
          image.src = url
        })
        if (image.naturalWidth * image.naturalHeight > limits.max_pixels) throw new Error(`Choose an image with at most ${limits.max_pixels.toLocaleString()} pixels.`)
        if (active) setUpload({ file: candidate!, url })
      } catch (cause) {
        if (active) setUploadError(cause instanceof Error ? cause.message : 'Invalid image.')
      } finally { if (active) setValidating(false) }
    }
    void validate()
    return () => { active = false; URL.revokeObjectURL(url) }
  }, [candidate, limits])

  function select(file: File | null) {
    prediction.reset(); setUpload(null); setUploadError(''); setValidating(false); setCandidate(file)
  }
  return <><section className="intro"><p className="kicker">DEFECT CLASSIFICATION</p><h1>Upload an image.<br /><em>Inspect with your model.</em></h1><p>Choose a product image to see its predicted class and the model’s confidence.</p></section>
    <section className="workspace"><div className="drawing-panel"><div className="panel-heading"><div><span className="step">01 / INPUT</span><h2>Your image</h2></div><span className="hint">PNG or JPEG</span></div>
      <div className="upload-preview" aria-busy={validating}>{upload ? <img src={upload.url} alt={`Selected image: ${upload.file.name}`} /> : <p>{validating ? 'Checking image…' : 'Choose an image to preview it here.'}</p>}</div>
      <label className="upload-label">{candidate ? 'Replace image' : 'Choose image'}<input type="file" accept="image/png,image/jpeg" onChange={event => { const file = event.target.files?.[0]; if (file) select(file); event.target.value = '' }} /></label>
      <p className="upload-help">PNG/JPEG · Up to {(limits.max_bytes / 1048576).toFixed(1)} MiB · {limits.max_pixels.toLocaleString()} pixels</p>
      {upload && <p className="filename">{upload.file.name}</p>}
      {uploadError && <p className="error" role="alert">{uploadError}</p>}
      <DeviceControl prediction={prediction} cudaAvailable={cudaAvailable} />
      {!ready && <p className="error" role="status">{unavailable}</p>}
      <div className="actions"><button className="secondary" disabled={!candidate} onClick={() => select(null)}>Remove</button><button className="primary" disabled={!ready || !upload || validating || prediction.loading} onClick={() => upload && prediction.submit(upload.file, upload.file.name)}>{prediction.loading ? 'Classifying…' : 'Classify image'} <span>↗</span></button></div>
    </div><ResultPanel prediction={prediction} mode="defect" /></section></>
}

function App() {
  const [mode, setMode] = useState<Mode>('mnist')
  const [health, setHealth] = useState<Health | null>(null)
  const [status, setStatus] = useState<'checking' | 'online' | 'offline'>('checking')
  const tabs = useRef<Partial<Record<Mode, HTMLButtonElement | null>>>({})
  useEffect(() => {
    const controller = new AbortController()
    fetch(`${api}/health`, { signal: controller.signal })
      .then(response => { if (!response.ok) throw new Error(); return response.json() })
      .then(data => { setHealth(data); setStatus('online') })
      .catch(() => { if (!controller.signal.aborted) setStatus('offline') })
    return () => controller.abort()
  }, [])
  function props(selected: Mode): ModeProps {
    return { ready: health?.modes[selected].ready === true, cudaAvailable: health?.cuda_available === true, unavailable: health?.modes[selected].error || (status === 'checking' ? 'Checking model availability…' : 'Backend unavailable. Start the API and reload this page.') }
  }
  return <main className="shell">
    <header><span className="eyebrow">VISION INFERENCE <span className="dot">/</span> {mode === 'mnist' ? 'MNIST' : 'DEFECTS'}</span><span className={`status ${status}`}><i />{status === 'checking' ? 'Checking connection' : status === 'online' ? 'Backend connected' : 'Backend unavailable'}</span></header>
    <div className="mode-tabs" role="tablist" aria-label="Prediction mode">{(['mnist', 'defect'] as const).map(item => <button key={item} ref={element => { tabs.current[item] = element }} id={`tab-${item}`} role="tab" aria-selected={mode === item} aria-controls={`panel-${item}`} tabIndex={mode === item ? 0 : -1} onClick={() => setMode(item)} onKeyDown={event => {
      if (['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
        event.preventDefault()
        const next = event.key === 'Home' ? 'mnist' : event.key === 'End' ? 'defect' : item === 'mnist' ? 'defect' : 'mnist'
        setMode(next); tabs.current[next]?.focus()
      }
    }}>{item === 'mnist' ? 'MNIST digits' : 'Defect classification'}</button>)}</div>
    <div id="panel-mnist" role="tabpanel" aria-labelledby="tab-mnist" hidden={mode !== 'mnist'}><DigitMode {...props('mnist')} /></div>
    <div id="panel-defect" role="tabpanel" aria-labelledby="tab-defect" hidden={mode !== 'defect'}><DefectMode {...props('defect')} limits={health?.limits || defaultLimits} /></div>
    <footer><span>POWERED BY YOUR REGISTERED MODELS</span><span>DRAW · UPLOAD · PREDICT</span></footer>
  </main>
}

createRoot(document.getElementById('root')!).render(<App />)
