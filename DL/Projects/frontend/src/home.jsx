import { useEffect, useRef, useState } from 'react'
import { Alert, AppBar, Box, Button, Card, CardContent, CircularProgress, Container, Stack, Toolbar, Typography } from '@mui/material'
import background from './bg.png'

const MAX_SIZE = 10 * 1024 * 1024

export const ImageUpload = () => {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const request = useRef(null)
  const input = useRef(null)

  useEffect(() => {
    if (preview) return () => URL.revokeObjectURL(preview)
  }, [preview])
  useEffect(() => () => request.current?.abort(), [])

  const clear = () => {
    request.current?.abort()
    request.current = null
    setFile(null)
    setPreview('')
    setResult(null)
    setError('')
    setLoading(false)
    if (input.current) input.current.value = ''
  }

  const classify = async (selected) => {
    clear()
    if (!selected) return
    if (!['image/jpeg', 'image/png', 'image/webp', 'image/bmp'].includes(selected.type)) {
      setError('Choose a JPEG, PNG, WebP, or BMP image.')
      return
    }
    if (selected.size > MAX_SIZE) {
      setError('Choose an image smaller than 10 MB.')
      return
    }
    setPreview(URL.createObjectURL(selected))
    setFile(selected)
    setLoading(true)
    const controller = new AbortController()
    request.current = controller
    const timeout = setTimeout(() => controller.abort(), 60000)
    try {
      const body = new FormData()
      body.append('file', selected)
      const response = await fetch(import.meta.env.VITE_API_URL || '/api/predict', { method: 'POST', body, signal: controller.signal })
      const data = await response.json().catch(() => null)
      if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : `Classification failed (${response.status}). Check that FastAPI is running.`)
      if (typeof data?.predicted_class !== 'string' || !data.predicted_class || typeof data.confidence !== 'number' || !Number.isFinite(data.confidence) || data.confidence < 0 || data.confidence > 100) {
        throw new Error('The server returned an invalid classification response.')
      }
      if (request.current === controller) setResult(data)
    } catch (err) {
      if (request.current === controller) setError(err.name === 'AbortError' ? 'The request timed out. Please try again.' : err instanceof TypeError ? 'Cannot reach the server. Check that FastAPI is running and try again.' : err.message)
    } finally {
      clearTimeout(timeout)
      if (request.current === controller) {
        setLoading(false)
        request.current = null
      }
    }
  }

  return <Box sx={{ minHeight: '100vh', background: `linear-gradient(#0004, #0004), url(${background}) center / cover fixed` }}>
    <AppBar position="static" sx={{ bgcolor: '#315c3c' }}><Toolbar><Typography variant="h6" component="h1">Plant Disease Classification</Typography></Toolbar></AppBar>
    <Container maxWidth="sm" sx={{ py: { xs: 3, sm: 7 } }}>
      <Card sx={{ borderRadius: 3 }}><CardContent>
        <Stack spacing={3}>
          <Box><Typography variant="h5" component="h2">Check your plant leaf</Typography><Typography color="text.secondary">Upload a pepper, potato, or tomato leaf image for classification.</Typography></Box>
          <Box onDragOver={(event) => event.preventDefault()} onDrop={(event) => { event.preventDefault(); classify(event.dataTransfer.files[0]) }} sx={{ border: '2px dashed #75957c', borderRadius: 2, p: 3, textAlign: 'center' }}>
            <Button variant="contained" component="label" sx={{ bgcolor: '#315c3c' }}>Choose leaf image<input ref={input} hidden type="file" accept="image/jpeg,image/png,image/webp,image/bmp" onChange={(event) => classify(event.target.files?.[0])} /></Button>
            <Typography sx={{ mt: 1 }}>or drag and drop an image here</Typography><Typography variant="caption" color="text.secondary">JPEG, PNG, WebP, BMP - up to 10 MB</Typography>
          </Box>
          {preview && <Box component="img" src={preview} alt="Selected plant leaf" sx={{ width: '100%', maxHeight: 360, objectFit: 'contain', borderRadius: 2 }} />}
          {file && <Typography variant="body2" sx={{ overflowWrap: 'anywhere' }}>{file.name}</Typography>}
          {loading && <Stack role="status" direction="row" spacing={2} alignItems="center"><CircularProgress size={24} /><Typography>Processing leaf image...</Typography></Stack>}
          {error && <Alert severity="error">{error}</Alert>}
          {result && <Box role="status"><Typography color="text.secondary">Prediction</Typography><Typography variant="h6" sx={{ overflowWrap: 'anywhere' }}>{result.predicted_class.replace(/_+/g, ' ')}</Typography><Typography>Confidence: {result.confidence.toFixed(2)}%</Typography></Box>}
          {(file || error) && <Button variant="outlined" onClick={clear}>{loading ? 'Cancel' : 'Clear'}</Button>}
        </Stack>
      </CardContent></Card>
    </Container>
  </Box>
}


