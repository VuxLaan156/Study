import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { ImageUpload } from './home.jsx'

beforeEach(() => {
  URL.createObjectURL = vi.fn(() => 'blob:leaf')
  URL.revokeObjectURL = vi.fn()
})
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks() })
const upload = (file = new File(['leaf'], 'leaf.png', { type: 'image/png' })) => {
  fireEvent.change(document.querySelector('input[type=file]'), { target: { files: [file] } })
}
describe('classification upload', () => {
  it('uploads multipart data and displays backend percentage without multiplying it', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ predicted_class: 'Potato___healthy', confidence: 98.25 }) })
    vi.stubGlobal('fetch', fetchMock)
    render(<ImageUpload />)
    upload()
    await screen.findByText('Confidence: 98.25%')
    expect(fetchMock.mock.calls[0][0]).toBe('/api/predict')
    expect(fetchMock.mock.calls[0][1].body.get('file').name).toBe('leaf.png')
    fireEvent.click(screen.getByRole('button', { name: 'Clear' }))
    expect(screen.queryByText('Confidence: 98.25%')).toBeNull()
    expect(URL.revokeObjectURL).toHaveBeenCalled()
  })
  it('rejects unsupported uploads before sending requests', () => {
    const fetchMock = vi.fn()
    vi.stubGlobal('fetch', fetchMock)
    render(<ImageUpload />)
    upload(new File(['bad'], 'bad.txt', { type: 'text/plain' }))
    expect(screen.getByRole('alert').textContent).toContain('Choose a JPEG')
    expect(fetchMock).not.toHaveBeenCalled()
  })
  it('shows backend errors and allows recovery', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 400, json: async () => ({ detail: 'Invalid image file' }) }))
    render(<ImageUpload />)
    upload()
    await screen.findByText('Invalid image file')
    expect(screen.queryByText('Processing leaf image…')).toBeNull()
  })
  it('ignores a response after cancellation', async () => {
    let resolve
    vi.stubGlobal('fetch', vi.fn(() => new Promise((done) => { resolve = done })))
    render(<ImageUpload />)
    upload()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    resolve({ ok: true, json: async () => ({ predicted_class: 'late', confidence: 99 }) })
    await waitFor(() => expect(screen.queryByText('Confidence: 99.00%')).toBeNull())
    expect(screen.queryByAltText('Selected plant leaf')).toBeNull()
  })
})
