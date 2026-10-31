import React, { useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

function Icon({ name, ...props }) {
  const paths = {
    chevron: <path d="m6 9 6 6 6-6" />,
    arrow: <><path d="M4 12h16M15 7l5 5-5 5" /></>,
    copy: <><rect x="8" y="8" width="12" height="12" rx="2" /><path d="M16 8V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v11a1 1 0 0 0 1 1h4" /></>,
    close: <path d="m6 6 12 12M18 6 6 18" />,
    speaker: <><path d="m11 4-6 5H2v6h3l6 5V4ZM15 8a6 6 0 0 1 0 8M18 5a10 10 0 0 1 0 14" /></>,
    book: <><path d="M12 6v15M12 6C9 3 5 3 2 4v15c3-1 7-1 10 2 3-3 7-3 10-2V4c-3-1-7-1-10 2Z" /></>,
  };
  return <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>{paths[name]}</svg>;
}

function App() {
  const [text, setText] = useState('');
  const [result, setResult] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);
  const request = useRef(null);
  const input = useRef(null);

  function changeText(value) {
    request.current?.abort();
    request.current = null;
    setBusy(false);
    setText(value);
    setResult('');
    setError('');
    setCopied(false);
  }

  async function translate() {
    if (!text.trim() || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError('');
    setCopied(false);
    try {
      const response = await fetch(`${import.meta.env.VITE_API_URL || ''}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text.trim() }),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error('Không thể dịch lúc này. Vui lòng thử lại.');
      const data = await response.json();
      if (typeof data !== 'string') throw new Error('Phản hồi bản dịch không hợp lệ.');
      setResult(data);
    } catch (err) {
      if (err.name !== 'AbortError') setError(err instanceof TypeError
        ? 'Chưa kết nối được dịch vụ dịch. Vui lòng kiểm tra máy chủ và thử lại.' : err.message);
    } finally {
      if (request.current === controller) {
        setBusy(false);
        request.current = null;
      }
    }
  }

  async function copy() {
    try {
      await navigator.clipboard.writeText(result);
      setCopied(true);
    } catch {
      setError('Không thể sao chép. Bạn có thể chọn và sao chép văn bản trực tiếp.');
    }
  }

  function speak(value, lang) {
    if (!('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(value);
    utterance.lang = lang;
    window.speechSynthesis.speak(utterance);
  }

  return (
    <div className="page">
      <header className="header">
        <a className="brand" href="./" aria-label="Anh Việt — Trang chủ"><span className="brand-icon"><Icon name="book" /></span><span>anh<span className="brand-divider">/</span>việt<span className="brand-dot">.</span></span></a>
        <span className="header-note">Một ngôn ngữ mới. Một kết nối mới.</span>
      </header>

      <main>
        <div className="intro"><span className="eyebrow">ENGLISH → VIETNAMESE</span><h1>Hiểu nhau dễ hơn.</h1><p>Từ một câu ngắn đến những điều bạn muốn nói.</p></div>
        <section className="translator" aria-label="Dịch tiếng Anh sang tiếng Việt">
          <div className="language-row">
            <div className="language"><span>Tiếng Anh</span><span className="language-code">EN</span></div>
            <span className="direction" title="Dịch từ tiếng Anh sang tiếng Việt"><Icon name="arrow" /></span>
            <div className="language"><span>Tiếng Việt</span><span className="language-code">VI</span></div>
          </div>
          <div className="panel-row">
            <div className="input-panel panel">
              <label className="sr-only" htmlFor="source">Văn bản tiếng Anh</label>
              <textarea id="source" ref={input} value={text} onChange={e => changeText(e.target.value)} maxLength={3000} placeholder="Nhập văn bản tiếng Anh" spellCheck="false" onKeyDown={e => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); translate(); } }} />
              {text && <button className="icon-button clear" title="Xóa văn bản" aria-label="Xóa văn bản" onClick={() => { changeText(''); input.current?.focus(); }}><Icon name="close" /></button>}
              <div className="panel-footer"><button className="icon-button" aria-label="Nghe văn bản tiếng Anh" title="Nghe văn bản" disabled={!text || !('speechSynthesis' in window)} onClick={() => speak(text, 'en-US')}><Icon name="speaker" /></button><span className="count">{text.length.toLocaleString('vi-VN')} / 3.000</span></div>
            </div>
            <div className={`output-panel panel ${busy ? 'is-loading' : ''}`} aria-busy={busy}>
              <div className={`translation ${!result ? 'placeholder' : ''}`} aria-live="polite">{busy ? <span className="loading-label"><span className="spinner" />Đang dịch…</span> : result || 'Bản dịch'}</div>
              <div className="panel-footer"><button className="icon-button" aria-label="Nghe bản dịch tiếng Việt" title="Nghe bản dịch" disabled={!result || busy || !('speechSynthesis' in window)} onClick={() => speak(result, 'vi-VN')}><Icon name="speaker" /></button><button className="copy-button" disabled={!result || busy} onClick={copy}><Icon name="copy" /><span>{copied ? 'Đã sao chép' : 'Sao chép'}</span></button></div>
            </div>
          </div>
          <div className="actions"><span className="shortcut"><kbd>Ctrl</kbd> + <kbd>Enter</kbd><span> để dịch nhanh</span></span><button className="translate-button" disabled={!text.trim() || busy} onClick={translate}>{busy ? 'Đang dịch…' : 'Dịch văn bản'}<Icon name="arrow" /></button></div>
          {error && <p className="error" role="alert">{error}</p>}
        </section>
        <div className="small-note"><span className="note-line" />Một chút rõ ràng, nhiều điều gần gũi.<span className="note-line" /></div>
      </main>
      <footer className="site-footer"><span>English & Vietnamese</span></footer>
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
