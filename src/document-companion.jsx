import React, { useEffect, useRef, useState } from 'react';
const css = `.dc{font-family:Calibri,Arial,sans-serif;color:#000;background:#fff;border:1px solid #d6d6d2;border-radius:12px;padding:22px}.dc *{color:#000}.dc h2{font-size:25px;font-weight:650}.dc h3{font-size:18px;font-weight:650}.dc p{line-height:1.5}.dc .dc-muted{font-size:13px}.dc button,.dc select{border:1px solid #bcbcb8;border-radius:6px;padding:7px 10px;background:#fff;font-size:13px}.dc button:hover{background:#f0f0ed}.dc select{max-width:100%;text-overflow:ellipsis}.dc label{max-width:100%;min-width:0}.dc button:disabled{opacity:.5;cursor:wait}.dc input,.dc textarea{background:#fff;color:#000;border:1px solid #bcbcb8;border-radius:6px;padding:8px;width:100%;font-family:inherit}.dc textarea{min-height:150px}.dc .dc-bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}.dc .dc-panel{padding:14px;background:#f5f5f2;border:1px solid #ddd;margin:12px 0;border-radius:7px}.dc .dc-row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.35fr);border-top:1px solid #ddd}.dc .dc-source{padding:18px;background:#fafaf8;white-space:pre-wrap;overflow-wrap:anywhere}.dc .dc-explanation{padding:18px;min-width:0}.dc .dc-label{font-size:11px;letter-spacing:.07em;text-transform:uppercase;font-weight:bold;margin-bottom:6px}.dc summary{cursor:pointer}.dc .dc-row summary{list-style:none}.dc .dc-row summary:after{content:' +';font-weight:bold}.dc .dc-row details[open]>summary:after{content:' −'}.dc .dc-detail{margin-top:12px}.dc .dc-detail p{margin:5px 0 12px}.dc .dc-list{display:grid;gap:6px;max-height:220px;overflow:auto}.dc .dc-list button{text-align:left}.dc .dc-check{display:flex;align-items:center;gap:8px}.dc .dc-check input{width:auto}.dc .dc-error{border:1px solid #555;padding:12px;background:#f2f2ef}.dc .dc-head{display:flex;justify-content:space-between;gap:10px}.dc progress{width:100%;height:5px;accent-color:#555}.dc .dc-compare{display:grid;grid-template-columns:1fr 1fr;gap:12px}.dc .dc-compare pre{white-space:pre-wrap;font:inherit;max-height:450px;overflow:auto}@media(max-width:760px){.dc{padding:12px}.dc .dc-row,.dc .dc-compare{grid-template-columns:1fr}.dc .dc-source,.dc .dc-explanation{padding:12px}.dc h2{font-size:22px}}`;
export function DocumentCompanion({
  apiUrl = ''
}) {
  const [library, setLibrary] = useState([]),
    [models, setModels] = useState([]),
    [model, setModel] = useState('');
  const [selected, setSelected] = useState(() => localStorage.getItem('charlie.reader.selected') || ''),
    [data, setData] = useState(null),
    [pages, setPages] = useState([]);
  const [title, setTitle] = useState(''),
    [ticker, setTicker] = useState(''),
    [text, setText] = useState(''),
    [file, setFile] = useState(null);
  const [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [context, setContext] = useState(null),
    [useContext, setUseContext] = useState(false),
    [plan, setPlan] = useState(null);
  const [runId, setRunId] = useState(''),
    [query, setQuery] = useState(''),
    [keysOnly, setKeysOnly] = useState(false),
    [glossary, setGlossary] = useState([]),
    [comparison, setComparison] = useState(null);
  const [question, setQuestion] = useState(null),
    [questionText, setQuestionText] = useState('');
  const selection = useRef(selected);
  const event = useRef(null);
  const followupEvent = useRef(null);
  async function api(path, body) {
    const r = await fetch(apiUrl + '/api/document-companion' + path, {
      credentials: 'include',
      ...(body === undefined ? {} : {
        method: 'POST',
        ...(body instanceof FormData ? {
          body
        } : {
          headers: {
            'Content-Type': 'application/json'
          },
          body: JSON.stringify(body)
        })
      })
    });
    let j;
    try {
      j = await r.json();
    } catch {
      throw Error('Charlie is unavailable. Your current input remains here.');
    }
    if (!r.ok) throw Error(j.error || 'Request failed');
    return j;
  }
  async function action(fn) {
    if (busy) return;
    setBusy(true);
    setError('');
    try {
      await fn();
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  async function refreshLibrary() {
    const j = await api('');
    setLibrary(j.documents);
    setModels(j.models);
    setModel(m => m || j.defaultModel);
  }
  async function load(id, initial = false) {
    const j = await api('/' + id);
    if (selection.current !== id) return;
    setData(j);
    if (initial) {
      setPages(j.document.pages);
      setPlan(null);
      setUseContext(false);
      setContext(null);
      setRunId('');
    }
    return j;
  }
  useEffect(() => {
    refreshLibrary().catch(e => setError(e.message));
    api('/glossary').then(j => setGlossary(j.terms)).catch(() => {});
  }, []);
  useEffect(() => {
    selection.current = selected;
    setData(null);
    setComparison(null);
    setQuestion(null);
    event.current = null;
    if (selected) {
      localStorage.setItem('charlie.reader.selected', selected);
      load(selected, true).catch(e => setError(e.message));
    }
  }, [selected]);
  const runs = data?.runs || [];
  const readRuns = runs.filter(r => r.baseline.task === 'read');
  const run = readRuns.find(r => r.id === runId) || readRuns[0];
  const active = runs.some(r => ['queued', 'running'].includes(r.status) && !r.attention);
  useEffect(() => {
    if (!active || !selected) return;
    const timer = setInterval(() => load(selected).catch(e => setError(e.message)), 8000);
    return () => clearInterval(timer);
  }, [active, selected]);
  useEffect(() => {
    setPlan(null);
    event.current = null;
  }, [model, useContext]);
  async function stopRun(id) {
    const r = await fetch(apiUrl + '/api/summary-lab/' + id + '/stop', {
      method: 'POST',
      credentials: 'include'
    });
    if (!r.ok) throw Error('Could not stop this run. Refresh its status before trying again.');
    await load(selected);
  }
  const options = () => ({
    model,
    useContext,
    contextHash: context?.contextHash
  });
  async function upload() {
    let body;
    if (file) {
      body = new FormData();
      body.append('file', file);
      body.append('title', title);
      body.append('ticker', ticker);
    } else body = {
      title: title || 'Untitled document',
      ticker,
      text
    };
    const j = await api('', body);
    setSelected(j.id);
    setText('');
    setFile(null);
    await refreshLibrary();
  }
  async function downloadOriginal() {
    const r = await fetch(apiUrl + '/api/document-companion/' + selected + '/original', {
      credentials: 'include'
    });
    if (!r.ok) throw Error('Original download failed. Please try again.');
    const url = URL.createObjectURL(await r.blob());
    const a = document.createElement('a');
    a.href = url;
    a.download = data.document.filename || 'original';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }
  async function exportFile(fmt) {
    const printWindow = fmt === 'html' ? window.open('about:blank', '_blank') : null;
    if (fmt === 'html' && !printWindow) throw Error('Allow a new tab to open the print-ready view.');
    try {
      const r = await fetch(apiUrl + `/api/document-companion/${selected}/export/${fmt}?runId=${encodeURIComponent(run.id)}`, {
        credentials: 'include'
      });
      if (!r.ok) throw Error('Export failed. The saved reader remains available.');
      const url = URL.createObjectURL(await r.blob());
      if (printWindow) {
        printWindow.onload = () => {
          printWindow.focus();
          printWindow.print();
        };
        printWindow.location.href = url;
        setTimeout(() => URL.revokeObjectURL(url), 60000);
      } else {
        const a = document.createElement('a');
        a.href = url;
        a.download = 'Charlie-document-companion.docx';
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
      }
    } catch (e) {
      printWindow?.close();
      throw e;
    }
  }
  const explained = run?.state?.explanations || {};
  const units = (data?.units || []).filter(u => (!keysOnly || explained[u.id]?.importance === 'key') && (!query || (u.text + ' ' + JSON.stringify(explained[u.id] || {})).toLowerCase().includes(query.toLowerCase())));
  return <section className="dc"><style>{css}</style><div className="dc-head"><div><div className="dc-label">A reading companion for generalists</div><h2>Understand the document, passage by passage</h2><p>Keep the original in view. Unpack the language, background and possible investment relevance.</p></div></div>
 {error && <p role="alert" className="dc-error">{error}</p>}
 <details open={!selected}><summary>Import a document</summary><div className="dc-panel"><div className="dc-bar"><input aria-label="Document title" placeholder="Document title" value={title} onChange={e => setTitle(e.target.value)} /><input aria-label="Company ticker" placeholder="Ticker (optional)" value={ticker} onChange={e => setTicker(e.target.value.toUpperCase())} /></div><textarea aria-label="Source text" placeholder="Paste a transcript, note or article…" value={text} onChange={e => setText(e.target.value)} /><div className="dc-bar"><input type="file" accept=".pdf,.png,.jpg,.jpeg,.webp,.txt,.md" onChange={e => setFile(e.target.files[0] || null)} /><button disabled={busy || !text.trim() && !file} onClick={() => action(upload)}>Import & review text · no model cost</button></div><p className="dc-muted">PDF or screenshot extraction must be reviewed before explanation. Files stay private. If a file is selected, it supplies the source instead of the pasted text.</p></div></details>
 <div className="dc-bar"><label>Saved documents <select disabled={busy} aria-label="Saved documents" value={selected} onChange={e => setSelected(e.target.value)}><option value="">Choose a document</option>{library.map(d => <option key={d.id} value={d.id}>{d.ticker ? d.ticker + ' · ' : ''}{d.title}</option>)}</select></label><button disabled={busy} onClick={() => action(async () => {
        await refreshLibrary();
        if (selected) await load(selected);
      })}>Refresh</button></div>
 {data && <><h3>{data.document.title}</h3><p className="dc-muted">{data.document.ticker || 'No ticker'} · Imported {new Date(data.document.created_at).toLocaleDateString()} · {data.units.length} reading units. Headings and fragments are included. Coverage refers to reviewed text, not unreadable image regions.</p>
 {data.document.limitations.length > 0 && <details className="dc-panel"><summary>Extraction limitations</summary>{data.document.limitations.map((x, i) => <p key={i}>{String(x)}</p>)}</details>}
 {!data.document.reviewed ? <div className="dc-panel"><h3>Review the source before freezing it</h3><p>Correct extraction errors, especially numbers and multi-column reading order. The uploaded original is retained separately.</p>{data.document.filename && <button disabled={busy} onClick={() => action(downloadOriginal)}>Download original for comparison</button>}{pages.map((p, i) => <label key={i}>Page {p.page}<textarea value={p.text} onChange={e => setPages(v => v.map((x, n) => n === i ? {
            ...x,
            text: e.target.value
          } : x))} /></label>)}<button disabled={busy} onClick={() => action(async () => {
          await api('/' + selected + '/review', {
            pages,
            sourceHash: data.document.source_hash,
            confirmed: true
          });
          await load(selected, true);
          await refreshLibrary();
        })}>Confirm source text & freeze reading version</button></div> : <>
 <details className="dc-panel" open={!readRuns.length}><summary>Prepare explanations</summary><p>One primer plus a batch explanation of every reading unit. Routine passages stay compact; key passages open in full. Model background is educational, not independently verified research.</p><div className="dc-bar"><label>Model <select disabled={busy} value={model} onChange={e => setModel(e.target.value)}>{models.map(m => <option key={m.model} value={m.model}>{m.label || m.model}</option>)}</select></label>{data.document.ticker && <button disabled={busy} onClick={() => action(async () => setContext(await api('/' + selected + '/context')))}>Review saved Charlie thesis context</button>}</div>
 {context && <details open><summary>Dated saved context</summary><pre style={{
              whiteSpace: 'pre-wrap',
              font: 'inherit',
              maxHeight: 240,
              overflow: 'auto'
            }}>{context.context ? JSON.stringify(context.context, null, 2) : 'No saved thesis available.'}</pre>{context.context && <label className="dc-check"><input type="checkbox" checked={useContext} onChange={e => setUseContext(e.target.checked)} />Use this reviewed snapshot in the primer and explanations</label>}</details>}
 <button disabled={busy} onClick={() => action(async () => {
            setPlan(await api('/' + selected + '/plan', options()));
            event.current = crypto.randomUUID();
          })}>Preview processing & cost</button>
 {plan && <div className="dc-panel"><p><b>{plan.units} units · {plan.calls} model calls</b></p><p className="dc-muted">{plan.model} · {plan.outputTokenCeiling.toLocaleString()} maximum output tokens. {plan.planningCostUsd == null ? 'Price unavailable.' : 'Planning scenario: $' + plan.planningCostUsd.toFixed(2) + '.'} {plan.costLabel}</p><button disabled={busy || active} onClick={() => action(async () => {
              const j = await api('/' + selected + '/generate', {
                ...options(),
                planHash: plan.planHash,
                approved: true,
                eventId: event.current
              });
              setRunId(j.id);
              await load(selected);
            })}>Approve paid explanation</button><p className="dc-muted">Identical requests reuse the saved run. Uncertain paid calls are never automatically retried.</p></div>}</details>
 {run && <><div className="dc-bar"><select aria-label="Reading run" value={run.id} onChange={e => setRunId(e.target.value)}>{readRuns.map(r => <option key={r.id} value={r.id}>{r.model} · {r.status}</option>)}</select><button onClick={() => document.getElementById('reader-S1')?.scrollIntoView({
              behavior: 'smooth',
              block: 'start'
            })}>Jump to passages</button><button disabled={busy} onClick={() => action(() => exportFile('docx'))}>Word</button><button disabled={busy} onClick={() => action(() => exportFile('html'))}>Print / Save as PDF</button></div><p>{run.state.progress || run.status}</p>{['queued', 'running'].includes(run.status) && <div className="dc-bar"><button disabled={busy} onClick={() => action(() => stopRun(run.id))}>Stop further processing</button><span className="dc-muted">An in-flight call may still incur cost. Saved explanations remain available.</span></div>}{(run.error || run.attention) && <p className="dc-error">{run.error || 'No recent worker update. Saved explanations remain below. Do not submit duplicate paid work; this run needs reconciliation.'}</p>}{run.attention && run.status === 'queued' && <button disabled={busy} onClick={() => action(async () => {
            await api('/' + selected + '/dispatch', {
              runId: run.id
            });
            await load(selected);
          })}>Dispatch already approved queued work</button>}<p className="dc-muted">{Object.keys(explained).length} / {data.units.length} explained · Recorded cost: {run.state.uncertainCall || run.state.callUsage?.some(x => x.costUsd == null) ? 'incomplete; see usage ledger' : '$' + (run.state.callUsage || []).reduce((a, x) => a + (x.costUsd || 0), 0).toFixed(3)} · Not investor approval</p><progress max={data.units.length} value={Object.keys(explained).length} />
 {run.state.primer && <details className="dc-panel"><summary>Reading primer & dated Charlie context</summary>{[['business', 'Orientation'], ['howToRead', 'How to read this'], ['charlieContext', 'Charlie context'], ['limitations', 'Limits']].map(([k, l]) => run.state.primer[k] && <div key={k}><b>{l}</b><p>{run.state.primer[k]}</p></div>)}</details>}
 <div className="dc-bar"><input aria-label="Search reader" placeholder="Find a passage or term" value={query} onChange={e => setQuery(e.target.value)} /><label className="dc-check"><input type="checkbox" checked={keysOnly} onChange={e => setKeysOnly(e.target.checked)} />Key passages only</label></div><p className="dc-muted">Showing {units.length} of {data.units.length} reading units. Background and implications are model-generated interpretation. Original statements are not independently verified.</p>
 {units.map(u => {
            const e = explained[u.id];
            return <article className="dc-row" id={'reader-' + u.id} key={run.id + u.id}><div className="dc-source"><div className="dc-label">{u.id} · page {u.page} · Original</div>{u.text}</div><div className="dc-explanation">{e ? <details open={e.importance === 'key'}><summary><span className="dc-label">{e.importance === 'key' ? 'Key passage · ' : 'Routine · '}</span>{e.plain}</summary><div className="dc-detail">{[['context', 'Background · model knowledge'], ['implication', 'Possible investment relevance'], ['caveat', 'Limits / checks']].map(([k, l]) => e[k] && <div key={k}><div className="dc-label">{l}</div><p>{e[k]}</p></div>)}{e.terms.map(t => <p key={t.term}><b>{t.term}:</b> {t.definition} <button disabled={busy} onClick={() => action(async () => setGlossary((await api('/glossary', {
                        runId: run.id,
                        sentenceId: u.id,
                        term: t.term
                      })).terms))}>Save term</button></p>)}<div className="dc-bar"><button onClick={() => {
                        followupEvent.current = crypto.randomUUID();
                        setQuestion(u.id);
                        setQuestionText('Explain this more simply, with a short analogy. Preserve all numerical qualifications.');
                      }}>Simpler…</button><button onClick={() => {
                        followupEvent.current = crypto.randomUUID();
                        setQuestion(u.id);
                        setQuestionText('');
                      }}>Ask a follow-up…</button></div></div></details> : <p>Not yet explained.</p>}</div></article>;
          })}
 {question && <div className="dc-panel"><h3>Follow-up on {question}</h3><p className="dc-muted">One paid call on {run.model}, with this passage, its neighbors and the frozen context; up to 8,000 output tokens. This does not rewrite the saved explanation.</p><textarea aria-label="Follow-up question" value={questionText} onChange={e => {
              setQuestionText(e.target.value);
              followupEvent.current = crypto.randomUUID();
            }} /><div className="dc-bar"><button disabled={busy || !questionText.trim()} onClick={() => action(async () => {
                if (!followupEvent.current) followupEvent.current = crypto.randomUUID();
                await api('/' + selected + '/followup', {
                  runId: run.id,
                  sentenceId: question,
                  question: questionText,
                  eventId: followupEvent.current,
                  approved: true
                });
                followupEvent.current = null;
                setQuestion(null);
                await load(selected);
              })}>Approve paid follow-up</button><button onClick={() => setQuestion(null)}>Cancel</button></div></div>}
 {runs.filter(r => r.baseline.task === 'followup' && r.baseline.parentRunId === run.id).map(r => <details className="dc-panel" key={r.id}><summary>{r.baseline.sentenceId} · {r.baseline.question} · {r.status}</summary><p>{r.state.reply?.answer || r.state.progress || 'Queued'}</p><p>{r.state.reply?.uncertainty || r.error}</p></details>)}
 </>}
 <details className="dc-panel"><summary>Saved glossary & source comparisons</summary><p className="dc-muted">Definitions keep their company and source context. These are saved model explanations, not universal or verified definitions.</p><div className="dc-list">{glossary.map(g => <div key={g.id}><b>{g.term}</b> · {g.ticker || 'General'}<p>{g.definition}</p><button onClick={() => setSelected(g.source_id)}>Open source · {g.sentence_id}</button></div>)}{!glossary.length && <p>Save useful terms from expanded explanations.</p>}</div><div className="dc-bar"><select aria-label="Compare source" defaultValue="" onChange={e => e.target.value && action(async () => setComparison(await api('/' + e.target.value)))}><option value="">Compare with another saved source</option>{library.filter(d => d.id !== selected && d.reviewed).map(d => <option key={d.id} value={d.id}>{d.title}</option>)}</select></div>{comparison && <><p className="dc-muted">Source comparison only. Dates below are import dates; no conclusion about a change in company outlook is implied.</p><div className="dc-compare">{[data, comparison].map(d => <div key={d.document.id}><b>{d.document.title}</b><p>{new Date(d.document.created_at).toLocaleDateString()}</p><pre>{d.units.map(u => u.id + ' · ' + u.text).join('\n')}</pre></div>)}</div></>}</details>
 </>}</>}
 </section>;
}
