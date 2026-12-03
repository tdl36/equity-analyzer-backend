import React, { useEffect, useRef, useState } from 'react';
var css = `.dc{font-family:Calibri,Arial,sans-serif;color:#000;background:#fff;border:1px solid #d6d6d2;border-radius:12px;padding:22px}.dc *{color:#000}.dc h2{font-size:25px;font-weight:650}.dc h3{font-size:18px;font-weight:650}.dc p{line-height:1.5}.dc .dc-muted{font-size:13px}.dc button,.dc select{border:1px solid #bcbcb8;border-radius:6px;padding:7px 10px;background:#fff;font-size:13px}.dc button:hover{background:#f0f0ed}.dc select{max-width:100%;text-overflow:ellipsis}.dc label{max-width:100%;min-width:0}.dc button:disabled{opacity:.5;cursor:wait}.dc input,.dc textarea{background:#fff;color:#000;border:1px solid #bcbcb8;border-radius:6px;padding:8px;width:100%;font-family:inherit}.dc textarea{min-height:150px}.dc .dc-bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:12px 0}.dc .dc-panel{padding:14px;background:#f5f5f2;border:1px solid #ddd;margin:12px 0;border-radius:7px}.dc .dc-row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.35fr);border-top:1px solid #ddd}.dc .dc-source{padding:18px;background:#fafaf8;white-space:pre-wrap;overflow-wrap:anywhere}.dc .dc-explanation{padding:18px;min-width:0}.dc .dc-label{font-size:11px;letter-spacing:.07em;text-transform:uppercase;font-weight:bold;margin-bottom:6px}.dc summary{cursor:pointer}.dc .dc-row summary{list-style:none}.dc .dc-row summary:after{content:' +';font-weight:bold}.dc .dc-row details[open]>summary:after{content:' −'}.dc .dc-detail{margin-top:12px}.dc .dc-detail p{margin:5px 0 12px}.dc .dc-list{display:grid;gap:6px;max-height:220px;overflow:auto}.dc .dc-list button{text-align:left}.dc .dc-check{display:flex;align-items:center;gap:8px}.dc .dc-check input{width:auto}.dc .dc-error{border:1px solid #555;padding:12px;background:#f2f2ef}.dc .dc-head{display:flex;justify-content:space-between;gap:10px}.dc progress{width:100%;height:5px;accent-color:#555}.dc .dc-compare{display:grid;grid-template-columns:1fr 1fr;gap:12px}.dc .dc-compare pre{white-space:pre-wrap;font:inherit;max-height:450px;overflow:auto}@media(max-width:760px){.dc{padding:12px}.dc .dc-row,.dc .dc-compare{grid-template-columns:1fr}.dc .dc-source,.dc .dc-explanation{padding:12px}.dc h2{font-size:22px}}`;
export function DocumentCompanion({
  apiUrl = ''
}) {
  var [library, setLibrary] = useState([]),
    [models, setModels] = useState([]),
    [model, setModel] = useState('');
  var [selected, setSelected] = useState(() => localStorage.getItem('charlie.reader.selected') || ''),
    [data, setData] = useState(null),
    [pages, setPages] = useState([]);
  var [title, setTitle] = useState(''),
    [ticker, setTicker] = useState(''),
    [text, setText] = useState(''),
    [file, setFile] = useState(null);
  var [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [context, setContext] = useState(null),
    [useContext, setUseContext] = useState(false),
    [plan, setPlan] = useState(null);
  var [runId, setRunId] = useState(''),
    [query, setQuery] = useState(''),
    [keysOnly, setKeysOnly] = useState(false),
    [glossary, setGlossary] = useState([]),
    [comparison, setComparison] = useState(null);
  var [question, setQuestion] = useState(null),
    [questionText, setQuestionText] = useState('');
  var selection = useRef(selected);
  var event = useRef(null);
  var followupEvent = useRef(null);
  async function api(path, body) {
    var r = await fetch(apiUrl + '/api/document-companion' + path, {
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
    var j;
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
    var j = await api('');
    setLibrary(j.documents);
    setModels(j.models);
    setModel(m => m || j.defaultModel);
  }
  async function load(id, initial = false) {
    var j = await api('/' + id);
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
  var runs = data?.runs || [];
  var readRuns = runs.filter(r => r.baseline.task === 'read');
  var run = readRuns.find(r => r.id === runId) || readRuns[0];
  var active = runs.some(r => ['queued', 'running'].includes(r.status) && !r.attention);
  useEffect(() => {
    if (!active || !selected) return;
    var timer = setInterval(() => load(selected).catch(e => setError(e.message)), 8000);
    return () => clearInterval(timer);
  }, [active, selected]);
  useEffect(() => {
    setPlan(null);
    event.current = null;
  }, [model, useContext]);
  async function stopRun(id) {
    var r = await fetch(apiUrl + '/api/summary-lab/' + id + '/stop', {
      method: 'POST',
      credentials: 'include'
    });
    if (!r.ok) throw Error('Could not stop this run. Refresh its status before trying again.');
    await load(selected);
  }
  var options = () => ({
    model,
    useContext,
    contextHash: context?.contextHash
  });
  async function upload() {
    var body;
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
    var j = await api('', body);
    setSelected(j.id);
    setText('');
    setFile(null);
    await refreshLibrary();
  }
  async function downloadOriginal() {
    var r = await fetch(apiUrl + '/api/document-companion/' + selected + '/original', {
      credentials: 'include'
    });
    if (!r.ok) throw Error('Original download failed. Please try again.');
    var url = URL.createObjectURL(await r.blob());
    var a = document.createElement('a');
    a.href = url;
    a.download = data.document.filename || 'original';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }
  async function exportFile(fmt) {
    var printWindow = fmt === 'html' ? window.open('about:blank', '_blank') : null;
    if (fmt === 'html' && !printWindow) throw Error('Allow a new tab to open the print-ready view.');
    try {
      var r = await fetch(apiUrl + `/api/document-companion/${selected}/export/${fmt}?runId=${encodeURIComponent(run.id)}`, {
        credentials: 'include'
      });
      if (!r.ok) throw Error('Export failed. The saved reader remains available.');
      var url = URL.createObjectURL(await r.blob());
      if (printWindow) {
        printWindow.onload = () => {
          printWindow.focus();
          printWindow.print();
        };
        printWindow.location.href = url;
        setTimeout(() => URL.revokeObjectURL(url), 60000);
      } else {
        var a = document.createElement('a');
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
  var explained = run?.state?.explanations || {};
  var units = (data?.units || []).filter(u => (!keysOnly || explained[u.id]?.importance === 'key') && (!query || (u.text + ' ' + JSON.stringify(explained[u.id] || {})).toLowerCase().includes(query.toLowerCase())));
  return /*#__PURE__*/React.createElement("section", {
    className: "dc"
  }, /*#__PURE__*/React.createElement("style", null, css), /*#__PURE__*/React.createElement("div", {
    className: "dc-head"
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("div", {
    className: "dc-label"
  }, "A reading companion for generalists"), /*#__PURE__*/React.createElement("h2", null, "Understand the document, passage by passage"), /*#__PURE__*/React.createElement("p", null, "Keep the original in view. Unpack the language, background and possible investment relevance."))), error && /*#__PURE__*/React.createElement("p", {
    role: "alert",
    className: "dc-error"
  }, error), /*#__PURE__*/React.createElement("details", {
    open: !selected
  }, /*#__PURE__*/React.createElement("summary", null, "Import a document"), /*#__PURE__*/React.createElement("div", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("input", {
    "aria-label": "Document title",
    placeholder: "Document title",
    value: title,
    onChange: e => setTitle(e.target.value)
  }), /*#__PURE__*/React.createElement("input", {
    "aria-label": "Company ticker",
    placeholder: "Ticker (optional)",
    value: ticker,
    onChange: e => setTicker(e.target.value.toUpperCase())
  })), /*#__PURE__*/React.createElement("textarea", {
    "aria-label": "Source text",
    placeholder: "Paste a transcript, note or article\u2026",
    value: text,
    onChange: e => setText(e.target.value)
  }), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("input", {
    type: "file",
    accept: ".pdf,.png,.jpg,.jpeg,.webp,.txt,.md",
    onChange: e => setFile(e.target.files[0] || null)
  }), /*#__PURE__*/React.createElement("button", {
    disabled: busy || !text.trim() && !file,
    onClick: () => action(upload)
  }, "Import & review text \xB7 no model cost")), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "PDF or screenshot extraction must be reviewed before explanation. Files stay private. If a file is selected, it supplies the source instead of the pasted text."))), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("label", null, "Saved documents ", /*#__PURE__*/React.createElement("select", {
    disabled: busy,
    "aria-label": "Saved documents",
    value: selected,
    onChange: e => setSelected(e.target.value)
  }, /*#__PURE__*/React.createElement("option", {
    value: ""
  }, "Choose a document"), library.map(d => /*#__PURE__*/React.createElement("option", {
    key: d.id,
    value: d.id
  }, d.ticker ? d.ticker + ' · ' : '', d.title)))), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(async () => {
      await refreshLibrary();
      if (selected) await load(selected);
    })
  }, "Refresh")), data && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("h3", null, data.document.title), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, data.document.ticker || 'No ticker', " \xB7 Imported ", new Date(data.document.created_at).toLocaleDateString(), " \xB7 ", data.units.length, " reading units. Headings and fragments are included. Coverage refers to reviewed text, not unreadable image regions."), data.document.limitations.length > 0 && /*#__PURE__*/React.createElement("details", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("summary", null, "Extraction limitations"), data.document.limitations.map((x, i) => /*#__PURE__*/React.createElement("p", {
    key: i
  }, String(x)))), !data.document.reviewed ? /*#__PURE__*/React.createElement("div", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("h3", null, "Review the source before freezing it"), /*#__PURE__*/React.createElement("p", null, "Correct extraction errors, especially numbers and multi-column reading order. The uploaded original is retained separately."), data.document.filename && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(downloadOriginal)
  }, "Download original for comparison"), pages.map((p, i) => /*#__PURE__*/React.createElement("label", {
    key: i
  }, "Page ", p.page, /*#__PURE__*/React.createElement("textarea", {
    value: p.text,
    onChange: e => setPages(v => v.map((x, n) => n === i ? {
      ...x,
      text: e.target.value
    } : x))
  }))), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(async () => {
      await api('/' + selected + '/review', {
        pages,
        sourceHash: data.document.source_hash,
        confirmed: true
      });
      await load(selected, true);
      await refreshLibrary();
    })
  }, "Confirm source text & freeze reading version")) : /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("details", {
    className: "dc-panel",
    open: !readRuns.length
  }, /*#__PURE__*/React.createElement("summary", null, "Prepare explanations"), /*#__PURE__*/React.createElement("p", null, "One primer plus a batch explanation of every reading unit. Routine passages stay compact; key passages open in full. Model background is educational, not independently verified research."), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("label", null, "Model ", /*#__PURE__*/React.createElement("select", {
    disabled: busy,
    value: model,
    onChange: e => setModel(e.target.value)
  }, models.map(m => /*#__PURE__*/React.createElement("option", {
    key: m.model,
    value: m.model
  }, m.label || m.model)))), data.document.ticker && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(async () => setContext(await api('/' + selected + '/context')))
  }, "Review saved Charlie thesis context")), context && /*#__PURE__*/React.createElement("details", {
    open: true
  }, /*#__PURE__*/React.createElement("summary", null, "Dated saved context"), /*#__PURE__*/React.createElement("pre", {
    style: {
      whiteSpace: 'pre-wrap',
      font: 'inherit',
      maxHeight: 240,
      overflow: 'auto'
    }
  }, context.context ? JSON.stringify(context.context, null, 2) : 'No saved thesis available.'), context.context && /*#__PURE__*/React.createElement("label", {
    className: "dc-check"
  }, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: useContext,
    onChange: e => setUseContext(e.target.checked)
  }), "Use this reviewed snapshot in the primer and explanations")), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(async () => {
      setPlan(await api('/' + selected + '/plan', options()));
      event.current = crypto.randomUUID();
    })
  }, "Preview processing & cost"), plan && /*#__PURE__*/React.createElement("div", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("p", null, /*#__PURE__*/React.createElement("b", null, plan.units, " units \xB7 ", plan.calls, " model calls")), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, plan.model, " \xB7 ", plan.outputTokenCeiling.toLocaleString(), " maximum output tokens. ", plan.planningCostUsd == null ? 'Price unavailable.' : 'Planning scenario: $' + plan.planningCostUsd.toFixed(2) + '.', " ", plan.costLabel), /*#__PURE__*/React.createElement("button", {
    disabled: busy || active,
    onClick: () => action(async () => {
      var j = await api('/' + selected + '/generate', {
        ...options(),
        planHash: plan.planHash,
        approved: true,
        eventId: event.current
      });
      setRunId(j.id);
      await load(selected);
    })
  }, "Approve paid explanation"), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "Identical requests reuse the saved run. Uncertain paid calls are never automatically retried."))), run && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("select", {
    "aria-label": "Reading run",
    value: run.id,
    onChange: e => setRunId(e.target.value)
  }, readRuns.map(r => /*#__PURE__*/React.createElement("option", {
    key: r.id,
    value: r.id
  }, r.model, " \xB7 ", r.status))), /*#__PURE__*/React.createElement("button", {
    onClick: () => document.getElementById('reader-S1')?.scrollIntoView({
      behavior: 'smooth',
      block: 'start'
    })
  }, "Jump to passages"), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(() => exportFile('docx'))
  }, "Word"), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(() => exportFile('html'))
  }, "Print / Save as PDF")), /*#__PURE__*/React.createElement("p", null, run.state.progress || run.status), ['queued', 'running'].includes(run.status) && /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(() => stopRun(run.id))
  }, "Stop further processing"), /*#__PURE__*/React.createElement("span", {
    className: "dc-muted"
  }, "An in-flight call may still incur cost. Saved explanations remain available.")), (run.error || run.attention) && /*#__PURE__*/React.createElement("p", {
    className: "dc-error"
  }, run.error || 'No recent worker update. Saved explanations remain below. Do not submit duplicate paid work; this run needs reconciliation.'), run.attention && run.status === 'queued' && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(async () => {
      await api('/' + selected + '/dispatch', {
        runId: run.id
      });
      await load(selected);
    })
  }, "Dispatch already approved queued work"), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, Object.keys(explained).length, " / ", data.units.length, " explained \xB7 Recorded cost: ", run.state.uncertainCall || run.state.callUsage?.some(x => x.costUsd == null) ? 'incomplete; see usage ledger' : '$' + (run.state.callUsage || []).reduce((a, x) => a + (x.costUsd || 0), 0).toFixed(3), " \xB7 Not investor approval"), /*#__PURE__*/React.createElement("progress", {
    max: data.units.length,
    value: Object.keys(explained).length
  }), run.state.primer && /*#__PURE__*/React.createElement("details", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("summary", null, "Reading primer & dated Charlie context"), [['business', 'Orientation'], ['howToRead', 'How to read this'], ['charlieContext', 'Charlie context'], ['limitations', 'Limits']].map(([k, l]) => run.state.primer[k] && /*#__PURE__*/React.createElement("div", {
    key: k
  }, /*#__PURE__*/React.createElement("b", null, l), /*#__PURE__*/React.createElement("p", null, run.state.primer[k])))), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("input", {
    "aria-label": "Search reader",
    placeholder: "Find a passage or term",
    value: query,
    onChange: e => setQuery(e.target.value)
  }), /*#__PURE__*/React.createElement("label", {
    className: "dc-check"
  }, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: keysOnly,
    onChange: e => setKeysOnly(e.target.checked)
  }), "Key passages only")), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "Showing ", units.length, " of ", data.units.length, " reading units. Background and implications are model-generated interpretation. Original statements are not independently verified."), units.map(u => {
    var e = explained[u.id];
    return /*#__PURE__*/React.createElement("article", {
      className: "dc-row",
      id: 'reader-' + u.id,
      key: run.id + u.id
    }, /*#__PURE__*/React.createElement("div", {
      className: "dc-source"
    }, /*#__PURE__*/React.createElement("div", {
      className: "dc-label"
    }, u.id, " \xB7 page ", u.page, " \xB7 Original"), u.text), /*#__PURE__*/React.createElement("div", {
      className: "dc-explanation"
    }, e ? /*#__PURE__*/React.createElement("details", {
      open: e.importance === 'key'
    }, /*#__PURE__*/React.createElement("summary", null, /*#__PURE__*/React.createElement("span", {
      className: "dc-label"
    }, e.importance === 'key' ? 'Key passage · ' : 'Routine · '), e.plain), /*#__PURE__*/React.createElement("div", {
      className: "dc-detail"
    }, [['context', 'Background · model knowledge'], ['implication', 'Possible investment relevance'], ['caveat', 'Limits / checks']].map(([k, l]) => e[k] && /*#__PURE__*/React.createElement("div", {
      key: k
    }, /*#__PURE__*/React.createElement("div", {
      className: "dc-label"
    }, l), /*#__PURE__*/React.createElement("p", null, e[k]))), e.terms.map(t => /*#__PURE__*/React.createElement("p", {
      key: t.term
    }, /*#__PURE__*/React.createElement("b", null, t.term, ":"), " ", t.definition, " ", /*#__PURE__*/React.createElement("button", {
      disabled: busy,
      onClick: () => action(async () => setGlossary((await api('/glossary', {
        runId: run.id,
        sentenceId: u.id,
        term: t.term
      })).terms))
    }, "Save term"))), /*#__PURE__*/React.createElement("div", {
      className: "dc-bar"
    }, /*#__PURE__*/React.createElement("button", {
      onClick: () => {
        followupEvent.current = crypto.randomUUID();
        setQuestion(u.id);
        setQuestionText('Explain this more simply, with a short analogy. Preserve all numerical qualifications.');
      }
    }, "Simpler\u2026"), /*#__PURE__*/React.createElement("button", {
      onClick: () => {
        followupEvent.current = crypto.randomUUID();
        setQuestion(u.id);
        setQuestionText('');
      }
    }, "Ask a follow-up\u2026")))) : /*#__PURE__*/React.createElement("p", null, "Not yet explained.")));
  }), question && /*#__PURE__*/React.createElement("div", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("h3", null, "Follow-up on ", question), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "One paid call on ", run.model, ", with this passage, its neighbors and the frozen context; up to 8,000 output tokens. This does not rewrite the saved explanation."), /*#__PURE__*/React.createElement("textarea", {
    "aria-label": "Follow-up question",
    value: questionText,
    onChange: e => {
      setQuestionText(e.target.value);
      followupEvent.current = crypto.randomUUID();
    }
  }), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("button", {
    disabled: busy || !questionText.trim(),
    onClick: () => action(async () => {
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
    })
  }, "Approve paid follow-up"), /*#__PURE__*/React.createElement("button", {
    onClick: () => setQuestion(null)
  }, "Cancel"))), runs.filter(r => r.baseline.task === 'followup' && r.baseline.parentRunId === run.id).map(r => /*#__PURE__*/React.createElement("details", {
    className: "dc-panel",
    key: r.id
  }, /*#__PURE__*/React.createElement("summary", null, r.baseline.sentenceId, " \xB7 ", r.baseline.question, " \xB7 ", r.status), /*#__PURE__*/React.createElement("p", null, r.state.reply?.answer || r.state.progress || 'Queued'), /*#__PURE__*/React.createElement("p", null, r.state.reply?.uncertainty || r.error)))), /*#__PURE__*/React.createElement("details", {
    className: "dc-panel"
  }, /*#__PURE__*/React.createElement("summary", null, "Saved glossary & source comparisons"), /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "Definitions keep their company and source context. These are saved model explanations, not universal or verified definitions."), /*#__PURE__*/React.createElement("div", {
    className: "dc-list"
  }, glossary.map(g => /*#__PURE__*/React.createElement("div", {
    key: g.id
  }, /*#__PURE__*/React.createElement("b", null, g.term), " \xB7 ", g.ticker || 'General', /*#__PURE__*/React.createElement("p", null, g.definition), /*#__PURE__*/React.createElement("button", {
    onClick: () => setSelected(g.source_id)
  }, "Open source \xB7 ", g.sentence_id))), !glossary.length && /*#__PURE__*/React.createElement("p", null, "Save useful terms from expanded explanations.")), /*#__PURE__*/React.createElement("div", {
    className: "dc-bar"
  }, /*#__PURE__*/React.createElement("select", {
    "aria-label": "Compare source",
    defaultValue: "",
    onChange: e => e.target.value && action(async () => setComparison(await api('/' + e.target.value)))
  }, /*#__PURE__*/React.createElement("option", {
    value: ""
  }, "Compare with another saved source"), library.filter(d => d.id !== selected && d.reviewed).map(d => /*#__PURE__*/React.createElement("option", {
    key: d.id,
    value: d.id
  }, d.title)))), comparison && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("p", {
    className: "dc-muted"
  }, "Source comparison only. Dates below are import dates; no conclusion about a change in company outlook is implied."), /*#__PURE__*/React.createElement("div", {
    className: "dc-compare"
  }, [data, comparison].map(d => /*#__PURE__*/React.createElement("div", {
    key: d.document.id
  }, /*#__PURE__*/React.createElement("b", null, d.document.title), /*#__PURE__*/React.createElement("p", null, new Date(d.document.created_at).toLocaleDateString()), /*#__PURE__*/React.createElement("pre", null, d.units.map(u => u.id + ' · ' + u.text).join('\n'))))))))));
}