import { SummaryHeaderActions } from './summary-header-actions';
import React, { useEffect, useState } from 'react';
import { documentHtml } from './summary-lab-format.mjs';
export function WorkingQA({
  api,
  kind,
  parentId,
  renderHtml,
  expanded,
  onExpandedChange,
  onEmail,
  onEmailOptions
}) {
  var [locallyExpanded, setLocallyExpanded] = useState(true);
  var isExpanded = expanded ?? locallyExpanded;
  function handleToggle(event) {
    if (event.target !== event.currentTarget) return;
    var next = event.currentTarget.open;
    if (expanded === undefined) setLocallyExpanded(next);
    onExpandedChange?.(next);
  }
  var [row, setRow] = useState(null),
    [error, setError] = useState(''),
    [notice, setNotice] = useState(''),
    [busy, setBusy] = useState(false),
    [loaded, setLoaded] = useState(false);
  var base = `${api}/api/summary-lab`,
    path = `${base}/working-qa/${kind}/${encodeURIComponent(parentId)}`;
  var active = row && ['queued', 'running'].includes(row.status),
    text = row?.state?.sections?.working_qa || '',
    done = row?.status === 'complete';
  var stalled = active && row.updated_at && Date.now() - Date.parse(row.updated_at) > 15 * 60 * 1000;
  useEffect(() => {
    var live = true,
      timer;
    setRow(null);
    setError('');
    setNotice('');
    setLoaded(false);
    async function load() {
      try {
        var r = await fetch(path);
        var d = await r.json();
        if (!r.ok) throw Error(d.error || 'Could not load Working Notes.');
        if (live) {
          setRow(d.experiment);
          setLoaded(true);
          setError('');
        }
      } catch (e) {
        if (live) setError(e.message);
      } finally {
        if (live) timer = setTimeout(load, 12000);
      }
    }
    load();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [path]);
  async function act(action) {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      if (action === 'email') {
        await onEmail(text);
        setNotice('Q&A Working Notes emailed.');
        return;
      }
      if (action === 'copy') {
        await navigator.clipboard.writeText(new DOMParser().parseFromString(documentHtml(text, renderHtml).replace(/<\/(p|li)>/g, '</$1>\n'), 'text/html').body.textContent || '');
        setNotice('Copied.');
        return;
      }
      var url = action === 'generate' ? path : `${base}/${row.id}/${action === 'save' ? 'save-to-icloud' : action}`;
      var r = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(action === 'save' ? {
          section: 'working_qa'
        } : {})
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error || 'Request failed.');
      if (action === 'generate') setRow(d.experiment);
      if (action === 'save') setNotice('Word document queued for iCloud. Your Mac agent must be online to deliver it.');
      if (action === 'stop') setNotice('Stop requested. Saved work is preserved.');
    } catch (e) {
      setError(e.message + ' No automatic resubmission was made.');
    } finally {
      setBusy(false);
    }
  }
  async function download() {
    setBusy(true);
    setError('');
    try {
      var r = await fetch(`${base}/${row.id}/working-qa.docx`);
      if (!r.ok) throw Error('Word download is unavailable.');
      var url = URL.createObjectURL(await r.blob()),
        a = document.createElement('a');
      a.href = url;
      a.download = 'Q&A Working Notes.docx';
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("details", {
    className: "working-qa bg-white/[0.07] backdrop-blur-lg rounded-xl border border-white/10 overflow-hidden",
    style: {
      margin: '16px 0'
    },
    open: isExpanded,
    onToggle: handleToggle
  }, /*#__PURE__*/React.createElement("style", null, `.working-qa > summary{list-style:none}.working-qa > summary::-webkit-details-marker{display:none}.working-qa[open] > summary .working-qa-chevron{transform:rotate(180deg)}.working-qa button{min-height:44px;padding:8px 12px;border:1px solid #777;border-radius:6px;font:inherit;background:transparent;color:inherit;cursor:pointer}.working-qa button:disabled{opacity:.5;cursor:default}.working-qa button:focus-visible,.working-qa summary:focus-visible{outline:2px solid currentColor;outline-offset:3px}`), /*#__PURE__*/React.createElement("summary", {
    className: "bg-sky-500/15 border-b border-sky-400/20 px-4 py-3 flex flex-wrap items-center gap-2 cursor-pointer hover:opacity-80 transition-opacity"
  }, /*#__PURE__*/React.createElement("span", {
    className: "text-lg flex-shrink-0",
    "aria-hidden": "true"
  }, "\uD83D\uDCDD"), /*#__PURE__*/React.createElement("h3", {
    className: "font-semibold text-sky-400"
  }, "Q&A Working Notes"), /*#__PURE__*/React.createElement("svg", {
    className: "working-qa-chevron w-5 h-5 text-slate-400 transition-transform flex-shrink-0",
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "2",
    "aria-hidden": "true"
  }, /*#__PURE__*/React.createElement("path", {
    d: "m6 9 6 6 6-6"
  })), kind === 'lab' && /*#__PURE__*/React.createElement(SummaryHeaderActions, {
    label: "Q&A Working Notes",
    disabled: !done,
    busy: busy,
    onCopy: () => act('copy'),
    onEmail: onEmail ? () => act('email') : undefined,
    onOptions: onEmailOptions ? () => onEmailOptions(text) : undefined,
    onSave: () => act('save')
  })), /*#__PURE__*/React.createElement("div", {
    className: "p-4"
  }, /*#__PURE__*/React.createElement("p", {
    style: {
      fontSize: 13,
      opacity: .8,
      margin: '10px 0'
    }
  }, "Short questions and compact answer bullets, alongside your complete notes. New summaries generate this section automatically."), !row && loaded && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("p", {
    style: {
      fontSize: 13
    }
  }, "Generate this additional section from the saved original. Uses model credits for source review, drafting and checks; other sections stay unchanged."), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => act('generate'),
    style: {
      padding: 10
    }
  }, busy ? 'Starting…' : 'Generate Q&A Working Notes')), !loaded && !error && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, "Loading saved Working Notes\u2026"), active && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, row.state?.progress || 'Queued', " ", /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => act('stop')
  }, "Stop")), stalled && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, "No progress has been saved for over 15 minutes. The run may be interrupted. No automatic restart has been requested."), row && ['failed', 'cancelled'].includes(row.status) && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, row.error || 'Generation stopped.', " Saved stages are preserved. Review this run in Summary Lab before resuming; an interrupted model call may have incurred credits. ", /*#__PURE__*/React.createElement("a", {
    href: "#view=summarylab"
  }, "Open Summary Lab")), done && /*#__PURE__*/React.createElement("div", {
    style: {
      display: 'flex',
      flexWrap: 'wrap',
      gap: 12,
      margin: '12px 0'
    }
  }, kind !== 'lab' && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => act('copy')
  }, "Copy"), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: download
  }, "Download Word"), kind !== 'lab' && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => act('save')
  }, "Save to iCloud")), row?.status === 'needs_review' && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, "Review the flagged findings for ", row.title, " in ", /*#__PURE__*/React.createElement("a", {
    href: "#view=summarylab"
  }, "Summary Lab"), " before sharing."), text && /*#__PURE__*/React.createElement(React.Fragment, null, !done && row.status !== 'needs_review' && /*#__PURE__*/React.createElement("p", null, "Draft in progress; source checks may still revise it."), /*#__PURE__*/React.createElement("div", {
    className: "summary-content",
    style: {
      background: '#fff',
      color: '#000',
      fontFamily: 'Calibri, Carlito, sans-serif',
      padding: 20,
      overflowWrap: 'anywhere'
    },
    dangerouslySetInnerHTML: {
      __html: documentHtml(text, renderHtml)
    }
  })), row && /*#__PURE__*/React.createElement("details", {
    style: {
      marginTop: 12
    }
  }, /*#__PURE__*/React.createElement("summary", null, "Private review appendix"), /*#__PURE__*/React.createElement("pre", {
    style: {
      whiteSpace: 'pre-wrap',
      overflowWrap: 'anywhere'
    }
  }, row.state?.finalReview || 'Review not yet complete.'), (row.state?.editorialFlags?.working_qa || []).map((f, i) => /*#__PURE__*/React.createElement("p", {
    key: i
  }, f))), kind !== 'lab' && /*#__PURE__*/React.createElement(React.Fragment, null, notice && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, notice), error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, error)))), kind === 'lab' && (notice || error) && /*#__PURE__*/React.createElement("p", {
    role: error ? 'alert' : 'status'
  }, error || notice));
}