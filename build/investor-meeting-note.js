import React, { useEffect, useRef, useState } from 'react';
import { documentHtml, emailDocument } from './summary-lab-format.mjs';
import { SummaryHeaderActions } from './summary-header-actions';
export function InvestorMeetingNote({
  summary,
  api,
  renderHtml
}) {
  var [data, setData] = useState(null),
    [form, setForm] = useState({
      ticker: '',
      asOf: '',
      estimates: '',
      conclusion: '',
      benchmarkNote: ''
    }),
    [live, setLive] = useState(null),
    [useThesis, setUseThesis] = useState(false),
    [confirmed, setConfirmed] = useState(false),
    [dirty, setDirty] = useState(false),
    [selected, setSelected] = useState(''),
    [busy, setBusy] = useState(false),
    [error, setError] = useState(''),
    [notice, setNotice] = useState(''),
    [mail, setMail] = useState(null);
  var generation = useRef(0),
    edited = useRef(false);
  var root = `${api}/api/summary-lab`,
    url = `${root}/investor-note/${encodeURIComponent(summary.id)}`;
  useEffect(() => {
    var alive = true,
      timer;
    generation.current++;
    edited.current = false;
    setData(null);
    setForm({
      ticker: '',
      asOf: '',
      estimates: '',
      conclusion: '',
      benchmarkNote: ''
    });
    setLive(null);
    setDirty(false);
    setConfirmed(false);
    setSelected('');
    setError('');
    setNotice('');
    setUseThesis(false);
    setBusy(false);
    setMail(null);
    async function load() {
      try {
        var r = await fetch(url, {
            signal: AbortSignal.timeout(20000)
          }),
          d = await r.json();
        if (!r.ok) throw Error(d.error || 'Investor note unavailable.');
        if (!alive) return;
        setData(d);
        if (d.context && !edited.current) {
          setForm(d.context);
          setUseThesis(!!d.context.thesis);
          setLive(d.context.thesis ? {
            thesis: d.context.thesis,
            thesisHash: d.context.thesisHash,
            thesisUpdatedAt: d.context.thesisUpdatedAt,
            ticker: d.context.ticker
          } : null);
        }
        if (d.runs?.some(x => ['queued', 'running'].includes(x.status))) timer = setTimeout(load, 12000);
      } catch (e) {
        if (alive) setError(e.message);
      }
    }
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [url]);
  var row = data?.runs?.find(x => x.id === selected) || data?.runs?.[0],
    state = row?.state || {},
    text = state.sections?.investor_note,
    active = row && ['queued', 'running'].includes(row.status),
    finished = row && ['complete', 'needs_review'].includes(row.status);
  async function action(path, body) {
    var n = generation.current;
    setBusy(true);
    setError('');
    try {
      var r = await fetch(path, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(60000)
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error || 'Request failed.');
      if (n !== generation.current) return null;
      return d;
    } catch (e) {
      if (n === generation.current) setError(e.message + ' No automatic resubmission.');
      return null;
    } finally {
      if (n === generation.current) setBusy(false);
    }
  }
  function change(key, value) {
    edited.current = true;
    setDirty(true);
    setConfirmed(false);
    setForm(p => ({
      ...p,
      [key]: value
    }));
    if (key === 'ticker') {
      setLive(null);
      setUseThesis(false);
    }
  }
  async function loadThesis() {
    var n = generation.current;
    setBusy(true);
    setError('');
    try {
      var r = await fetch(`${root}/investor-context/${encodeURIComponent(summary.id)}?ticker=${encodeURIComponent(form.ticker)}`, {
          signal: AbortSignal.timeout(20000)
        }),
        d = await r.json();
      if (!r.ok) throw Error(d.error || 'Could not load saved thesis.');
      if (n === generation.current) {
        setLive(d);
        setUseThesis(false);
        setConfirmed(false);
      }
    } catch (e) {
      if (n === generation.current) setError(e.message);
    } finally {
      if (n === generation.current) setBusy(false);
    }
  }
  async function save() {
    var d = await action(`${root}/investor-context/${encodeURIComponent(summary.id)}`, {
      ...form,
      useThesis,
      thesisHash: live?.thesisHash,
      confirmed,
      previousHash: data?.contextHash || null
    });
    if (d) {
      setData(p => ({
        ...p,
        context: d.context,
        contextHash: d.contextHash
      }));
      setDirty(false);
      edited.current = false;
      setConfirmed(false);
      setNotice('Dated context saved for this note. Your company thesis and estimates were not changed.');
    }
  }
  async function generate() {
    var d = await action(url, {
      contextHash: data.contextHash
    });
    if (!d) return;
    setData(p => ({
      ...p,
      runs: [d.experiment, ...(p.runs || []).filter(x => x.id !== d.experiment.id)]
    }));
    setSelected(d.experiment.id);
    setNotice('Investor note requested. Four saved stages: draft, evidence review, correction and final check; saved Q&A and Meeting Assessment are reused unchanged.');
  }
  useEffect(() => {
    if (!active) return;
    var alive = true;
    var timer = setInterval(async () => {
      try {
        var r = await fetch(`${root}/${row.id}`, {
          signal: AbortSignal.timeout(20000)
        });
        var d = await r.json();
        if (!r.ok) throw Error(d.error || 'Status unavailable.');
        if (alive) setData(p => ({
          ...p,
          runs: p.runs.map(x => x.id === d.id ? d : x)
        }));
      } catch (e) {
        if (alive) setError(e.message);
      }
    }, 12000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [row?.id, active, root]);
  function creds() {
    try {
      return JSON.parse(localStorage.getItem('emailCredentials') || 'null');
    } catch {
      return null;
    }
  }
  async function copy() {
    try {
      var html = emailDocument(summary.title, [['Investor Meeting Note', text]], renderHtml);
      if (window.ClipboardItem) await navigator.clipboard.write([new ClipboardItem({
        'text/html': new Blob([html], {
          type: 'text/html'
        }),
        'text/plain': new Blob([text], {
          type: 'text/plain'
        })
      })]);else await navigator.clipboard.writeText(text);
      setNotice('Copied Investor Meeting Note.');
    } catch (e) {
      setError(e.message);
    }
  }
  async function send(options) {
    var c = creds();
    if (!c) {
      setError('Configure email in Settings first.');
      return;
    }
    var d = await action(`${api}/api/email-summary-section`, {
      email: options?.to || c.email,
      subject: options?.subject || `${summary.title} — Investor Meeting Note`,
      section: 'investor_note',
      title: summary.title,
      topic: form.ticker,
      content: emailDocument(summary.title, [['Investor Meeting Note', text]], renderHtml),
      smtpConfig: {
        use_gmail: c.useGmail,
        gmail_user: c.gmailUser,
        gmail_app_password: c.gmailPassword,
        from_email: c.gmailUser
      }
    });
    if (d) {
      setNotice('Email request completed.');
      setMail(null);
    }
  }
  return /*#__PURE__*/React.createElement("section", {
    "aria-label": "Investor Meeting Note",
    className: "my-5"
  }, /*#__PURE__*/React.createElement("h3", {
    className: "text-xl font-semibold"
  }, "Investor Meeting Note"), /*#__PURE__*/React.createElement("p", null, "One distribution-style note: three things to know, conclusion and what changed, thematic bullets, and unresolved investment debates. Complete Q&A and Meeting Assessment remain separate below."), /*#__PURE__*/React.createElement("details", {
    className: "preview-section",
    open: !data?.context
  }, /*#__PURE__*/React.createElement("summary", null, "Investment context and writing benchmark"), /*#__PURE__*/React.createElement("div", {
    className: "p-4 grid gap-3"
  }, /*#__PURE__*/React.createElement("p", null, "Confirm the dated views you want this note to use. A saved company thesis is not automatically treated as approved. Draft proposals are excluded. Context stays frozen with each generated version."), /*#__PURE__*/React.createElement("label", null, "Company ticker", /*#__PURE__*/React.createElement("input", {
    value: form.ticker,
    onChange: e => change('ticker', e.target.value.toUpperCase())
  })), /*#__PURE__*/React.createElement("button", {
    disabled: busy || !form.ticker,
    onClick: loadThesis
  }, "Load saved company thesis"), live && /*#__PURE__*/React.createElement("div", null, live.thesis ? /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("p", null, "Saved thesis updated: ", live.thesisUpdatedAt), /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Review saved thesis before including"), /*#__PURE__*/React.createElement("pre", null, JSON.stringify(live.thesis, null, 2))), /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: useThesis,
    onChange: e => {
      setUseThesis(e.target.checked);
      setDirty(true);
      edited.current = true;
      setConfirmed(false);
    }
  }), " Include this thesis snapshot as my approved context for this note")) : /*#__PURE__*/React.createElement("p", null, "No saved thesis for this ticker. You can supply your approved view below; no thesis will be invented.")), /*#__PURE__*/React.createElement("label", null, "Investment view as of", /*#__PURE__*/React.createElement("input", {
    type: "date",
    value: form.asOf,
    onChange: e => change('asOf', e.target.value)
  })), /*#__PURE__*/React.createElement("label", null, "Approved estimates and sensitivities", /*#__PURE__*/React.createElement("textarea", {
    rows: 5,
    value: form.estimates,
    onChange: e => change('estimates', e.target.value),
    placeholder: "EPS estimates, years, currency, margin sensitivities, assumptions and confidence"
  })), /*#__PURE__*/React.createElement("label", null, "Approved conclusion and prior view", /*#__PURE__*/React.createElement("textarea", {
    rows: 5,
    value: form.conclusion,
    onChange: e => change('conclusion', e.target.value),
    placeholder: "Your existing position, what changed, important risks and unresolved debates"
  })), /*#__PURE__*/React.createElement("label", null, "Approved writing example (style only)", /*#__PURE__*/React.createElement("textarea", {
    rows: 5,
    value: form.benchmarkNote,
    onChange: e => change('benchmarkNote', e.target.value)
  })), /*#__PURE__*/React.createElement("p", null, "New interpretations remain proposals. The writing example supplies style, not financial evidence or permission to disclose restricted details."), /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: confirmed,
    onChange: e => setConfirmed(e.target.checked)
  }), " These dated estimates and views are mine and approved as context for this note."), /*#__PURE__*/React.createElement("button", {
    disabled: busy || !confirmed,
    onClick: save
  }, "Save approved note context"))), data?.context && /*#__PURE__*/React.createElement("p", null, "Saved context: ", data.context.ticker, " \xB7 as of ", data.context.asOf, data.context.thesis ? ' · confirmed thesis snapshot included' : ' · investor-supplied view; no company thesis snapshot'), /*#__PURE__*/React.createElement("p", null, "Generating uses model credits for a draft, evidence review, correction and final check. Matching completed draft stages are reused. It does not regenerate the companion sections or update your thesis."), /*#__PURE__*/React.createElement("button", {
    disabled: busy || active || dirty || !data?.context,
    onClick: generate
  }, "Generate Investor Meeting Note"), dirty && /*#__PURE__*/React.createElement("p", null, "Save your context changes before generating."), row && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, state.progress || row.status), row.error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, row.error), data.runs.length > 1 && /*#__PURE__*/React.createElement("label", null, "Saved version", /*#__PURE__*/React.createElement("select", {
    value: row.id,
    onChange: e => setSelected(e.target.value)
  }, data.runs.map(r => /*#__PURE__*/React.createElement("option", {
    key: r.id,
    value: r.id
  }, r.created_at || 'New', " \xB7 ", r.status)))), active && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => action(`${root}/${row.id}/stop`, {})
  }, "Stop investor note"), row.can_resume && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: async () => {
      var d = await action(`${root}/${row.id}/retry`, {});
      if (d) setData(p => ({
        ...p,
        runs: p.runs.map(r => r.id === row.id ? {
          ...r,
          status: 'queued'
        } : r)
      }));
    }
  }, "Resume saved stages"), /*#__PURE__*/React.createElement("p", null, "Draft for your review. Exact evidence links do not prove interpretation or numerical accuracy. Companion outputs retain their existing review status."), state.issues?.length > 0 && /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Investor note review findings (", state.issues.length, ")"), /*#__PURE__*/React.createElement("ul", null, state.issues.map((x, i) => /*#__PURE__*/React.createElement("li", {
    key: i
  }, x)))), mail && /*#__PURE__*/React.createElement("form", {
    className: "preview-email",
    onSubmit: e => {
      e.preventDefault();
      send(mail);
    }
  }, /*#__PURE__*/React.createElement("label", null, "Recipient", /*#__PURE__*/React.createElement("input", {
    autoFocus: true,
    type: "email",
    required: true,
    value: mail.to,
    onChange: e => setMail({
      ...mail,
      to: e.target.value
    })
  })), /*#__PURE__*/React.createElement("label", null, "Subject", /*#__PURE__*/React.createElement("input", {
    required: true,
    value: mail.subject,
    onChange: e => setMail({
      ...mail,
      subject: e.target.value
    })
  })), /*#__PURE__*/React.createElement("button", {
    disabled: busy
  }, "Send email"), /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: () => setMail(null)
  }, "Cancel")), /*#__PURE__*/React.createElement("details", {
    open: true,
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, /*#__PURE__*/React.createElement("strong", null, "Investor Meeting Note"), /*#__PURE__*/React.createElement(SummaryHeaderActions, {
    label: "Investor Meeting Note",
    busy: busy,
    disabled: !finished || !text,
    onCopy: copy,
    onEmail: () => send(),
    onOptions: () => setMail({
      to: creds()?.email || '',
      subject: `${summary.title} — Investor Meeting Note`
    }),
    onSave: async () => {
      var d = await action(`${root}/${row.id}/save-to-icloud`, {
        section: 'investor_note'
      });
      if (d) setNotice('Word document queued for iCloud.');
    }
  })), text ? /*#__PURE__*/React.createElement("div", {
    className: "preview-document",
    dangerouslySetInnerHTML: {
      __html: documentHtml(text, renderHtml)
    }
  }) : /*#__PURE__*/React.createElement("p", null, "Waiting for the investor note.")), /*#__PURE__*/React.createElement("details", {
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, "Frozen context, evidence and review record \xB7 Private"), /*#__PURE__*/React.createElement("pre", {
    className: "p-4"
  }, JSON.stringify({
    context: state.investorContext,
    companionPreview: state.parentPreviewId,
    evidence: state.claimLedger,
    audit: state.noteAudit
  }, null, 2)))), notice && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, notice), error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, error));
}