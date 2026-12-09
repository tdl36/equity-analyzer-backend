import { meetingBrief, meetingPurposes } from './meeting-brief.mjs';
import { meetingVersions } from './meeting-versions.mjs';
import { MeetingProcessing } from './meeting-processing';
import { MeetingReaderStyle, ReadingIndex } from './meeting-reader';
import { InvestorMeetingNote, ClaimReview } from './investor-meeting-note';
import React, { useEffect, useRef, useState } from 'react';
import { SummaryHeaderActions } from './summary-header-actions';
import { documentHtml, emailDocument } from './summary-lab-format.mjs';
import { missingMeetingViewMessage } from './meeting-run-state.mjs';
var legacyViews = [['quick_take', 'Quick Take'], ['expanded_brief', 'Expanded Brief'], ['investor_takeaways', 'Investor Takeaways'], ['meeting_notes', 'Meeting Notes'], ['narrative', 'Narrative Summary'], ['qa_concise', 'Concise Q&A'], ['qa_detailed', 'Detailed Q&A'], ['qa_working', 'Q&A Working Notes'], ['followup_questions', 'Follow-up Questions'], ['meeting_assessment', 'Meeting Assessment'], ['qa_private', 'Private Discussion Q&A'], ['private_review', 'Unresolved Source Issues'], ['corrections_log', 'Corrections Log']];
var privateKeys = new Set(['qa_private', 'meeting_assessment', 'private_review', 'corrections_log']);
export function ConsolidatedNotes({
  summary,
  allSummaries = [],
  api,
  renderHtml,
  onOpenLegacyLab,
  children
}) {
  var [view, setView] = useState('preview'),
    [row, setRow] = useState(null),
    [loaded, setLoaded] = useState(false),
    [error, setError] = useState(''),
    [notice, setNotice] = useState(''),
    [busy, setBusy] = useState(false),
    [open, setOpen] = useState({}),
    [email, setEmail] = useState(null),
    [feedback, setFeedback] = useState('');
  var epoch = useRef(0),
    recipientRef = useRef(null);
  var base = `${api}/api/summary-lab`,
    path = `${base}/consolidated/${encodeURIComponent(summary.id)}`;
  useEffect(() => {
    var alive = true,
      timer;
    epoch.current++;
    setView('preview');
    setRow(null);
    setLoaded(false);
    setError('');
    setNotice('');
    setEmail(null);
    setOpen({});
    setFeedback('');
    setBusy(false);
    async function load() {
      try {
        var r = await fetch(path, {
            signal: AbortSignal.timeout(20000)
          }),
          d = await r.json();
        if (!r.ok) throw Error(d.error || 'Preview unavailable. Existing outputs remain available.');
        if (alive) {
          setRow(d.experiment);
          setLoaded(true);
          setError('');
        }
      } catch (e) {
        if (alive) setError(e.message);
      } finally {
        if (alive) timer = setTimeout(load, 12000);
      }
    }
    load();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [path]);
  useEffect(() => {
    setFeedback(row?.feedback || '');
  }, [row?.id]);
  useEffect(() => {
    if (email) {
      recipientRef.current?.focus();
      recipientRef.current?.scrollIntoView({
        block: 'nearest',
        behavior: 'smooth'
      });
    }
  }, [email?.key]);
  var savedState = row?.state || {},
    state = {
      ...savedState,
      sections: {
        ...savedState.sections,
        brief: meetingBrief(savedState)
      }
    },
    controlled = state.workflowProfile === 'automatic-controlled-meeting-v1';
  var availableViews = [['brief', 'Brief'], ...legacyViews.filter(([k]) => !['quick_take', 'qa_concise'].includes(k) && (k !== 'qa_private' || state.meetingEdition === 'meetings-v2' || state.sections?.qa_private))];
  var views = controlled ? [['brief', 'Brief'], ['investor_note', 'Investor Meeting Note'], ...availableViews.filter(([k]) => !['brief', 'expanded_brief', 'investor_takeaways', 'narrative'].includes(k))] : availableViews;
  var knownCost = (state.callUsage || []).reduce((n, r) => n + (typeof r.costUsd === 'number' ? r.costUsd : 0), 0);
  var unknownCost = (state.callUsage || []).some(r => typeof r.costUsd !== 'number');
  var active = row && ['queued', 'running'].includes(row.status),
    finished = row && ['complete', 'needs_review'].includes(row.status),
    issues = state.issues || [];
  var canResume = row?.can_resume === true;
  var stale = active && row.updated_at && Date.now() - Date.parse(row.updated_at) > 15 * 60 * 1000;
  async function requestAction(url, body, success) {
    var token = epoch.current;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      var r = await fetch(url, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(60000)
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error || 'Request failed.');
      if (token === epoch.current) {
        if (d.experiment) setRow(d.experiment);
        setNotice(success);
      }
    } catch (e) {
      if (token === epoch.current) setError(e.message + ' No automatic resubmission was made.');
    } finally {
      if (token === epoch.current) setBusy(false);
    }
  }
  function credentials() {
    try {
      return JSON.parse(localStorage.getItem('emailCredentials') || 'null');
    } catch {
      return null;
    }
  }
  function options(key) {
    var c = credentials();
    setEmail({
      key,
      to: c?.email || '',
      subject: `${summary.title} — ${views.find(v => v[0] === key)[1]}`,
      privateConfirmed: false
    });
  }
  async function send(key, opts) {
    var c = credentials();
    if (!c) {
      setError('Configure email in Settings first.');
      return;
    }
    if (privateKeys.has(key) && !opts?.privateConfirmed) {
      options(key);
      return;
    }
    var to = opts?.to || c.email;
    if (!to) {
      options(key);
      return;
    }
    var label = views.find(v => v[0] === key)[1];
    await requestAction(`${api}/api/email-summary-section`, {
      email: to,
      subject: opts?.subject || `${summary.title} — ${label}`,
      section: 'consolidated',
      title: summary.title,
      topic: summary.topic || 'Meeting',
      content: emailDocument(summary.title, [[label, state.sections[key]]], renderHtml),
      smtpConfig: {
        use_gmail: c.useGmail,
        gmail_user: c.gmailUser,
        gmail_app_password: c.gmailPassword,
        from_email: c.gmailUser
      }
    }, 'Email request completed.');
  }
  async function copy(key) {
    try {
      var html = emailDocument(summary.title, [[views.find(v => v[0] === key)[1], state.sections[key]]], renderHtml);
      var doc = new DOMParser().parseFromString(html, 'text/html');
      doc.querySelectorAll('p,li,h1,h2,h3').forEach(el => el.append('\n'));
      if (window.ClipboardItem) await navigator.clipboard.write([new ClipboardItem({
        'text/html': new Blob([html], {
          type: 'text/html'
        }),
        'text/plain': new Blob([doc.body.textContent || ''], {
          type: 'text/plain'
        })
      })]);else await navigator.clipboard.writeText(doc.body.textContent || '');
      setNotice('Copied.');
    } catch (e) {
      setError('Copy failed: ' + e.message);
    }
  }
  return /*#__PURE__*/React.createElement("div", {
    className: "consolidated-preview meeting-reader"
  }, /*#__PURE__*/React.createElement("style", null, `.consolidated-preview,.consolidated-preview *{box-sizing:border-box}.consolidated-preview textarea{display:block;width:100%;max-width:100%}.meeting-processing{padding:20px;border:1px solid #aaa;border-radius:10px;background:#f5f3ee;color:#000;margin:18px 0}.meeting-processing p{margin:8px 0}.meeting-processing-actions{display:flex;gap:10px;flex-wrap:wrap}.meeting-processing-help{font-size:13px}.meeting-api-quote{border-top:1px solid #aaa;margin-top:16px;padding-top:16px}.meeting-api-quote label{display:block;margin:12px 0}.meeting-api-quote input[type=number]{display:block;width:150px;padding:8px}.consolidated-preview .comparison-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px;align-items:start}.consolidated-preview .comparison-grid>section{min-width:0}.consolidated-preview .comparison-heading{font:700 20px Calibri,Carlito,sans-serif;border-bottom:2px solid #555;padding:12px 0;margin-bottom:20px}.consolidated-preview .workflow-status{padding:16px;background:#f4f1e9;color:#000;border:1px solid #d2cbbb;border-radius:8px;margin:16px 0}@media(max-width:1100px){.consolidated-preview .comparison-grid{grid-template-columns:minmax(0,1fr)}}.consolidated-preview .preview-bar{display:flex;flex-wrap:wrap;gap:8px;padding:16px 0}.consolidated-preview button,.consolidated-preview input,.consolidated-preview textarea{font:inherit}.consolidated-preview button{min-height:40px;padding:8px 12px;border:1px solid #777;border-radius:7px}.consolidated-preview button[aria-pressed=true]{background:#ede9db;color:#111;border-color:#b8ad8b}.consolidated-preview button:disabled{opacity:.5}.consolidated-preview button:focus-visible,.consolidated-preview summary:focus-visible{outline:2px solid currentColor;outline-offset:3px}.consolidated-preview .preview-section{border:1px solid #777;border-radius:10px;overflow:hidden;margin:14px 0}.consolidated-preview .preview-section>summary{display:flex;flex-wrap:wrap;align-items:center;gap:8px;background:rgba(148,163,184,.12);padding:12px 16px;cursor:pointer;list-style:none}.consolidated-preview .preview-section>summary::-webkit-details-marker{display:none}.consolidated-preview .preview-chevron{transition:transform .15s}.consolidated-preview .preview-section[open]>summary .preview-chevron{transform:rotate(90deg)}.consolidated-preview .preview-document{background:#fff;color:#000;font:16px/1.6 Calibri,Carlito,sans-serif;padding:24px;overflow-wrap:anywhere}.preview-document *{color:#000;font-family:Calibri,Carlito,sans-serif}.preview-document h1,.preview-document h2,.preview-document h3{font-weight:700;margin:18px 0 8px}.preview-document p{margin:0 0 12px}.preview-document ul,.preview-document ol{padding-left:24px;margin:10px 0}.preview-document table{display:block;max-width:100%;overflow:auto}.consolidated-preview .preview-email{padding:16px;border:1px solid #777;margin:12px 0;display:grid;gap:12px}.preview-email input,.consolidated-preview textarea{background:#fff;color:#000;width:100%;padding:10px;border:1px solid #777}.preview-email input[type=checkbox]{width:auto}.consolidated-preview pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:600px){.consolidated-preview .preview-document{padding:16px}.consolidated-preview button{min-height:44px}}`), /*#__PURE__*/React.createElement(MeetingReaderStyle, null), state.reviewImport && /*#__PURE__*/React.createElement("div", {
    className: "workflow-status"
  }, "Updated review draft. Your original versions are unchanged. ", /*#__PURE__*/React.createElement("a", {
    href: `/?reviewSummary=${encodeURIComponent(state.reviewImport.parentSummaryId)}#view=summary`
  }, "Open the original meeting and its versions")), /*#__PURE__*/React.createElement("details", {
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, "Saved versions \xB7 Originals preserved"), /*#__PURE__*/React.createElement("div", {
    className: "p-4"
  }, meetingVersions(summary, allSummaries).map(v => /*#__PURE__*/React.createElement("p", {
    key: v.id
  }, /*#__PURE__*/React.createElement("a", {
    href: `?reviewSummary=${encodeURIComponent(v.id)}#view=summary`
  }, v.title), " \xB7 ", v.id === summary.id ? 'Currently viewing' : v.sourceType === 'review-import' ? 'Generated version' : 'Original / legacy outputs')), /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: onOpenLegacyLab
  }, "Browse legacy Summary Lab outputs"))), /*#__PURE__*/React.createElement("div", {
    className: "preview-bar"
  }, /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: onOpenLegacyLab
  }, "Open legacy Summary Lab outputs"), /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: () => {
      setOpen(prev => ({
        ...prev,
        transcript: true
      }));
      requestAnimationFrame(() => document.getElementById('meeting-original-transcript')?.scrollIntoView({
        block: 'start'
      }));
    }
  }, "Read full transcript")), /*#__PURE__*/React.createElement("details", {
    id: "meeting-original-transcript",
    className: "preview-section",
    open: !!open.transcript,
    onToggle: e => {
      if (e.target === e.currentTarget) {
        var expanded = e.currentTarget.open;
        setOpen(prev => ({
          ...prev,
          transcript: expanded
        }));
      }
    }
  }, /*#__PURE__*/React.createElement("summary", null, /*#__PURE__*/React.createElement("span", {
    className: "preview-chevron",
    "aria-hidden": "true"
  }, "\u203A"), /*#__PURE__*/React.createElement("strong", null, "Full transcript / original source"), /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: e => {
      e.preventDefault();
      navigator.clipboard.writeText(row?.source || summary.rawNotes || '').then(() => setNotice('Original source copied.')).catch(() => setError('Unable to copy the original source.'));
    }
  }, "Copy transcript")), /*#__PURE__*/React.createElement("div", {
    className: "preview-document"
  }, /*#__PURE__*/React.createElement("p", null, "Original saved text, unchanged. Contextual terminology corrections are listed separately in Corrections Log."), /*#__PURE__*/React.createElement("pre", null, row?.source || summary.rawNotes || 'No original source text is available for this version. Open its original meeting under Saved versions.'))), /*#__PURE__*/React.createElement(MeetingProcessing, {
    summary: summary,
    api: api,
    row: row,
    busy: busy,
    onSubscription: async () => {
      setBusy(true);
      setError('');
      try {
        var r = await fetch(`${base}/subscription/${encodeURIComponent(summary.id)}`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json'
          },
          body: '{}'
        });
        var d = await r.json();
        if (!r.ok) throw Error(d.error || 'Subscription request failed.');
        window.location.href = d.reviewUrl;
      } catch (e) {
        setError(e.message + ' No automatic retry was made.');
        setBusy(false);
      }
    }
  }), /*#__PURE__*/React.createElement("div", {
    className: "preview-bar",
    role: "group",
    "aria-label": "Meeting output version"
  }, /*#__PURE__*/React.createElement("button", {
    "aria-pressed": view === 'existing',
    onClick: () => setView('existing')
  }, "Legacy versions"), /*#__PURE__*/React.createElement("button", {
    "aria-pressed": view === 'preview',
    onClick: () => setView('preview')
  }, "Meeting outputs"), /*#__PURE__*/React.createElement("button", {
    "aria-pressed": view === 'compare',
    onClick: () => setView('compare')
  }, "Compare versions")), view === 'existing' ? /*#__PURE__*/React.createElement(React.Fragment, null, controlled && /*#__PURE__*/React.createElement("div", {
    className: "workflow-status"
  }, "Controlled workflow: ", row.status.replaceAll('_', ' '), ". ", row.error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, row.error), /*#__PURE__*/React.createElement("button", {
    onClick: () => setView('compare')
  }, "Compare with these originals")), children) : /*#__PURE__*/React.createElement("div", {
    className: view === 'compare' ? 'comparison-grid' : ''
  }, view === 'compare' && /*#__PURE__*/React.createElement("section", {
    "aria-label": "Original saved outputs"
  }, /*#__PURE__*/React.createElement("h2", {
    className: "comparison-heading"
  }, "Original saved outputs"), children), /*#__PURE__*/React.createElement("section", {
    "aria-label": "Consolidated Notes Preview"
  }, /*#__PURE__*/React.createElement("h2", {
    className: "comparison-heading"
  }, "Meeting outputs"), /*#__PURE__*/React.createElement("p", null, "Brief combines key takeaways and short Q&A. Choose the other sections for polished analysis, raw notes, full answers or meeting assessment."), controlled ? /*#__PURE__*/React.createElement("div", {
    className: "workflow-status"
  }, /*#__PURE__*/React.createElement("strong", null, "Source-based draft \xB7 Investor review required"), /*#__PURE__*/React.createElement("p", null, state.contextPolicy, " Original outputs remain available; nothing has been accepted or replaced."), /*#__PURE__*/React.createElement("p", null, state.generationProvider === 'codex_subscription' && !state.subscriptionUsage ? /*#__PURE__*/React.createElement(React.Fragment, null, "ChatGPT subscription \xB7 Usage pending \xB7 No API fallback") : state.subscriptionUsage ? /*#__PURE__*/React.createElement(React.Fragment, null, "ChatGPT subscription \xB7 ", state.subscriptionUsage.receivedCalls, " completed stages \xB7 No model API spend \xB7 Uses subscription allowance") : state.generationProvider === 'paid_api' ? /*#__PURE__*/React.createElement(React.Fragment, null, "Paid API \xB7 ", row.model, " \xB7 Recorded $", knownCost.toFixed(2), unknownCost ? ' + unreconciled usage' : '', " \xB7 Limit $", state.apiBudget?.maxUsd) : state.reviewImport ? /*#__PURE__*/React.createElement(React.Fragment, null, "Imported review \xB7 Generation usage not supplied; zero server generation calls") : /*#__PURE__*/React.createElement(React.Fragment, null, row.model, " \xB7 ", state.callUsage?.length || 0, " model calls recorded \xB7 Estimated recorded cost $", knownCost.toFixed(2), unknownCost ? ' + usage awaiting reconciliation' : ''))) : /*#__PURE__*/React.createElement(InvestorMeetingNote, {
    summary: summary,
    api: api,
    renderHtml: renderHtml
  }), !loaded && !error && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, "Loading saved preview\u2026"), loaded && !row && /*#__PURE__*/React.createElement("div", {
    className: "my-4"
  }, /*#__PURE__*/React.createElement("p", null, "No current meeting package is saved. Generate with subscription above, or open Legacy versions to read the existing notes.")), row && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, active ? state.progress || 'Preparing supporting notes…' : row.status === 'failed' ? 'Stopped — review required' : row.status === 'cancelled' ? 'Stopped at your request' : 'Saved supporting notes', " ", active && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => requestAction(`${base}/${row.id}/stop`, {}, 'Stop requested; received stages are preserved.')
  }, "Stop")), stale && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, "No progress saved for over 15 minutes. This run may be interrupted. Saved responses are preserved; uncertain model calls are never automatically resubmitted."), row?.error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, row.error), canResume && /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("p", null, "This run can safely continue: no calls were submitted, or every submitted response was saved. Only stages not yet submitted may use model credits."), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => requestAction(`${base}/${row.id}/retry`, {}, 'Resume requested using saved responses.')
  }, "Resume saved stages")), state.automaticQualityPolicy && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, "Includes automatic source checks and up to one correction pass per stage. Complete Q&A and Meeting Assessment stay separate. Remaining concerns are shown below; investor approval is still required."), state.editorialReviewNotice && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, state.editorialReviewNotice), finished && /*#__PURE__*/React.createElement("p", null, issues.length ? 'Drafts need review before sharing.' : 'Drafts ready for your review.', " ", issues.length > 0 && /*#__PURE__*/React.createElement("a", {
    href: "#supporting-note-review"
  }, "See review details below")), email && /*#__PURE__*/React.createElement("form", {
    className: "preview-email",
    onSubmit: e => {
      e.preventDefault();
      send(email.key, email);
    }
  }, /*#__PURE__*/React.createElement("strong", null, "Email with Options \u2014 ", views.find(v => v[0] === email.key)?.[1]), /*#__PURE__*/React.createElement("label", null, "Recipient", /*#__PURE__*/React.createElement("input", {
    ref: recipientRef,
    type: "email",
    required: true,
    value: email.to,
    onChange: e => setEmail({
      ...email,
      to: e.target.value
    })
  })), /*#__PURE__*/React.createElement("label", null, "Subject", /*#__PURE__*/React.createElement("input", {
    required: true,
    value: email.subject,
    onChange: e => setEmail({
      ...email,
      subject: e.target.value
    })
  })), privateKeys.has(email.key) && /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    required: true,
    checked: email.privateConfirmed,
    onChange: e => setEmail({
      ...email,
      privateConfirmed: e.target.checked
    })
  }), " Include this private assessment or source-review section in the email"), /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("button", {
    disabled: busy
  }, "Send email"), " ", /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: () => setEmail(null)
  }, "Cancel"))), row && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("div", {
    className: "preview-bar"
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => setOpen(Object.fromEntries(views.map(([k]) => [k, true])))
  }, "Expand all"), /*#__PURE__*/React.createElement("button", {
    onClick: () => setOpen(Object.fromEntries(views.map(([k]) => [k, false])))
  }, "Collapse all"), /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: onOpenLegacyLab
  }, "Legacy Summary Lab outputs")), /*#__PURE__*/React.createElement(ReadingIndex, {
    items: views,
    onSelect: key => setOpen(prev => ({
      ...prev,
      [key]: true
    }))
  }), views.map(([key, label]) => /*#__PURE__*/React.createElement("details", {
    key: key,
    "data-note-section": key,
    className: "preview-section",
    open: open[key] ?? true,
    onToggle: e => {
      if (e.target === e.currentTarget) {
        var value = e.currentTarget.open;
        setOpen(prev => prev[key] === value ? prev : {
          ...prev,
          [key]: value
        });
      }
    }
  }, /*#__PURE__*/React.createElement("summary", null, /*#__PURE__*/React.createElement("span", {
    className: "preview-chevron",
    "aria-hidden": "true"
  }, "\u203A"), /*#__PURE__*/React.createElement("strong", null, label), meetingPurposes[key] && /*#__PURE__*/React.createElement("small", {
    style: {
      flexBasis: '100%'
    }
  }, meetingPurposes[key]), key === 'brief' && (state.qaEntries || []).some(e => (e.visibility === 'public' || e.visibility == null) && !e.briefQuestion) && /*#__PURE__*/React.createElement("small", null, "Earlier versions retain original question wording where no shortened question was saved."), privateKeys.has(key) && /*#__PURE__*/React.createElement("small", null, "Private"), /*#__PURE__*/React.createElement(SummaryHeaderActions, {
    label: label,
    busy: busy,
    disabled: !finished || !state.sections?.[key],
    onCopy: () => copy(key),
    onEmail: () => send(key),
    onOptions: () => options(key),
    onSave: () => requestAction(`${base}/${row.id}/save-to-icloud`, {
      section: key
    }, 'Word document queued for iCloud; your Mac agent must be online.')
  })), state.sections?.[key] ? /*#__PURE__*/React.createElement("div", {
    className: "preview-document",
    dangerouslySetInnerHTML: {
      __html: documentHtml(state.sections[key], renderHtml)
    }
  }) : /*#__PURE__*/React.createElement("p", {
    className: "p-4"
  }, missingMeetingViewMessage(row, key)))), controlled && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement(ClaimReview, {
    state: state
  }), /*#__PURE__*/React.createElement("details", {
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, "Add my approved thesis and estimates \xB7 Separate personalized version"), /*#__PURE__*/React.createElement("div", {
    className: "p-4"
  }, /*#__PURE__*/React.createElement("p", null, "The source-based draft above stays unchanged. Confirm dated context here to request a separate personalized Investor Meeting Note using model credits."), /*#__PURE__*/React.createElement(InvestorMeetingNote, {
    summary: summary,
    api: api,
    renderHtml: renderHtml
  })))), /*#__PURE__*/React.createElement("details", {
    id: "supporting-note-review",
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, "Review details \xB7 Private"), /*#__PURE__*/React.createElement("div", {
    className: "p-4"
  }, /*#__PURE__*/React.createElement("p", null, "Automated observations, not a verified error count. Some observations may be incorrect or simply confirm what the notes say. ", state.automaticQualityPolicy ? 'Corrections and subsequent checks are recorded separately; earlier observations may describe the original draft.' : 'They do not change your notes.'), views.map(([key, label]) => {
    var checks = issues.filter(x => typeof x === 'string' && x.startsWith(key + ':')).map(x => x.slice(key.length + 1).trim());
    var observations = ((state.revisionAudit || state.audit)?.issues || []).filter(x => x.section === key && typeof x.detail === 'string');
    if (!checks.length && !observations.length) return null;
    return /*#__PURE__*/React.createElement("details", {
      key: key,
      className: "preview-section"
    }, /*#__PURE__*/React.createElement("summary", null, label), /*#__PURE__*/React.createElement("div", {
      className: "p-4"
    }, checks.length > 0 && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("strong", null, "Formatting and number checks"), /*#__PURE__*/React.createElement("ul", null, checks.map((x, i) => /*#__PURE__*/React.createElement("li", {
      key: i
    }, x)))), observations.length > 0 && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("strong", null, state.editorialCorrections?.length || state.automaticSupportingReview?.applied ? 'Model observations on the pre-edit draft' : 'Model review observations'), /*#__PURE__*/React.createElement("ul", null, observations.map((x, i) => /*#__PURE__*/React.createElement("li", {
      key: i
    }, x.detail))))));
  }), issues.filter(x => typeof x === 'string' && !x.startsWith('Source review:') && !views.some(([k]) => x.startsWith(k + ':'))).map((x, i) => /*#__PURE__*/React.createElement("p", {
    key: i
  }, x)))), /*#__PURE__*/React.createElement("details", {
    className: "preview-section"
  }, /*#__PURE__*/React.createElement("summary", null, "Original source and coverage record \xB7 Private"), /*#__PURE__*/React.createElement("div", {
    className: "preview-document"
  }, /*#__PURE__*/React.createElement("p", null, "Source fingerprint: ", state.sourceHash || row.source_hash), /*#__PURE__*/React.createElement("p", null, state.inventory?.exchanges?.length ?? 0, " question groups in the shared inventory. All three Q&A views must match their IDs and order."), /*#__PURE__*/React.createElement("pre", null, JSON.stringify({
    inventory: state.inventory,
    inventoryReview: state.inventoryReview,
    anchorBindings: state.anchorBindings,
    audit: state.revisionAudit || state.audit,
    checks: state.issues,
    automaticSupportingReview: state.automaticSupportingReview,
    automaticNoteReview: state.automaticNoteReview,
    automaticNoteCorrection: state.automaticNoteCorrection,
    automaticClaimCorrection: state.automaticClaimCorrection,
    editorialCorrections: state.editorialCorrections,
    revisionHistory: state.revisionHistory
  }, null, 2)), state.terminologyReadingSource && /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Terminology-reviewed reading copy \xB7 Original preserved"), /*#__PURE__*/React.createElement("p", null, "Contextual corrections, not audio verification. See Corrections Log for changes and uncertainties."), /*#__PURE__*/React.createElement("pre", null, state.terminologyReadingSource)), /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Original source \u2014 unchanged"), /*#__PURE__*/React.createElement("pre", null, row.source || 'Original loads with the next saved-status refresh.')))), /*#__PURE__*/React.createElement("label", null, "Review feedback", /*#__PURE__*/React.createElement("textarea", {
    rows: 4,
    value: feedback,
    onChange: e => setFeedback(e.target.value),
    placeholder: "What works, what is missing, and what needs changing"
  })), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => requestAction(`${base}/${row.id}/feedback`, {
      feedback
    }, 'Feedback saved. This does not accept or replace any notes.')
  }, "Save review feedback")), notice && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, notice), error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, error))));
}