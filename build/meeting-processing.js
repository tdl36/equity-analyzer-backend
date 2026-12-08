import React, { useEffect, useState } from 'react';
export function MeetingProcessing({
  summary,
  api,
  row,
  busy,
  onSubscription
}) {
  var [quote, setQuote] = useState(null),
    [limit, setLimit] = useState(''),
    [error, setError] = useState(''),
    [sending, setSending] = useState(false),
    [approved, setApproved] = useState(false),
    [replace, setReplace] = useState(false),
    [requestId, setRequestId] = useState(null);
  useEffect(() => {
    setQuote(null);
    setError('');
    setApproved(false);
    setReplace(false);
    setRequestId(null);
  }, [summary.id]);
  async function preview() {
    setError('');
    setSending(true);
    try {
      var r = await fetch(`${api}/api/meetings/${encodeURIComponent(summary.id)}/api`);
      var d = await r.json();
      if (!r.ok) throw Error(d.error);
      setQuote(d);
      setLimit(String(d.suggestedLimitUsd));
      setRequestId(crypto.randomUUID());
    } catch (e) {
      setError(e.message);
    } finally {
      setSending(false);
    }
  }
  async function start() {
    setSending(true);
    setError('');
    try {
      var r = await fetch(`${api}/api/meetings/${encodeURIComponent(summary.id)}/api`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          quoteId: quote.quoteId,
          maxUsd: Number(limit),
          approvePaidApi: approved,
          replaceQueued: replace,
          requestId
        })
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error);
      window.location.href = d.reviewUrl;
    } catch (e) {
      setError(e.message + ' No automatic retry or fallback was made.');
    } finally {
      setSending(false);
    }
  }
  var active = row && ['queued', 'running'].includes(row.status);
  return /*#__PURE__*/React.createElement("section", {
    className: "meeting-processing",
    "aria-label": "Meeting processing"
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("strong", null, "Meeting processing"), /*#__PURE__*/React.createElement("p", null, "Subscription is the default. The same meeting views are available with an explicitly approved paid API run.")), /*#__PURE__*/React.createElement("div", {
    className: "meeting-processing-actions"
  }, /*#__PURE__*/React.createElement("button", {
    disabled: busy || sending || active || !summary.rawNotes?.trim(),
    onClick: onSubscription
  }, "Generate with subscription"), /*#__PURE__*/React.createElement("button", {
    disabled: busy || sending || row?.status === 'running' || !summary.rawNotes?.trim(),
    onClick: preview
  }, "Use paid API for this meeting\u2026")), /*#__PURE__*/React.createElement("p", {
    className: "meeting-processing-help"
  }, "Subscription: Mac awake, online and signed in. API: runs on the server from the saved transcript. Neither mode replaces existing versions."), quote && /*#__PURE__*/React.createElement("form", {
    className: "meeting-api-quote",
    onSubmit: e => {
      e.preventDefault();
      start();
    }
  }, /*#__PURE__*/React.createElement("strong", null, "Review paid generation"), /*#__PURE__*/React.createElement("p", null, quote.model, " \xB7 Planning estimate $", quote.estimatedLowUsd.toFixed(2), "\u2013$", quote.estimatedHighUsd.toFixed(2), ". ", quote.scope), /*#__PURE__*/React.createElement("label", null, "Maximum spend (USD)", /*#__PURE__*/React.createElement("input", {
    type: "number",
    min: "0.01",
    max: "1000",
    step: "0.01",
    required: true,
    value: limit,
    onChange: e => setLimit(e.target.value)
  })), /*#__PURE__*/React.createElement("p", null, "The run stops before a call that could exceed this limit. Completed work stays saved. Actual usage is shown with the output."), /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: replace,
    onChange: e => setReplace(e.target.checked)
  }), " Replace any queued generation for this transcript. Running or uncertain calls cannot be replaced."), /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    required: true,
    checked: approved,
    onChange: e => setApproved(e.target.checked)
  }), " I approve paid API generation up to this limit for this meeting only."), /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("button", {
    disabled: sending || !approved
  }, "Start paid API version"), " ", /*#__PURE__*/React.createElement("button", {
    type: "button",
    onClick: () => setQuote(null)
  }, "Cancel"))), error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, error));
}