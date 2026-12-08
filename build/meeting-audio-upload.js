import React, { useEffect, useState } from 'react';
export function MeetingAudioUpload({
  api
}) {
  var [open, setOpen] = useState(false),
    [file, setFile] = useState(null),
    [quote, setQuote] = useState(null),
    [busy, setBusy] = useState(false),
    [approved, setApproved] = useState(false),
    [error, setError] = useState(''),
    [job, setJob] = useState(() => {
      try {
        return localStorage.getItem('charlie_meeting_audio_job') || '';
      } catch {
        return '';
      }
    }),
    [progress, setProgress] = useState('');
  useEffect(() => {
    if (!job) return;
    var alive = true,
      timer;
    async function poll() {
      try {
        var r = await fetch(`${api}/api/meetings/audio/${job}`);
        var d = await r.json();
        if (!r.ok) throw Error(d.error);
        if (!alive) return;
        setProgress(d.progress || d.status);
        if (d.status === 'prepared') {
          setQuote({
            ...d.quote,
            id: job
          });
          setJob('');
          localStorage.removeItem('charlie_meeting_audio_job');
          setApproved(false);
          return;
        }
        if (d.reviewUrl) {
          localStorage.removeItem('charlie_meeting_audio_job');
          window.location.href = d.reviewUrl;
          return;
        }
        if (d.status === 'needs_attention') {
          setError(d.error);
          return;
        }
      } catch (e) {
        if (alive) setError(e.message + ' Saved job retained; no resubmission.');
      }
      if (alive) timer = setTimeout(poll, 6000);
    }
    poll();
    return () => {
      alive = false;
      clearTimeout(timer);
    };
  }, [job, api]);
  async function prepare() {
    setBusy(true);
    setError('');
    try {
      var fd = new FormData();
      fd.append('file', file);
      var r = await fetch(`${api}/api/meetings/audio/prepare`, {
        method: 'POST',
        body: fd
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error);
      setQuote(d);
      setApproved(false);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  async function start() {
    setBusy(true);
    setError('');
    localStorage.setItem('charlie_meeting_audio_job', quote.id);
    try {
      var r = await fetch(`${api}/api/meetings/audio/${quote.id}`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          approvePaidTranscription: approved,
          maximumUsd: quote.maximumUsd
        })
      });
      var d = await r.json();
      if (!r.ok) throw Error(d.error);
      setJob(quote.id);
      setQuote(null);
    } catch (e) {
      setError(e.message + ' Do not re-upload an uncertain submission; the upload ID is saved.');
      setJob(quote.id);
    } finally {
      setBusy(false);
    }
  }
  return /*#__PURE__*/React.createElement("div", {
    className: "meeting-upload"
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => setOpen(!open)
  }, "Upload audio \xB7 API option"), open && /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("p", null, "For when your Mac is unavailable. Uploading prepares a quote without starting paid transcription. Once the transcript is saved, choose subscription or approve API note generation separately."), /*#__PURE__*/React.createElement("input", {
    "aria-label": "Meeting audio file",
    type: "file",
    accept: "audio/*,.m4a,.mp4",
    disabled: busy || !!job,
    onChange: e => {
      setFile(e.target.files[0]);
      setQuote(null);
    }
  }), /*#__PURE__*/React.createElement("button", {
    disabled: !file || busy || !!job,
    onClick: prepare
  }, busy ? 'Preparing…' : 'Upload and estimate cost'), quote && /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("p", null, Math.round(quote.durationSeconds / 60), " minutes \xB7 ", quote.model, " \xB7 Conservative transcription ceiling $", quote.maximumUsd.toFixed(2), ". Actual usage may be much lower. No legacy generation or note generation is included."), /*#__PURE__*/React.createElement("label", null, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: approved,
    onChange: e => setApproved(e.target.checked)
  }), " Approve paid transcription up to this ceiling for this file."), /*#__PURE__*/React.createElement("button", {
    disabled: !approved || busy,
    onClick: start
  }, "Start paid transcription")), job && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, "Audio job: ", progress || 'Checking saved status…', ". The page can be reopened without resubmitting."), error && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, error)), /*#__PURE__*/React.createElement("style", null, `.meeting-upload{margin-top:10px;font:14px Calibri,Carlito,sans-serif}.meeting-upload>div{max-width:850px;padding:16px;background:#f4f1e9;color:#000;border:1px solid #b7b0a4;border-radius:8px;margin-top:10px}.meeting-upload button{border:1px solid #888;border-radius:6px;padding:8px 12px;margin:4px}.meeting-upload button:disabled{opacity:.5}.meeting-upload label{display:block;margin:12px 0}.meeting-upload p{margin:10px 0}`));
}