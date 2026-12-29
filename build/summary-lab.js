import { MeetingReaderStyle, ReadingIndex } from './meeting-reader';
import { SummaryHeaderActions } from './summary-header-actions';
import { WorkingQA } from './working-qa';
import React, { useEffect, useRef, useState } from 'react';
import { documentHtml, sourceMarkers, emailDocument, labFanoutPlan, labProgressSummary, youtubeLanguagePayload } from './summary-lab-format.mjs';
var ENGLISH_SECTIONS = [['brief', 'Executive Brief', 'brief'], ['bullet_brief', 'Executive Brief · Bullets', 'bullet_brief'], ['takeaways', 'Key Takeaways', 'summary'], ['meeting', 'Meeting Summary', 'meeting_summary'], ['notes', 'Meeting Notes', 'meeting_notes'], ['questions', 'Follow-up Questions', 'questions'], ['assessment', 'Overall Assessment', 'assessment']];
var KOREAN_SECTION = ['korean', 'Korean Interpretation · 한국어 핵심 정리', 'korean_takeaways'];
var sectionsForMode = mode => mode === 'working_qa' ? [['working_qa', 'Q&A · Working Notes', 'working_qa']] : mode === 'korean_only' ? [KOREAN_SECTION, ['notes', 'Meeting Notes · 미팅 노트', 'meeting_notes']] : mode === 'korean_bilingual' ? [...ENGLISH_SECTIONS, KOREAN_SECTION] : ENGLISH_SECTIONS;
var SECTION_STYLE = {
  brief: ['⚡', '34 211 238'],
  bullet_brief: ['⚡', '34 211 238'],
  takeaways: ['📋', '251 191 36'],
  meeting: ['📝', '56 189 248'],
  notes: ['📝', '56 189 248'],
  working_qa: ['📝', '56 189 248'],
  questions: ['❓', '251 191 36'],
  assessment: ['🔍', '251 113 133'],
  korean: ['🌐', '192 132 252']
};
function SectionHeading({
  section,
  label,
  status,
  children
}) {
  var [icon] = SECTION_STYLE[section] || ['📄'];
  return /*#__PURE__*/React.createElement("summary", null, /*#__PURE__*/React.createElement("span", {
    className: "lab-heading-title"
  }, /*#__PURE__*/React.createElement("span", {
    className: "lab-heading-icon",
    "aria-hidden": "true"
  }, icon), /*#__PURE__*/React.createElement("h3", null, label), /*#__PURE__*/React.createElement("svg", {
    className: "chevron",
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "2",
    "aria-hidden": "true"
  }, /*#__PURE__*/React.createElement("path", {
    d: "m6 9 6 6 6-6"
  }))), /*#__PURE__*/React.createElement("span", {
    className: "muted lab-heading-status"
  }, status), children);
}
var INTAKES = [['saved', 'Saved Summary'], ['document', 'Document'], ['audio', 'Audio'], ['youtube', 'YouTube'], ['paste', 'Paste text']];
var PENDING_KEY = 'charlie_summary_lab_pending_intake';
var statusOf = r => r.status === 'complete' ? ['Ready to review', 'ok'] : r.status === 'needs_review' ? ['Review needed', 'live'] : r.status === 'cancelled' ? ['Stopped', 'off'] : r.status === 'failed' ? ['Failed', 'bad'] : r.status === 'queued' ? ['Queued', 'live'] : ['Running', 'live'];
function IntegrityReview({
  row,
  resolve,
  label
}) {
  var [pending, setPending] = useState(false),
    [message, setMessage] = useState('');
  var audit = row.state?.integrity;
  if (!audit?.items?.length) return null;
  var open = audit.items.filter(item => !item.resolved);
  async function record(event, item) {
    event.preventDefault();
    var form = new FormData(event.currentTarget);
    var body = {
      id: item.id,
      reason: form.get('reason'),
      version: audit.decisions.length
    };
    if (form.has('text')) body.text = form.get('text');else body.changes = Object.fromEntries(Object.keys(row.state.sections).filter(k => form.has('change-' + k) && form.get('change-' + k) !== row.state.sections[k]).map(k => [k, form.get('change-' + k)]));
    if (Object.keys(body.changes || {}).length || form.has('text') && body.text !== row.state.sections[item.section]) {
      if (!window.confirm('Save this correction as the section to share? Confirm you checked the revised figures and wording against the source. The original stays in review history.')) return;
    }
    setPending(true);
    setMessage('');
    try {
      await resolve(body);
    } catch (e) {
      setMessage(e.message);
    } finally {
      setPending(false);
    }
  }
  return /*#__PURE__*/React.createElement("section", {
    className: "integrity",
    "aria-label": "Research integrity"
  }, /*#__PURE__*/React.createElement("h3", null, open.length ? 'Review needed · ' + open.length + ' open' : 'Investor review recorded'), /*#__PURE__*/React.createElement("p", null, open.length ? 'Check each finding against the original before sharing. Draft checks can include issues already fixed in revision.' : 'Review history stays private. Investor corrections have not been checked again by a model.'), audit.items.map(item => {
    var key = item.section,
      section = row.state.sections[key];
    var decision = audit.decisions.find(d => d.id === item.id);
    return /*#__PURE__*/React.createElement("details", {
      key: item.id,
      className: "audit",
      open: item === open[0]
    }, /*#__PURE__*/React.createElement("summary", null, decision ? 'Reviewed' : 'Open', " \xB7 ", key === 'source' ? 'Source uncertainties' : key === 'overall' ? 'Final review' : label(key), " \xB7 ", item.notes.length), item.notes.map((note, i) => /*#__PURE__*/React.createElement("div", {
      key: i
    }, /*#__PURE__*/React.createElement("strong", null, note.label), /*#__PURE__*/React.createElement("pre", null, note.detail))), decision ? /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("p", null, "Investor decision \xB7 ", decision.reason), decision.original && /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Before correction"), /*#__PURE__*/React.createElement("pre", null, decision.original)), Object.entries(decision.originals || {}).map(([k, v]) => /*#__PURE__*/React.createElement("details", {
      key: k
    }, /*#__PURE__*/React.createElement("summary", null, "Before correction \xB7 ", label(k)), /*#__PURE__*/React.createElement("pre", null, v)))) : /*#__PURE__*/React.createElement("form", {
      onSubmit: e => record(e, item)
    }, section && /*#__PURE__*/React.createElement("label", null, "Current section \xB7 correct if necessary", /*#__PURE__*/React.createElement("textarea", {
      name: "text",
      key: section,
      defaultValue: section,
      rows: 8,
      required: true
    })), !section && /*#__PURE__*/React.createElement("details", null, /*#__PURE__*/React.createElement("summary", null, "Correct affected sections"), Object.entries(row.state.sections).map(([k, v]) => /*#__PURE__*/React.createElement("label", {
      key: k
    }, label(k), /*#__PURE__*/React.createElement("textarea", {
      key: v,
      name: 'change-' + k,
      defaultValue: v,
      rows: 6
    })))), /*#__PURE__*/React.createElement("label", null, "Evidence checked and reason for your decision", /*#__PURE__*/React.createElement("textarea", {
      name: "reason",
      required: true,
      minLength: 5,
      maxLength: 1500,
      rows: 2,
      placeholder: "Record the source and what you confirmed or corrected."
    })), /*#__PURE__*/React.createElement("button", {
      type: "submit",
      disabled: pending || !!row.archived_at
    }, "Save decision and resolve")));
  }), message && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, message));
}
export function SummaryLab({
  api,
  getKey,
  getGeminiKey,
  renderHtml,
  pickFromICloud
}) {
  var [sharing, setSharing] = useState(false),
    [edits, setEdits] = useState({}),
    [sending, setSending] = useState(false);
  var [sources, setSources] = useState([]),
    [runs, setRuns] = useState([]),
    [id, setId] = useState(''),
    [row, setRow] = useState(null),
    [sid, setSid] = useState(''),
    [source, setSource] = useState(''),
    [title, setTitle] = useState(''),
    [focus, setFocus] = useState(''),
    [compare, setCompare] = useState(false),
    [error, setError] = useState(''),
    [busy, setBusy] = useState(false),
    [feedback, setFeedback] = useState(''),
    [notice, setNotice] = useState(''),
    [importing, setImporting] = useState(false),
    [importStatus, setImportStatus] = useState('');
  var [documents, setDocuments] = useState([]),
    [coverageAccepted, setCoverageAccepted] = useState(false);
  var documentRequest = useRef(null),
    pendingLab = useRef(new Map());
  var [intake, setIntake] = useState('saved'),
    [audioFile, setAudioFile] = useState(null),
    [youtubeUrl, setYoutubeUrl] = useState(''),
    [youtubeTicker, setYoutubeTicker] = useState(''),
    [youtubeKorean, setYoutubeKorean] = useState(false),
    [youtubeKoreanOnly, setYoutubeKoreanOnly] = useState(false),
    [ingest, setIngest] = useState(null);
  var [expanded, setExpanded] = useState({
    brief: true,
    takeaways: true,
    meeting: false,
    questions: false,
    assessment: false,
    korean: true
  });
  // Citations stay in the text and in every export; the reader chooses whether
  // to see them. Browser storage can throw in a private window, so a failure
  // here only means the markers start hidden.
  var [showSrc, setShowSrc] = useState(() => {
    try {
      return localStorage.getItem('charlie.lab.sourceMarkers') === 'on';
    } catch (e) {
      return false;
    }
  });
  var toggleSrc = () => setShowSrc(on => {
    var next = !on;
    try {
      localStorage.setItem('charlie.lab.sourceMarkers', next ? 'on' : 'off');
    } catch (e) {}
    return next;
  });
  var [composerOpen, setComposerOpen] = useState(false);
  var [selected, setSelected] = useState([]),
    [archivedView, setArchivedView] = useState(false);
  var chosen = new Set(selected);
  var [busyKey, setBusyKey] = useState(''),
    [emailOptions, setEmailOptions] = useState(null);
  var markerMode = showSrc ? 'inline' : 'strip';
  var [labModels, setLabModels] = useState([]),
    [model, setModel] = useState('');
  var [defaultModelId, setDefaultModelId] = useState('');
  var audioInput = useRef(null),
    documentInput = useRef(null),
    monitoring = useRef('');
  // With no experiment open the composer is the whole job, so it gets the page.
  // While reading, a 654px form should not compete with the note.
  var reading = !!(row || id),
    showComposer = !reading || composerOpen;
  var visibleSections = sectionsForMode(row?.state?.outputMode || 'english').filter(([key]) => key === 'bullet_brief' ? !row || row.version === 'source-reviewed-lab-v7' || !!row.state?.sections?.bullet_brief : key !== 'notes' || !row || ['source-reviewed-lab-v5', 'source-reviewed-lab-v7'].includes(row.version) || row.state?.sections?.notes);
  async function req(path = '', body) {
    var r = await fetch(`${api}/api/summary-lab${path}`, {
      ...(body ? {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify(body)
      } : {}),
      signal: AbortSignal.timeout(30000)
    });
    var d = await r.json();
    if (!r.ok) throw Error(d.error || 'Request failed');
    return d;
  }
  async function refreshLists() {
    var [a, b] = await Promise.all([req('/sources'), req(archivedView ? '?archived=1' : '')]);
    setSources(a.sources);
    setLabModels(a.models || []);
    setDefaultModelId(a.defaultModel || '');
    setRuns(b.experiments);
  }
  useEffect(() => {
    var active = true;
    async function load() {
      try {
        var [a, b] = await Promise.all([req('/sources'), req(archivedView ? '?archived=1' : '')]);
        if (active) {
          setSources(a.sources);
          setLabModels(a.models || []);
          setDefaultModelId(a.defaultModel || '');
          setRuns(b.experiments);
        }
      } catch (e) {
        if (active) setError(e.message);
      }
    }
    load();
    var t = setInterval(load, 12000);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, [api, archivedView]);
  useEffect(() => {
    if (!id) {
      setRow(null);
      return;
    }
    var active = true;
    setRow(null);
    async function load() {
      try {
        var d = await req('/' + id);
        if (active) setRow(d);
      } catch (e) {
        if (active) setError(e.message);
      }
    }
    load();
    var t = setInterval(load, 6000);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, [id, api]);
  useEffect(() => {
    setFeedback(row?.feedback || '');
    setEmailOptions(null);
    setSharing(false);
    setEdits({});
    setComposerOpen(false);
  }, [row?.id]);

  // sourceJobId is set only when a completed transcription triggers this run.
  // The pending job lives in localStorage, so every tab and every reload
  // resumes it; without the reference each one starts its own paid experiment.
  async function startLab(summaryId, labTitle, outputMode = 'english', labFocus = focus, sourceJobId) {
    var documentMode = !summaryId && intake === 'document';
    var signature = JSON.stringify([documents.map(d => d.id), labTitle || title, labFocus, model, outputMode]);
    if (documentMode && documentRequest.current?.signature !== signature) {
      var pending;
      try {
        pending = JSON.parse(localStorage.getItem('charlie_summary_lab_document_submit') || 'null');
      } catch {}
      documentRequest.current = pending?.signature === signature ? pending : {
        signature,
        id: crypto.randomUUID()
      };
      try {
        localStorage.setItem('charlie_summary_lab_document_submit', JSON.stringify(documentRequest.current));
      } catch {}
    }
    var inputs = {
      summaryId: summaryId || undefined,
      source: summaryId ? undefined : source,
      title: (labTitle || title).trim() || 'Untitled experiment',
      focus: labFocus,
      outputMode,
      sourceJobId,
      model: model || undefined
    };
    // Persist only an opaque request ID keyed by a digest. Lost acknowledgements
    // reuse the intent, while an acknowledged run can be repeated deliberately.
    var requestId, storageKey;
    if (!documentMode && !sourceJobId) {
      var hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(JSON.stringify(inputs)));
      storageKey = 'charlie_lab_pending_' + Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
      try {
        requestId = localStorage.getItem(storageKey);
      } catch {}
      requestId = requestId || pendingLab.current.get(storageKey) || crypto.randomUUID();
      pendingLab.current.set(storageKey, requestId);
      try {
        localStorage.setItem(storageKey, requestId);
      } catch {}
    }
    var d = await req('', {
      ...inputs,
      ...(documentMode ? {
        documentIds: documents.map(d => d.id),
        documentCoverageAccepted: coverageAccepted,
        requestId: documentRequest.current.id
      } : {
        requestId
      }),
      apiKey: getKey()
    });
    if (storageKey) {
      pendingLab.current.delete(storageKey);
      try {
        if (localStorage.getItem(storageKey) === requestId) localStorage.removeItem(storageKey);
      } catch {}
    }
    setId(d.id);
    if (documentMode) {
      try {
        var _pending = JSON.parse(localStorage.getItem('charlie_summary_lab_document_submit') || 'null');
        if (_pending?.id === documentRequest.current.id) localStorage.removeItem('charlie_summary_lab_document_submit');
      } catch {}
    }
    await refreshLists();
    return d;
  }
  async function start() {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await startLab(intake === 'saved' ? sid || undefined : undefined, title, 'english', focus);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  async function importCloud(providedFiles) {
    setImporting(true);
    setError('');
    setImportStatus('Choose documents from iCloud…');
    try {
      var files = Array.isArray(providedFiles) ? providedFiles : await pickFromICloud({
        mode: 'bytes',
        title: 'Summary Lab · choose iCloud documents'
      });
      if (!files?.length) {
        setImportStatus('');
        return;
      }
      if (files.length > 8 || files.reduce((n, f) => n + f.size, 0) > 80 * 1024 * 1024) throw Error('Choose at most 8 files totaling 80 MB.');
      var records = [];
      var _loop = async function () {
        var file = files[i];
        setImportStatus(`Reading ${i + 1} of ${files.length}: ${file.name}`);
        var form = new FormData();
        form.append('file', file);
        var response = await fetch(`${api}/api/summary-lab/documents`, {
          method: 'POST',
          body: form,
          signal: AbortSignal.timeout(120000)
        });
        var data = await response.json();
        if (!response.ok) throw Error(`${file.name}: ${data.error || 'Document import failed.'}`);
        if (!records.some(d => d.id === data.id)) records.push(data);
      };
      for (var i = 0; i < files.length; i++) {
        await _loop();
      }
      if (records.length > 8 || records.reduce((n, d) => n + d.partCount, 0) > 40) throw Error('Choose at most 8 documents and 40 review parts in one experiment.');
      setSid('');
      setSource('');
      setDocuments(records);
      setCoverageAccepted(false);
      documentRequest.current = null;
      if (!title.trim()) setTitle(files[0].name.replace(/\.[^.]+$/, '').slice(0, 300));
      setImportStatus(`Imported ${files.length} document${files.length === 1 ? '' : 's'}. Ready to generate.`);
    } catch (e) {
      setError(`${e.message} No imported documents were applied; your previous source is preserved.`);
      setImportStatus('Import did not finish.');
    } finally {
      setImporting(false);
    }
  }
  async function downloadOriginal(d) {
    try {
      var r = await fetch(`${api}/api/summary-lab/documents/${d.id}/original`);
      if (!r.ok) throw Error('Original download failed.');
      var url = URL.createObjectURL(await r.blob());
      var a = document.createElement('a');
      a.href = url;
      a.download = d.filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
    } catch (e) {
      setError(e.message);
    }
  }
  async function chooseAudioFromCloud() {
    try {
      var files = await pickFromICloud({
        mode: 'bytes',
        title: 'Summary Lab · choose one audio file'
      });
      var file = files?.[0];
      if (!file) return;
      if (!/\.(mp3|mp4|mpeg|mpga|m4a|wav|webm|ogg|flac)$/i.test(file.name)) throw Error('Choose an MP3, M4A, WAV, MP4, MPEG, WebM, OGG or FLAC audio file.');
      setAudioFile(file);
      if (!title.trim()) setTitle(file.name.replace(/\.[^.]+$/, '').slice(0, 300));
    } catch (e) {
      setError(e.message);
    }
  }
  async function monitorJob(jobId, label, jobTitle = title, jobFocus = focus, outputMode = 'english') {
    if (!jobId || monitoring.current === jobId) return;
    monitoring.current = jobId;
    try {
      for (var i = 0; i < 1080; i++) {
        var response = await fetch(`${api}/api/transcribe-audio/${encodeURIComponent(jobId)}`, {
          signal: AbortSignal.timeout(20000)
        });
        var data = await response.json();
        if (!response.ok) throw Error(data.error || 'Processing status is unavailable.');
        var phase = data.status || 'processing';
        setIngest({
          jobId,
          label,
          phase,
          progress: data.progress || ''
        });
        localStorage.setItem(PENDING_KEY, JSON.stringify({
          jobId,
          label,
          title: jobTitle,
          focus: jobFocus,
          outputMode
        }));
        if (['complete', 'done'].includes(phase)) {
          var plan = labFanoutPlan(data);
          if (plan.error) throw Error(plan.error);
          localStorage.removeItem(PENDING_KEY);
          setBusy(true);
          if (plan.adoptId) {
            setId(plan.adoptId);
            await refreshLists();
            setNotice(`${label} was transcribed and saved. Charlie already started its Summary Lab experiment for this recording, so it is shown here instead of starting a second run.`);
          } else {
            setNotice(`${label} was transcribed and saved. Improved analysis is now running.`);
            await startLab(plan.summaryId, jobTitle || label, outputMode, jobFocus, jobId);
          }
          setIngest(null);
          setBusy(false);
          return;
        }
        if (['failed', 'error'].includes(phase)) {
          localStorage.removeItem(PENDING_KEY);
          setIngest(null);
          throw Error(data.error || `${label} processing failed.`);
        }
        await new Promise(resolve => setTimeout(resolve, 5000));
      }
      throw Error(`${label} is still processing after 90 minutes. Its saved job is preserved; reopen Summary Lab to resume checking.`);
    } catch (e) {
      setError(e.message);
      setBusy(false);
    } finally {
      monitoring.current = '';
    }
  }
  useEffect(() => {
    try {
      var pending = JSON.parse(localStorage.getItem(PENDING_KEY) || 'null');
      if (pending?.jobId) {
        if (pending.title) setTitle(pending.title);
        if (pending.focus) setFocus(pending.focus);
        setIngest({
          ...pending,
          phase: 'checking',
          progress: 'Reconnecting to saved job…'
        });
        monitorJob(pending.jobId, pending.label || 'Source', pending.title || '', pending.focus || '', pending.outputMode || 'english');
      }
    } catch {}
  }, [api]);
  async function processAudio() {
    if (!audioFile) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      var form = new FormData();
      form.append('file', audioFile);
      form.append('detailLevel', 'standard');
      form.append('apiKey', getKey() || '');
      form.append('geminiApiKey', getGeminiKey?.() || '');
      form.append('origin', 'summary-lab');
      var response = await fetch(`${api}/api/auto-process-audio`, {
        method: 'POST',
        body: form,
        signal: AbortSignal.timeout(30 * 60 * 1000)
      });
      var data = await response.json();
      if (!response.ok) throw Error(data.error || 'Audio upload failed.');
      var label = audioFile.name,
        jobTitle = title || label;
      localStorage.setItem(PENDING_KEY, JSON.stringify({
        jobId: data.jobId,
        label,
        title: jobTitle,
        focus,
        outputMode: 'english'
      }));
      setBusy(false);
      await monitorJob(data.jobId, label, jobTitle, focus, 'english');
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  }
  async function processYoutube() {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      var language = youtubeLanguagePayload(youtubeKorean, youtubeKoreanOnly);
      var response = await fetch(`${api}/api/youtube-summarize`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          url: youtubeUrl.trim(),
          ticker: youtubeTicker.trim().toUpperCase(),
          generateKorean: language.generateKorean,
          koreanOnly: language.koreanOnly,
          apiKey: getKey()
        }),
        signal: AbortSignal.timeout(30000)
      });
      var data = await response.json();
      if (!response.ok) throw Error(data.error || 'YouTube processing could not start.');
      var label = data.title || 'YouTube video',
        jobTitle = title || label;
      if (!title.trim()) setTitle(label);
      localStorage.setItem(PENDING_KEY, JSON.stringify({
        jobId: data.jobId,
        label,
        title: jobTitle,
        focus,
        outputMode: language.outputMode
      }));
      setBusy(false);
      await monitorJob(data.jobId, label, jobTitle, focus, language.outputMode);
    } catch (e) {
      setError(e.message);
      setBusy(false);
    }
  }
  async function retry() {
    setBusy(true);
    setError('');
    try {
      await req('/' + id + '/retry', {
        apiKey: getKey()
      });
      setRow(await req('/' + id));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  async function stopRun() {
    setBusy(true);
    setError('');
    try {
      await req('/' + id + '/stop', {});
      setNotice('Stopping at the next checkpoint. Completed stages stay saved and you can resume later.');
      setRow(await req('/' + id));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  var state = row?.state || {};
  var [savedParts, setSavedParts] = useState(null);
  useEffect(() => {
    var active = true;
    setSavedParts(null);
    if (intake === 'saved' && sid) req('/estimate', {
      summaryId: sid
    }).then(data => {
      if (active) setSavedParts(data.parts);
    }).catch(() => {});
    return () => {
      active = false;
    };
  }, [sid, intake, api]);
  var parts = React.useMemo(() => {
    if (intake === 'saved') return savedParts;
    if (intake === 'document') return documents.reduce((n, d) => n + d.partCount, 0);
    if (intake !== 'paste' || !source.trim()) return null;
    var text = Array.from(source);
    var n = 0;
    for (var _start = 0; _start < text.length; n++) {
      var end = Math.min(text.length, _start + 20000);
      if (end < text.length) for (var i = end - 1; i >= _start + 10000; i--) if (text[i] === '\n') {
        end = i + 1;
        break;
      }
      _start = end;
    }
    return n;
  }, [intake, savedParts, documents, source]);
  var planned = ENGLISH_SECTIONS.length;
  var shareable = row?.status === 'complete' && row.id === id;
  var progress = labProgressSummary(row || {}, visibleSections.length);
  function openEmail() {
    setEdits({
      ...state.sections
    });
    setSharing(true);
    setCompare(false);
    setExpanded(Object.fromEntries([...visibleSections.map(([key]) => [key, true]), ['qaBranch', true]]));
    setNotice('Review and edit each section before sending. Edits affect this email only.');
  }
  async function sendEmail() {
    if (!shareable) return;
    setSending(true);
    setError('');
    try {
      var creds = JSON.parse(localStorage.getItem('emailCredentials') || '{}');
      if (!creds.email) throw Error('Set your recipient email and Gmail credentials in Settings first.');
      var response = await fetch(`${api}/api/email-summary-section`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          email: creds.email,
          subject: `Summary Lab: ${row.title}`,
          title: row.title,
          section: 'summary_lab',
          content: emailDocument(row.title, visibleSections.map(([k, l]) => [l, edits[k] || '']), renderHtml, markerMode),
          smtpConfig: {
            use_gmail: creds.useGmail,
            gmail_user: creds.gmailUser,
            gmail_app_password: creds.gmailPassword,
            from_email: creds.gmailUser
          }
        })
      });
      var data = await response.json().catch(() => ({}));
      if (!response.ok) throw Error(data.error || 'Email delivery could not be confirmed. Check your inbox before retrying.');
      setNotice(`${visibleSections.length === 1 ? 'The section' : `All ${visibleSections.length} sections`} emailed to ${creds.email}.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setSending(false);
    }
  }
  function emailCredentials(recipient) {
    var creds = JSON.parse(localStorage.getItem('emailCredentials') || '{}');
    if (!recipient && !creds.email) throw Error('Set your recipient email and Gmail credentials in Settings first.');
    return creds;
  }
  function sectionText(key) {
    return (sharing ? edits[key] : state.sections?.[key]) || '';
  }
  function sectionLabel(key) {
    return visibleSections.find(s => s[0] === key)?.[1] || 'Section';
  }
  async function sendSection(key, to, subject, override) {
    if (!override && !shareable) throw Error('Resolve open findings before sending.');
    var text = override?.text ?? sectionText(key);
    var label = override?.label ?? sectionLabel(key);
    if (!text.trim()) throw Error('That section has not finished generating.');
    var creds = emailCredentials(to);
    var response = await fetch(`${api}/api/email-summary-section`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json'
      },
      body: JSON.stringify({
        email: to || creds.email,
        subject: subject || `${label}: ${row.title}`,
        title: row.title,
        section: 'summary_lab',
        content: emailDocument(row.title, [[label, text]], renderHtml, markerMode),
        smtpConfig: {
          use_gmail: creds.useGmail,
          gmail_user: creds.gmailUser,
          gmail_app_password: creds.gmailPassword,
          from_email: creds.gmailUser
        }
      })
    });
    var data = await response.json().catch(() => ({}));
    if (!response.ok || data.error) throw Error(data.error || 'The email could not be sent.');
  }
  async function quickEmailSection(key) {
    setBusyKey(key + ':email');
    setError('');
    setNotice('');
    try {
      await sendSection(key);
      setNotice(`${sectionLabel(key)} emailed.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusyKey('');
    }
  }
  var emailRecipientRef = useRef(null);
  useEffect(() => {
    if (emailOptions) {
      emailRecipientRef.current?.scrollIntoView({
        block: 'center'
      });
      emailRecipientRef.current?.focus();
    }
  }, [emailOptions?.key]);
  function openSectionEmailOptions(key, override) {
    setError('');
    var to = '';
    try {
      to = JSON.parse(localStorage.getItem('emailCredentials') || '{}').email || '';
    } catch {}
    var label = override?.label ?? sectionLabel(key);
    setEmailOptions({
      key,
      label,
      override,
      to,
      subject: `${label}: ${row.title}`
    });
  }
  async function sendSectionWithOptions() {
    var {
      key,
      to,
      subject,
      label,
      override
    } = emailOptions;
    setBusyKey(key + ':email');
    setError('');
    try {
      await sendSection(key, to.trim(), subject.trim(), override);
      setEmailOptions(null);
      setNotice(`${label} emailed to ${to.trim()}.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusyKey('');
    }
  }
  async function saveSection(key) {
    setBusyKey(key + ':save');
    setError('');
    setNotice('');
    try {
      var d = await req(`/${id}/save-to-icloud`, {
        section: key
      });
      setNotice(`Queued for iCloud: ${d.filename}. Your Mac agent saves it within about 15 seconds.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusyKey('');
    }
  }
  async function archiveSelected(restore = false) {
    if (!selected.length) return;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      var d = await req('/archive', {
        ids: selected,
        restore
      });
      var moved = (restore ? d.restored : d.archived) || [];
      if (id && moved.includes(id)) {
        setId('');
        setRow(null);
      }
      setSelected([]);
      setRuns(current => current.filter(r => !moved.includes(r.id)));
      setNotice(`${moved.length} experiment${moved.length === 1 ? '' : 's'} ${restore ? 'restored' : 'archived'}. Nothing was deleted.`);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  function toggleChosen(rid) {
    setSelected(current => current.includes(rid) ? current.filter(x => x !== rid) : [...current, rid]);
  }
  async function copy(all = false, key = 'brief') {
    if (!shareable) return;
    try {
      var items = all ? visibleSections.map(([k, l]) => [l, (sharing ? edits[k] : state.sections?.[k]) || '']) : [[visibleSections.find(s => s[0] === key)?.[1] || '', (sharing ? edits[key] : state.sections?.[key]) || '']];
      var html = emailDocument(row.title, items, renderHtml, markerMode);
      var doc = new DOMParser().parseFromString(html, 'text/html');
      doc.querySelectorAll('p,h1,h2,h3,li,blockquote').forEach(el => el.append('\n'));
      var plain = doc.body.textContent || '';
      if (window.ClipboardItem && navigator.clipboard.write) await navigator.clipboard.write([new ClipboardItem({
        'text/html': new Blob([html], {
          type: 'text/html'
        }),
        'text/plain': new Blob([plain], {
          type: 'text/plain'
        })
      })]);else await navigator.clipboard.writeText(plain);
      setNotice('Formatted notes copied.');
    } catch {
      setError('Clipboard unavailable. Select the note text to copy.');
    }
  }
  function download() {
    var url = URL.createObjectURL(new Blob([JSON.stringify(row, null, 2)], {
      type: 'application/json'
    }));
    var a = document.createElement('a');
    a.href = url;
    a.download = `Summary-Lab-${id}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  var canGenerate = intake === 'saved' && !!sid || intake === 'paste' && !!source.trim() || intake === 'document' && documents.length > 0 && coverageAccepted;
  return /*#__PURE__*/React.createElement("main", {
    className: showSrc ? "summary-lab meeting-reader show-src" : "summary-lab meeting-reader"
  }, /*#__PURE__*/React.createElement("style", null, `.summary-lab{box-sizing:border-box;--lab-border:var(--line,rgba(153,142,119,.35));--lab-accent:var(--accent,#c9a857);--lab-accent-ink:var(--accent-ink,#18150f);--lab-field:var(--surface,var(--bg-secondary,#211e18));--lab-paper:#fff;--lab-paper-ink:#242424;--lab-paper-line:#dedbd4;--lab-paper-faint:#8a8577;max-width:1500px;margin:0 auto;height:100%;min-height:0;overflow-y:auto;overflow-x:hidden;overscroll-behavior-y:contain;padding:32px;color:var(--text-primary,#e9e2d3);width:100%;min-width:0}.summary-lab *{box-sizing:border-box}.summary-lab h1,.summary-lab h2{font-family:Georgia,serif;line-height:1.2}.summary-lab h1{font-size:38px;margin:8px 0 14px}.summary-lab h2{font-size:24px;margin:0 0 18px}.summary-lab p{line-height:1.65}.summary-lab .muted{opacity:.72;font-size:13px}.summary-lab .eyebrow{color:var(--lab-accent);letter-spacing:.13em;text-transform:uppercase;font-size:11px}.summary-lab .layout{display:grid;grid-template-columns:330px minmax(0,1fr);gap:24px;margin-top:28px}.summary-lab .layout.idle{grid-template-columns:minmax(0,1fr);max-width:900px;margin-left:auto;margin-right:auto}.summary-lab .layout.idle .intake-grid{grid-template-columns:repeat(5,minmax(0,1fr))}.summary-lab .field-pair{display:grid;gap:0 18px}.summary-lab .layout.idle .field-pair{grid-template-columns:repeat(2,minmax(0,1fr))}.summary-lab .layout.idle .dropzone{padding:26px}.summary-lab .panel{border:1px solid var(--lab-border);border-radius:14px;padding:24px;background:rgba(127,115,89,.045);min-width:0}.summary-lab label{display:block;font-size:13px;margin:16px 0 6px}.summary-lab input,.summary-lab select,.summary-lab textarea{width:100%;padding:11px;border:1px solid var(--lab-border);border-radius:7px;background:var(--lab-field);color:inherit;font:inherit;min-width:0}.summary-lab .check-row{display:flex;align-items:flex-start;gap:9px;margin:14px 0 0;line-height:1.45;cursor:pointer}.summary-lab .check-row.nested{margin:9px 0 0 26px}.summary-lab .check-row input[type=checkbox]{width:17px;height:17px;min-width:17px;margin:1px 0 0;padding:0;accent-color:var(--lab-accent)}.summary-lab select option{background:var(--lab-field);color:var(--text-primary,#e9e2d3)}.summary-lab button{padding:10px 14px;min-height:44px;border:1px solid var(--lab-border);border-radius:7px;font:inherit;cursor:pointer;background:transparent;color:inherit}.summary-lab button:focus-visible,.summary-lab input:focus-visible,.summary-lab textarea:focus-visible,.summary-lab select:focus-visible{outline:2px solid var(--lab-accent);outline-offset:3px}.summary-lab button:disabled{opacity:.45;cursor:default}.summary-lab button.primary,.summary-lab button[aria-pressed=true]{background:var(--lab-accent);color:var(--lab-accent-ink)}.summary-lab .controls{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}.summary-lab .intake-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin-bottom:16px}.summary-lab .intake-grid button{padding:8px;min-height:38px;font-size:12px}.summary-lab .dropzone{padding:18px;border:1px dashed var(--lab-border);border-radius:10px;text-align:center;background:color-mix(in srgb,var(--lab-accent) 4%,transparent)}.summary-lab .experiment{display:block;width:100%;text-align:left;margin:10px 0;overflow-wrap:anywhere}
.summary-lab .layout.reading{grid-template-columns:minmax(0,1fr)}
.summary-lab .layout.reading>section,.summary-lab .layout.reading>aside{max-width:1120px;margin-left:auto;margin-right:auto;width:100%}
.summary-lab .commandbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:18px;padding:10px 12px;border:1px solid var(--lab-border);border-radius:12px;background:color-mix(in srgb,var(--lab-accent) 4%,transparent)}
.summary-lab .commandbar select{flex:1 1 260px;width:auto;min-height:44px}
.summary-lab .visually-hidden{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
.summary-lab .controls.section-actions{margin:0 0 14px;justify-content:flex-end;gap:6px}
.summary-lab .controls.section-actions button{min-height:36px;padding:7px 11px;font-size:12px}
.summary-lab .email-options{margin:14px 0;border-color:var(--lab-accent)}
.summary-lab .email-options .controls{margin-bottom:0}
.summary-lab .panel-head{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:12px}
.summary-lab button.quiet{min-height:36px;padding:6px 10px;font-size:12px;border-color:transparent;opacity:.8}
.summary-lab button.quiet:hover{opacity:1;border-color:var(--lab-border)}
.summary-lab .controls.selection{align-items:center;padding:10px 12px;border:1px solid var(--lab-accent);border-radius:10px;background:color-mix(in srgb,var(--lab-accent) 8%,transparent)}
.summary-lab .integrity{border:1px solid var(--lab-accent);border-radius:12px;padding:16px;margin:16px 0;overflow-wrap:anywhere}
.summary-lab .integrity pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:16rem;overflow:auto}
.summary-lab .integrity textarea{width:100%;box-sizing:border-box;display:block;margin:8px 0 16px}
.summary-lab ul.experiments{list-style:none;margin:0;padding:0}
.summary-lab ul.experiments li{display:flex;align-items:center;gap:10px;margin:8px 0;border-radius:10px;padding:2px}
.summary-lab ul.experiments li.chosen{background:color-mix(in srgb,var(--lab-accent) 10%,transparent)}
.summary-lab ul.experiments input[type=checkbox]{width:17px;height:17px;min-width:17px;accent-color:var(--lab-accent);margin:0 0 0 6px}
.summary-lab ul.experiments .experiment{margin:0;display:grid;gap:6px;border-color:transparent}
.summary-lab ul.experiments .experiment:hover{border-color:var(--lab-border)}
.summary-lab .experiment-title{line-height:1.4}
.summary-lab .meta{display:flex;align-items:center;gap:8px;flex-wrap:wrap;font-size:12px}
.summary-lab .chip{font-size:10px;letter-spacing:.09em;text-transform:uppercase;padding:3px 7px;border-radius:999px;border:1px solid currentColor;white-space:nowrap}
.summary-lab .chip.ok{color:var(--pos,#7fae7a)}
.summary-lab .chip.live{color:var(--lab-accent)}
.summary-lab .chip.off{color:var(--muted,#9b9384)}
.summary-lab .chip.bad{color:var(--neg,#c4776b)}.summary-lab .reader{font-family:Calibri,Carlito,Arial,sans-serif;font-size:11pt;line-height:1.55;overflow-wrap:anywhere;max-width:94ch;background:var(--lab-paper);color:var(--lab-paper-ink);padding:28px;border:1px solid var(--lab-paper-line);border-radius:4px;margin-left:auto;margin-right:auto}
.summary-lab sup.src{display:none}
.summary-lab.show-src sup.src{display:inline;font-size:9px;font-weight:700;letter-spacing:.04em;color:var(--lab-paper-faint);margin-left:1px;vertical-align:super;line-height:0}.summary-lab .working-notes .reader,.summary-lab .working-notes .reader *{color:#000;font-family:Calibri,Carlito,Arial,sans-serif}.summary-lab .reader h1,.summary-lab .reader h2,.summary-lab .reader h3,.summary-lab .reader h4{font:700 11pt/1.5 Calibri,Carlito,Arial,sans-serif;margin:20px 0 8px}.summary-lab .reader p{margin:0 0 12px;line-height:1.55}.summary-lab .reader ul,.summary-lab .reader ol{padding-left:23px;margin:10px 0 16px}.summary-lab .reader li{margin:6px 0}.summary-lab .reader blockquote{border-left:3px solid var(--lab-paper-faint);padding-left:14px;margin:14px 0}.summary-lab .reader table{display:block;max-width:100%;overflow:auto;border-collapse:collapse}.summary-lab .reader th,.summary-lab .reader td{border:1px solid var(--lab-paper-line);padding:7px 9px;text-align:left}.summary-lab .email-editor{font:11pt/1.5 Calibri,Carlito,Arial,sans-serif;min-height:220px}.summary-lab .pair{display:grid;gap:24px;grid-template-columns:repeat(2,minmax(0,1fr))}.summary-lab .status{padding:14px;border-left:3px solid var(--lab-accent);background:color-mix(in srgb,var(--lab-accent) 9%,transparent);margin:16px 0;overflow-wrap:anywhere}.summary-lab details.lab-section{border:1px solid var(--lab-border);border-radius:12px;margin:16px 0;padding:0;overflow:hidden}.summary-lab details.lab-section>summary{list-style:none;cursor:pointer;padding:12px 16px;min-height:56px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;background:rgb(var(--section-color)/.15);border-bottom:1px solid rgb(var(--section-color)/.2)}.summary-lab details.lab-section>summary::-webkit-details-marker{display:none}.summary-lab .section-body{padding:18px}.summary-lab .lab-heading-title{flex:1 1 200px;display:flex;align-items:center;gap:8px;min-width:0}.summary-lab .lab-heading-title h3{font:600 16px/1.4 var(--font-ui,Arial,sans-serif);color:rgb(var(--section-color));margin:0;overflow-wrap:anywhere}.summary-lab .lab-heading-icon{font-size:18px;flex-shrink:0}.summary-lab .lab-heading-status{flex-shrink:0;font-family:var(--font-ui,Arial,sans-serif)}.summary-lab .chevron{width:20px;height:20px;flex-shrink:0;color:var(--muted,#94a3b8);transition:transform .18s ease}.summary-lab details.lab-section[open]>summary .chevron{transform:rotate(180deg)}.summary-lab details.lab-section>summary:focus-visible{outline:2px solid var(--lab-accent);outline-offset:-3px}.summary-lab details.lab-section>summary:hover{filter:brightness(1.1)}.summary-lab details.audit{border-top:1px solid var(--lab-border);padding:16px 0;margin-top:16px}.summary-lab pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;line-height:1.7}.summary-lab .original{overflow-wrap:anywhere;line-height:1.8}.summary-lab .original table{display:block;overflow:auto;max-width:100%}@media(max-width:900px){.summary-lab{padding:18px 18px 112px}.summary-lab .layout,.summary-lab .pair{grid-template-columns:1fr}.summary-lab .layout.idle{max-width:none}.summary-lab .layout.idle .intake-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.summary-lab .layout.idle .field-pair{grid-template-columns:1fr}.summary-lab h1{font-size:30px}.summary-lab .panel{padding:18px}.summary-lab .reader{padding:20px}.summary-lab .intake-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:600px){.summary-lab{padding:10px 8px 112px}.summary-lab .panel{padding:14px 10px}.summary-lab .reader{padding:16px 12px}.summary-lab .section-body{padding:12px 8px}.summary-lab details.lab-section>summary{padding:12px 12px}.summary-lab h1{font-size:26px}.summary-lab .status{padding:12px 10px}.summary-lab details.audit{padding:12px 0}.summary-lab .controls.section-actions{justify-content:stretch}.summary-lab .controls.section-actions button{flex:1 1 auto}}`), /*#__PURE__*/React.createElement(MeetingReaderStyle, null), /*#__PURE__*/React.createElement("div", {
    className: "eyebrow"
  }, "Charlie / Research experiments"), /*#__PURE__*/React.createElement("h1", null, "Summary Lab"), /*#__PURE__*/React.createElement("p", null, "Read thoroughly. Preserve what was said. Separate what it means."), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "An independent trial with seven sections, including a concise bullet brief and detailed shorthand Meeting Notes, and optional Korean interpretation. Original summaries and automatic workflows remain unchanged."), error && /*#__PURE__*/React.createElement("div", {
    role: "alert",
    className: "status"
  }, error, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("button", {
    onClick: () => setError(''),
    "aria-label": "Dismiss error"
  }, "Dismiss"))), ingest && /*#__PURE__*/React.createElement("div", {
    className: "status",
    role: "status"
  }, /*#__PURE__*/React.createElement("strong", null, ingest.label), /*#__PURE__*/React.createElement("div", null, ingest.progress || ingest.phase), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "You can leave this page. Charlie keeps the saved job and Summary Lab reconnects when you return.")), /*#__PURE__*/React.createElement("div", {
    className: reading ? 'layout reading' : 'layout idle'
  }, /*#__PURE__*/React.createElement("aside", null, reading && /*#__PURE__*/React.createElement("div", {
    className: "commandbar"
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => {
      setId('');
      setRow(null);
      setNotice('');
    }
  }, "\u2190 All experiments"), /*#__PURE__*/React.createElement("label", {
    className: "visually-hidden",
    htmlFor: "lab-switch"
  }, "Open experiment"), /*#__PURE__*/React.createElement("select", {
    id: "lab-switch",
    value: id,
    onChange: e => {
      setId(e.target.value);
      setNotice('');
    }
  }, !runs.some(r => r.id === id) && /*#__PURE__*/React.createElement("option", {
    value: id
  }, row?.title || 'This experiment'), runs.map(r => /*#__PURE__*/React.createElement("option", {
    key: r.id,
    value: r.id
  }, r.title, " \u2014 ", statusOf(r)[0]))), /*#__PURE__*/React.createElement("button", {
    onClick: () => setComposerOpen(open => !open),
    "aria-pressed": composerOpen
  }, "New experiment")), showComposer && /*#__PURE__*/React.createElement("section", {
    className: "panel"
  }, /*#__PURE__*/React.createElement("h2", null, "Add a source"), /*#__PURE__*/React.createElement("div", {
    className: "intake-grid",
    role: "group",
    "aria-label": "Source type"
  }, INTAKES.map(([key, label]) => /*#__PURE__*/React.createElement("button", {
    key: key,
    "aria-pressed": intake === key,
    onClick: () => {
      setIntake(key);
      setError('');
    }
  }, label))), intake === 'saved' && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-source"
  }, "Saved transcript or document"), /*#__PURE__*/React.createElement("select", {
    id: "lab-source",
    value: sid,
    onChange: e => setSid(e.target.value)
  }, /*#__PURE__*/React.createElement("option", {
    value: ""
  }, "Choose a saved Summary\u2026"), sources.map(s => /*#__PURE__*/React.createElement("option", {
    key: s.id,
    value: s.id
  }, s.title)))), intake === 'document' && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("div", {
    className: "dropzone"
  }, /*#__PURE__*/React.createElement("strong", null, "PDF, images, Word, PowerPoint, Excel or text"), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Originals are preserved. PDFs and images are reviewed visually. Office files include structured text, chart data and embedded images; export to PDF when layout or chart appearance matters. Up to 8 files, 20 MB each and 40 review parts. Use Audio for recordings."), /*#__PURE__*/React.createElement("input", {
    ref: documentInput,
    type: "file",
    multiple: true,
    accept: ".pdf,.png,.jpg,.jpeg,.webp,.gif,.docx,.pptx,.xlsx,.txt,.md,.csv,.tsv,.json,.html",
    style: {
      display: 'none'
    },
    onChange: e => {
      importCloud(Array.from(e.target.files || []));
      e.target.value = '';
    }
  }), /*#__PURE__*/React.createElement("button", {
    disabled: busy || importing,
    onClick: () => documentInput.current?.click()
  }, "Choose files on this device"), /*#__PURE__*/React.createElement("button", {
    disabled: busy || importing,
    onClick: importCloud
  }, importing ? 'Importing…' : 'Browse iCloud documents')), importStatus && /*#__PURE__*/React.createElement("p", {
    role: "status",
    className: "muted"
  }, importStatus), documents.map(d => /*#__PURE__*/React.createElement("div", {
    key: d.id,
    className: "panel"
  }, /*#__PURE__*/React.createElement("strong", null, d.filename), /*#__PURE__*/React.createElement("p", null, d.pages ? `${d.pages} pages · ` : '', d.partCount, " review parts \xB7 ", d.visualParts, " visual parts"), d.limitations.map((v, i) => /*#__PURE__*/React.createElement("p", {
    key: i,
    className: "muted"
  }, v)))), !!documents.length && /*#__PURE__*/React.createElement("label", {
    className: "check-row"
  }, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: coverageAccepted,
    onChange: e => setCoverageAccepted(e.target.checked)
  }), /*#__PURE__*/React.createElement("span", null, "I reviewed the coverage. Generate will start paid analysis: the estimate below includes drafting and revision. Visual pages add input tokens; actual cost is recorded. Import itself uses no model calls."))), intake === 'paste' && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-text"
  }, "Complete source text"), /*#__PURE__*/React.createElement("textarea", {
    id: "lab-text",
    rows: 9,
    value: source,
    onChange: e => setSource(e.target.value),
    placeholder: "Paste a transcript or document text\u2026"
  }), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, source.length.toLocaleString(), " characters \xB7 no silent cutoff")), intake === 'audio' && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("input", {
    ref: audioInput,
    type: "file",
    hidden: true,
    accept: ".mp3,.mp4,.mpeg,.mpga,.m4a,.wav,.webm,.ogg,.flac",
    onChange: e => {
      var file = e.target.files?.[0];
      if (file) {
        setAudioFile(file);
        if (!title.trim()) setTitle(file.name.replace(/\.[^.]+$/, '').slice(0, 300));
      }
    }
  }), /*#__PURE__*/React.createElement("div", {
    className: "dropzone"
  }, /*#__PURE__*/React.createElement("strong", null, audioFile?.name || 'Audio recording'), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "MP3, M4A, WAV, MP4, MPEG, WebM, OGG or FLAC. The full transcript is saved before improved analysis begins."), /*#__PURE__*/React.createElement("div", {
    className: "controls"
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => audioInput.current?.click()
  }, "Choose file"), /*#__PURE__*/React.createElement("button", {
    onClick: chooseAudioFromCloud
  }, "Browse iCloud")), audioFile && /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, (audioFile.size / 1024 / 1024).toFixed(1), " MB")), !getGeminiKey?.() && /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Audio transcription requires the Gemini key configured in Settings.")), intake === 'youtube' && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-youtube"
  }, "YouTube link"), /*#__PURE__*/React.createElement("input", {
    id: "lab-youtube",
    type: "url",
    value: youtubeUrl,
    onChange: e => setYoutubeUrl(e.target.value),
    placeholder: "https://www.youtube.com/watch?v=\u2026"
  }), /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-youtube-ticker"
  }, "Ticker \xB7 optional"), /*#__PURE__*/React.createElement("input", {
    id: "lab-youtube-ticker",
    value: youtubeTicker,
    maxLength: 8,
    onChange: e => setYoutubeTicker(e.target.value.toUpperCase()),
    placeholder: "ABT"
  }), /*#__PURE__*/React.createElement("label", {
    className: "check-row"
  }, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: youtubeKorean,
    onChange: e => {
      setYoutubeKorean(e.target.checked);
      if (!e.target.checked) setYoutubeKoreanOnly(false);
    }
  }), /*#__PURE__*/React.createElement("span", null, /*#__PURE__*/React.createElement("strong", null, "\uD55C\uAD6D\uC5B4 \uD575\uC2EC \uC815\uB9AC\uB3C4 \uD568\uAED8 \uC0DD\uC131"), /*#__PURE__*/React.createElement("br", null), /*#__PURE__*/React.createElement("span", {
    className: "muted"
  }, "English analysis plus a source-reviewed Korean interpretation."))), youtubeKorean && /*#__PURE__*/React.createElement("label", {
    className: "check-row nested"
  }, /*#__PURE__*/React.createElement("input", {
    type: "checkbox",
    checked: youtubeKoreanOnly,
    onChange: e => setYoutubeKoreanOnly(e.target.checked)
  }), /*#__PURE__*/React.createElement("span", null, /*#__PURE__*/React.createElement("strong", null, "\uD55C\uAD6D\uC5B4\uB9CC \uC0DD\uC131"), /*#__PURE__*/React.createElement("br", null), /*#__PURE__*/React.createElement("span", {
    className: "muted"
  }, "Skip the five English sections and generate only the Korean interpretation."))), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Charlie retrieves the available transcript through your connected Mac, saves it, then starts the improved analysis in the selected language.")), labModels.length > 1 && /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-model"
  }, "Model"), /*#__PURE__*/React.createElement("select", {
    id: "lab-model",
    value: model,
    onChange: e => setModel(e.target.value)
  }, /*#__PURE__*/React.createElement("option", {
    value: ""
  }, "Default (", labModels.find(m => m.model === defaultModelId)?.label || 'server default', ")"), labModels.map(m => /*#__PURE__*/React.createElement("option", {
    key: m.model,
    value: m.model
  }, m.label, m.note ? ` — ${m.note}` : ''))), /*#__PURE__*/React.createElement("p", {
    className: "muted",
    style: {
      marginTop: 6
    }
  }, "Applies to this experiment only. The default is unchanged.")), /*#__PURE__*/React.createElement("div", {
    className: "field-pair"
  }, /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-title"
  }, "Experiment name"), /*#__PURE__*/React.createElement("input", {
    id: "lab-title",
    value: title,
    maxLength: 300,
    onChange: e => setTitle(e.target.value),
    placeholder: "MMM conference \xB7 first trial"
  })), /*#__PURE__*/React.createElement("div", null, /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-focus"
  }, "Optional emphasis"), /*#__PURE__*/React.createElement("textarea", {
    id: "lab-focus",
    rows: 3,
    maxLength: 4000,
    value: focus,
    onChange: e => setFocus(e.target.value),
    placeholder: "Preserve the segment detail and management\u2019s margin explanation."
  }))), !!parts && /*#__PURE__*/React.createElement("div", {
    className: "status"
  }, "Estimated ", parts * (planned + 1) + 2 * planned + 1, " model calls \xB7 ", parts, " source parts \xB7 ", planned, " sections", /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, parts, " readings + ", parts * planned, " original checks + ", planned * 2, " drafts and revisions + 1 final review. Long-source consolidation and repairs may add calls.")), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Thorough review makes several passes over the complete source. Long transcripts take longer and remain saved if you leave."), intake === 'audio' ? /*#__PURE__*/React.createElement("button", {
    className: "primary",
    disabled: busy || !audioFile || !getGeminiKey?.(),
    onClick: processAudio
  }, busy ? 'Starting…' : 'Transcribe and analyze') : intake === 'youtube' ? /*#__PURE__*/React.createElement("button", {
    className: "primary",
    disabled: busy || !youtubeUrl.trim(),
    onClick: processYoutube
  }, busy ? 'Starting…' : 'Fetch transcript and analyze') : /*#__PURE__*/React.createElement("button", {
    className: "primary",
    disabled: busy || importing || !canGenerate,
    onClick: start
  }, busy ? 'Starting…' : 'Generate all sections')), reading && row?.state?.documents && /*#__PURE__*/React.createElement("section", {
    className: "panel"
  }, /*#__PURE__*/React.createElement("h2", null, "Original source coverage"), (row.state.sourceParts || []).map(p => /*#__PURE__*/React.createElement("p", {
    key: p.id
  }, "[", p.id, "] ", p.label, " \xB7 ", p.visual ? 'visual review' : 'text review')), row.state.documents.map(d => /*#__PURE__*/React.createElement("p", {
    key: d.id
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => downloadOriginal(d)
  }, "Download ", d.filename), " \xB7 ", d.limitations.join(' ')))), !reading && /*#__PURE__*/React.createElement("section", {
    className: "panel",
    style: {
      marginTop: 20
    }
  }, /*#__PURE__*/React.createElement("div", {
    className: "panel-head"
  }, /*#__PURE__*/React.createElement("h2", {
    style: {
      margin: 0
    }
  }, archivedView ? 'Archived' : 'Experiments'), /*#__PURE__*/React.createElement("button", {
    className: "quiet",
    "aria-pressed": archivedView,
    onClick: () => {
      setArchivedView(v => !v);
      setSelected([]);
      setNotice('');
    }
  }, archivedView ? 'Show active' : 'Show archived')), !runs.length && /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, archivedView ? 'Nothing archived.' : 'Your experiments will appear here.'), !!selected.length && /*#__PURE__*/React.createElement("div", {
    className: "controls selection",
    role: "status"
  }, /*#__PURE__*/React.createElement("span", null, selected.length, " selected"), /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: () => archiveSelected(archivedView)
  }, archivedView ? 'Restore' : 'Archive'), /*#__PURE__*/React.createElement("button", {
    className: "quiet",
    onClick: () => setSelected([])
  }, "Clear")), !!runs.length && /*#__PURE__*/React.createElement("p", {
    className: "muted",
    style: {
      marginTop: 0
    }
  }, "Archiving hides an experiment. The saved Summary, its transcript and the iCloud original stay untouched."), /*#__PURE__*/React.createElement("ul", {
    className: "experiments"
  }, runs.map(r => {
    var [label, tone] = statusOf(r);
    return /*#__PURE__*/React.createElement("li", {
      key: r.id,
      className: chosen.has(r.id) ? 'chosen' : ''
    }, /*#__PURE__*/React.createElement("input", {
      type: "checkbox",
      checked: chosen.has(r.id),
      onChange: () => toggleChosen(r.id),
      "aria-label": `Select ${r.title}`
    }), /*#__PURE__*/React.createElement("button", {
      className: "experiment",
      "aria-pressed": id === r.id,
      onClick: () => {
        setId(r.id);
        setNotice('');
      }
    }, /*#__PURE__*/React.createElement("span", {
      className: "experiment-title"
    }, r.title), /*#__PURE__*/React.createElement("span", {
      className: "meta"
    }, /*#__PURE__*/React.createElement("span", {
      className: 'chip ' + tone
    }, label), r.automatic && /*#__PURE__*/React.createElement("span", {
      className: "muted"
    }, "Auto from SUMMARIES"), /*#__PURE__*/React.createElement("span", {
      className: "muted"
    }, new Date(r.created_at).toLocaleDateString()))));
  })))), reading && /*#__PURE__*/React.createElement("section", {
    className: "panel"
  }, !row ? /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("div", {
    className: "eyebrow"
  }, "Independent source review"), /*#__PURE__*/React.createElement("h2", {
    style: {
      marginTop: 12
    }
  }, "Loading experiment\u2026"), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Reconnecting to the saved experiment.")) : /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("div", {
    className: "eyebrow"
  }, row.version, " \xB7 ", row.model), /*#__PURE__*/React.createElement("h2", {
    style: {
      marginTop: 12
    }
  }, row.title), /*#__PURE__*/React.createElement("div", {
    className: "status",
    role: "status"
  }, row.error || state.progress || 'Queued', /*#__PURE__*/React.createElement("div", {
    className: "muted"
  }, row.status === 'needs_review' ? 'Generated · review needed' : row.status === 'complete' ? 'Generation complete · check evidence before use' : progress.detail), row.status !== 'needs_review' && progress.blocked && /*#__PURE__*/React.createElement("p", {
    className: "muted",
    style: {
      marginBottom: 0
    }
  }, progress.blocked)), /*#__PURE__*/React.createElement(IntegrityReview, {
    key: row.id,
    row: row,
    label: sectionLabel,
    resolve: async body => {
      await req('/' + row.id + '/integrity', body);
      var fresh = await req('/' + row.id);
      setRow(old => old?.id === fresh.id ? fresh : old);
      await refreshLists();
    }
  }), row.uncertainStage && (row.status === 'failed' || row.status === 'cancelled' || Date.now() - new Date(row.updated_at).getTime() > 180000) && /*#__PURE__*/React.createElement("p", {
    role: "alert"
  }, "Unconfirmed call \xB7 ", row.uncertainStage, ". Check the provider receipt before starting another job."), !row.uncertainStage && row.status !== 'needs_review' && (row.status === 'failed' || row.status === 'cancelled' || row.status !== 'complete' && Date.now() - new Date(row.updated_at).getTime() > 180000) && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: retry
  }, "Resume saved experiment"), (row.status === 'queued' || row.status === 'running') && !row.cancel_requested && /*#__PURE__*/React.createElement("button", {
    disabled: busy,
    onClick: stopRun
  }, "Stop this experiment"), row.cancel_requested && row.status !== 'cancelled' && /*#__PURE__*/React.createElement("p", {
    className: "muted",
    role: "status"
  }, "Stopping at the next checkpoint\u2026"), /*#__PURE__*/React.createElement("div", {
    className: "controls"
  }, /*#__PURE__*/React.createElement("button", {
    disabled: !Object.keys(row.baseline || {}).length,
    "aria-pressed": compare,
    onClick: () => setCompare(!compare)
  }, "Compare with original"), /*#__PURE__*/React.createElement("button", {
    disabled: !shareable,
    onClick: () => copy(true)
  }, "Copy all"), /*#__PURE__*/React.createElement("button", {
    disabled: !shareable || sending,
    onClick: openEmail
  }, "Email all sections"), /*#__PURE__*/React.createElement("button", {
    onClick: download
  }, "Download experiment")), emailOptions && /*#__PURE__*/React.createElement("div", {
    className: "panel email-options",
    role: "dialog",
    "aria-label": "Email options"
  }, /*#__PURE__*/React.createElement("h2", {
    style: {
      marginBottom: 12
    }
  }, "Email ", emailOptions.label), /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-email-to"
  }, "Recipient"), /*#__PURE__*/React.createElement("input", {
    ref: emailRecipientRef,
    id: "lab-email-to",
    type: "email",
    value: emailOptions.to,
    onChange: e => setEmailOptions({
      ...emailOptions,
      to: e.target.value
    }),
    placeholder: "name@example.com"
  }), /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-email-subject"
  }, "Subject"), /*#__PURE__*/React.createElement("input", {
    id: "lab-email-subject",
    value: emailOptions.subject,
    onChange: e => setEmailOptions({
      ...emailOptions,
      subject: e.target.value
    })
  }), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "This sends only ", emailOptions.label, ". ", showSrc ? 'Source markers are included.' : 'Source markers are hidden in the emailed copy.'), /*#__PURE__*/React.createElement("div", {
    className: "controls"
  }, /*#__PURE__*/React.createElement("button", {
    className: "primary",
    disabled: !emailOptions.to.trim() || !!busyKey,
    onClick: sendSectionWithOptions
  }, busyKey ? 'Sending…' : 'Send'), /*#__PURE__*/React.createElement("button", {
    className: "quiet",
    disabled: !!busyKey,
    onClick: () => setEmailOptions(null)
  }, "Cancel"))), /*#__PURE__*/React.createElement("div", {
    className: "controls"
  }, /*#__PURE__*/React.createElement("button", {
    onClick: () => setExpanded(Object.fromEntries([...visibleSections.map(([key]) => [key, true]), ['qaBranch', true]]))
  }, "Expand all"), /*#__PURE__*/React.createElement("button", {
    onClick: () => setExpanded(Object.fromEntries([...visibleSections.map(([key]) => [key, false]), ['qaBranch', false]]))
  }, "Collapse all"), /*#__PURE__*/React.createElement("button", {
    "aria-pressed": showSrc,
    onClick: toggleSrc
  }, showSrc ? 'Hide source markers' : 'Show source markers')), notice && /*#__PURE__*/React.createElement("p", {
    role: "status"
  }, notice), sharing && /*#__PURE__*/React.createElement("section", {
    className: "status"
  }, /*#__PURE__*/React.createElement("strong", null, "Email preview \xB7 ", visibleSections.length === 1 ? 'Korean interpretation' : `all ${visibleSections.length} sections`), /*#__PURE__*/React.createElement("p", null, "Review any section below before sending. Edits affect this email only; audit notes and the full transcript are excluded."), /*#__PURE__*/React.createElement("div", {
    className: "controls"
  }, /*#__PURE__*/React.createElement("button", {
    className: "primary",
    disabled: sending,
    onClick: sendEmail
  }, sending ? 'Sending…' : 'Send all sections to myself'), /*#__PURE__*/React.createElement("button", {
    disabled: sending,
    onClick: () => {
      setSharing(false);
      setNotice('');
    }
  }, "Close email preview"))), /*#__PURE__*/React.createElement(ReadingIndex, {
    items: visibleSections,
    onSelect: key => setExpanded(prev => ({
      ...prev,
      [key]: true
    }))
  }), visibleSections.map(([key, label, baseline]) => {
    var value = (sharing ? edits[key] : state.sections?.[key]) || '';
    return /*#__PURE__*/React.createElement("details", {
      key: key,
      "data-note-section": key,
      className: `lab-section ${key === 'notes' ? 'working-notes' : ''}`,
      style: {
        '--section-color': SECTION_STYLE[key]?.[1] || '148 163 184'
      },
      open: !!expanded[key],
      onToggle: e => {
        if (e.target !== e.currentTarget) return;
        var open = e.currentTarget.open;
        setExpanded(current => ({
          ...current,
          [key]: open
        }));
      }
    }, /*#__PURE__*/React.createElement(SectionHeading, {
      section: key,
      label: label,
      status: value ? shareable ? 'Generated' : row.status === 'needs_review' ? 'Review needed' : 'Draft' : 'Waiting'
    }, /*#__PURE__*/React.createElement(SummaryHeaderActions, {
      label: label,
      disabled: !value || !shareable,
      busy: !!busyKey || sending,
      onCopy: () => copy(false, key),
      onEmail: () => quickEmailSection(key),
      onOptions: () => openSectionEmailOptions(key),
      onSave: () => saveSection(key)
    })), /*#__PURE__*/React.createElement("div", {
      className: "section-body"
    }, !shareable && row.status !== 'needs_review' && value && /*#__PURE__*/React.createElement("p", {
      className: "muted"
    }, "Draft in progress. Source checks may still revise this section."), sharing ? /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("label", {
      htmlFor: `lab-edit-${key}`
    }, "Edit for this email"), /*#__PURE__*/React.createElement("textarea", {
      className: "email-editor",
      id: `lab-edit-${key}`,
      value: value,
      onChange: e => setEdits({
        ...edits,
        [key]: e.target.value
      })
    }), /*#__PURE__*/React.createElement("div", {
      className: "reader",
      dangerouslySetInnerHTML: {
        __html: sourceMarkers(documentHtml(value || 'This section is not available.', renderHtml))
      }
    })) : /*#__PURE__*/React.createElement("div", {
      className: compare ? 'pair' : ''
    }, compare && /*#__PURE__*/React.createElement("article", null, /*#__PURE__*/React.createElement("h3", null, "Original \xB7 frozen at experiment start"), /*#__PURE__*/React.createElement("div", {
      className: "original",
      dangerouslySetInnerHTML: {
        __html: sourceMarkers(documentHtml(row.baseline?.[baseline] || 'No original section saved.', renderHtml))
      }
    })), /*#__PURE__*/React.createElement("article", null, compare && /*#__PURE__*/React.createElement("h3", null, "Improved"), /*#__PURE__*/React.createElement("div", {
      className: "reader",
      dangerouslySetInnerHTML: {
        __html: sourceMarkers(documentHtml(value || 'This section will appear after source review and generation.', renderHtml))
      }
    })))));
  }), row.output_mode !== 'working_qa' && /*#__PURE__*/React.createElement(WorkingQA, {
    key: row.id,
    api: api,
    kind: "lab",
    onEmailOptions: text => openSectionEmailOptions('working_qa', {
      text,
      label: 'Q&A Working Notes'
    }),
    onEmail: text => sendSection('working_qa', null, null, {
      text,
      label: 'Q&A Working Notes'
    }),
    parentId: row.id,
    renderHtml: renderHtml,
    expanded: expanded.qaBranch ?? true,
    onExpandedChange: open => setExpanded(current => ({
      ...current,
      qaBranch: open
    }))
  }), /*#__PURE__*/React.createElement("details", {
    className: "audit"
  }, /*#__PURE__*/React.createElement("summary", null, "Private review appendix \xB7 unresolved issues and limitations"), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Kept separate from copied, emailed and exported notes. Review uncertain dates, figures, source corrections and publication restrictions here."), Object.entries(state.editorialFlags || {}).filter(([, flags]) => flags.length).map(([key, flags]) => /*#__PURE__*/React.createElement("div", {
    key: key
  }, /*#__PURE__*/React.createElement("strong", null, sectionLabel(key), " \xB7 editorial review needed"), /*#__PURE__*/React.createElement("ul", null, flags.map((flag, i) => /*#__PURE__*/React.createElement("li", {
    key: i
  }, flag))))), /*#__PURE__*/React.createElement("pre", null, state.finalReview === 'NO_FINDINGS' ? 'No additional findings.' : state.finalReview || 'Final cross-section review has not finished.'), /*#__PURE__*/React.createElement("p", {
    className: "muted"
  }, "Model review is not independent factual verification. Exact supporting passages are checked against saved source text."), state.hierarchicalSynthesis && /*#__PURE__*/React.createElement("p", null, "Long-source synthesis used consolidated records; complete part records remain below.")), /*#__PURE__*/React.createElement("details", {
    className: "audit"
  }, /*#__PURE__*/React.createElement("summary", null, "Source record and supporting passages \xB7 ", Object.keys(state.parts || {}).length, " parts"), Object.values(state.parts || {}).map(p => /*#__PURE__*/React.createElement("details", {
    className: "audit",
    key: p.id
  }, /*#__PURE__*/React.createElement("summary", null, p.id, " \xB7 characters ", p.start, "\u2013", p.end), /*#__PURE__*/React.createElement("pre", null, p.record), /*#__PURE__*/React.createElement("h4", null, "Exact original passages"), p.passages.map((v, i) => /*#__PURE__*/React.createElement("blockquote", {
    key: i,
    className: "reader"
  }, v)), /*#__PURE__*/React.createElement("h4", null, "Ambiguities / proposed corrections"), /*#__PURE__*/React.createElement("pre", null, JSON.stringify(p.issues, null, 2)))), /*#__PURE__*/React.createElement("details", {
    className: "audit"
  }, /*#__PURE__*/React.createElement("summary", null, "Immutable original source"), /*#__PURE__*/React.createElement("pre", null, row.source))), /*#__PURE__*/React.createElement("label", {
    htmlFor: "lab-feedback"
  }, "Your evaluation"), /*#__PURE__*/React.createElement("textarea", {
    id: "lab-feedback",
    rows: 4,
    value: feedback,
    onChange: e => setFeedback(e.target.value),
    placeholder: "What improved? What was lost, overstated, or harder to read?"
  }), /*#__PURE__*/React.createElement("button", {
    style: {
      marginTop: 10
    },
    onClick: async () => {
      try {
        await req('/' + id + '/feedback', {
          feedback
        });
        setNotice('Evaluation saved.');
      } catch (e) {
        setError(e.message);
      }
    }
  }, "Save evaluation")))));
}