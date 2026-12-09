import React from 'react';

// Scoped to meeting outputs: never restyles company research or the main app shell.
export function MeetingReaderStyle() {
  return /*#__PURE__*/React.createElement("style", null, `
.meeting-reader{--note-line:#dcdedb;--note-header:#f5f5f1;font-family:Calibri,Carlito,Arial,sans-serif}
.meeting-reader :is(h1,h2,h3,h4){font-family:Calibri,Carlito,Arial,sans-serif}
.meeting-reader :is(.preview-section,.lab-section,.meeting-output-card,.working-qa){background:#fff!important;color:#000!important;border:1px solid var(--note-line)!important;border-radius:12px!important;box-shadow:0 3px 12px #00000008;overflow:hidden;margin:18px 0}
.meeting-reader :is(.preview-section,.lab-section,.working-qa)>summary,.meeting-reader .meeting-output-card>div:first-child{background:var(--note-header)!important;color:#000!important;padding:16px 20px!important;border-bottom:1px solid var(--note-line);display:flex;align-items:center;flex-wrap:wrap;gap:12px;min-height:68px;cursor:pointer}
.meeting-reader :is(.preview-section,.lab-section,.working-qa)>summary *,.meeting-reader .meeting-output-card>div:first-child *{color:#000!important;font-family:Calibri,Carlito,Arial,sans-serif!important}
.meeting-reader :is(.preview-section,.lab-section,.working-qa)>summary :is(h3,strong),.meeting-reader .meeting-output-card h3{font-size:18px!important;line-height:1.3;font-weight:700;letter-spacing:-.01em}
.meeting-reader .lab-heading-icon{display:none}
.meeting-reader .lab-heading-status{font-size:12px;letter-spacing:.02em;border:1px solid #d7d9d5;border-radius:4px;padding:3px 7px;opacity:1;background:#fff}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content){background:#fff!important;color:#000!important;font:16px/1.65 Calibri,Carlito,Arial,sans-serif!important;padding:28px clamp(18px,3vw,40px)!important;max-width:100%;overflow-wrap:anywhere;border:0!important;border-radius:0!important}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) *{font-family:Calibri,Carlito,Arial,sans-serif!important;color:#000!important}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content)>:not(table){max-width:92ch;margin-left:0;margin-right:0}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) :is(h1,h2,h3,h4){font-size:18px;line-height:1.4;font-weight:700;margin-top:24px;margin-bottom:10px}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) p{margin-bottom:12px}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) li{margin:6px 0}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) ul{list-style:disc outside!important;padding-left:1.6em!important;margin:12px 0}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) ol{list-style:decimal outside!important;padding-left:1.6em!important;margin:12px 0}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) li{display:list-item!important}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) ul ul{list-style-type:circle!important}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) table{display:block;overflow:auto;max-width:100%;border-collapse:collapse}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) :is(th,td){border:1px solid #ddd;padding:9px 12px}
.meeting-reader :is(.preview-document,.reader,.original,.summary-content) th{background:#f4f4f0}
.meeting-reader .section-body{padding:0!important}
.meeting-reader :is(.preview-section,.lab-section,.working-qa,.meeting-output-card) :is(input,textarea,select){background:#fff!important;color:#000!important;border:1px solid #b8bcb3}
.meeting-reader .meeting-output-card pre{background:#fff!important;color:#000!important;white-space:pre-wrap;overflow-wrap:anywhere}
.meeting-reader .meeting-output-card>div:first-child button{background:transparent!important;border-color:#d7d9d5!important;box-shadow:none!important;min-height:40px}
.meeting-reader .meeting-output-card>div:first-child button:first-child{text-align:left}
.meeting-reader .meeting-output-card>div:first-child .text-lg{display:none}
.meeting-reader .reading-index{padding:18px 0 8px;margin:12px 0;border-top:1px solid currentColor}
.meeting-reader .reading-index p{font-size:12px;letter-spacing:.1em;text-transform:uppercase;margin:0 0 10px;font-weight:700}
.meeting-reader .reading-index nav{display:flex;flex-wrap:wrap;gap:6px}
.meeting-reader .reading-index button{font:14px Calibri,Carlito,Arial,sans-serif;min-height:36px;padding:7px 11px;border:1px solid #92958c;border-radius:6px;background:transparent;color:inherit}
.meeting-reader .reading-index button:hover{background:#e9e9e2;color:#000}
.meeting-reader :is(summary,button):focus-visible{outline:2px solid currentColor;outline-offset:3px}
.meeting-reader .preview-bar button[aria-pressed=true]{background:#efefe8;color:#000;box-shadow:inset 0 -3px #666b5d;border-color:#a7aa9f}
@media(max-width:650px){.meeting-reader :is(.preview-section,.lab-section,.working-qa)>summary,.meeting-reader .meeting-output-card>div:first-child{padding:14px!important;gap:10px}.meeting-reader .summary-header-actions{width:100%;margin:0}.meeting-reader .reading-index button{min-height:44px}.meeting-reader .lab-heading-title{flex:1 1 180px}.meeting-reader .meeting-output-card>div:first-child>button{flex-basis:100%}.meeting-reader .meeting-output-card>div:first-child{align-items:flex-start}}
@media(prefers-reduced-motion:reduce){.meeting-reader *{scroll-behavior:auto!important;transition:none!important}}
`);
}
export function ReadingIndex({
  items,
  onSelect
}) {
  return /*#__PURE__*/React.createElement("div", {
    className: "reading-index"
  }, /*#__PURE__*/React.createElement("p", null, "In this meeting"), /*#__PURE__*/React.createElement("nav", {
    "aria-label": "Jump to meeting section"
  }, items.map(([key, label]) => /*#__PURE__*/React.createElement("button", {
    type: "button",
    key: key,
    onClick: e => {
      onSelect(key);
      var root = e.currentTarget.closest('.meeting-reader');
      requestAnimationFrame(() => {
        var target = root?.querySelector(`[data-note-section="${key}"]`);
        target?.scrollIntoView({
          block: 'start',
          behavior: 'auto'
        });
        var heading = target?.querySelector('summary');
        heading?.focus({
          preventScroll: true
        });
      });
    }
  }, label))));
}