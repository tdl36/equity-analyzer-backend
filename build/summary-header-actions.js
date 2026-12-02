import React from 'react';
var paths = {
  copy: /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("rect", {
    x: "9",
    y: "9",
    width: "12",
    height: "12",
    rx: "2"
  }), /*#__PURE__*/React.createElement("path", {
    d: "M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"
  })),
  email: /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("rect", {
    x: "3",
    y: "5",
    width: "18",
    height: "14",
    rx: "2"
  }), /*#__PURE__*/React.createElement("path", {
    d: "m3 6 9 7 9-7"
  })),
  options: /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("rect", {
    x: "3",
    y: "4",
    width: "18",
    height: "14",
    rx: "2"
  }), /*#__PURE__*/React.createElement("path", {
    d: "m3 5 9 7 9-7M16 21h6m-3-3v6"
  })),
  save: /*#__PURE__*/React.createElement(React.Fragment, null, /*#__PURE__*/React.createElement("path", {
    d: "M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h12l4 4v12a2 2 0 0 1-2 2Z"
  }), /*#__PURE__*/React.createElement("path", {
    d: "M7 3v6h10V3M7 21v-8h10v8"
  }))
};
export function SummaryHeaderActions({
  label,
  disabled,
  busy,
  onCopy,
  onEmail,
  onOptions,
  onSave
}) {
  return /*#__PURE__*/React.createElement("span", {
    className: "summary-header-actions",
    onClick: e => e.stopPropagation(),
    onKeyDown: e => e.stopPropagation()
  }, /*#__PURE__*/React.createElement("style", null, `.summary-header-actions{display:inline-flex;flex-wrap:wrap;gap:5px;margin-left:auto}.summary-header-actions button{display:inline-flex!important;gap:6px;align-items:center;justify-content:center;min-height:36px!important;padding:7px 10px!important;border:1px solid #d7d9d5!important;border-radius:6px!important;background:#fff!important;color:#000!important;font:13px Calibri,Carlito,Arial,sans-serif!important;cursor:pointer}.summary-header-actions button:hover:not(:disabled){background:#eaece6!important}.summary-header-actions button:disabled{opacity:.45;cursor:default}.summary-header-actions svg{width:15px;height:15px;flex-shrink:0}.summary-header-actions button:focus-visible{outline:2px solid #000;outline-offset:2px}@media(max-width:650px){.summary-header-actions button{min-height:44px!important;flex:1 1 auto}}`), [['copy', 'Copy', onCopy], ['email', 'Email', onEmail], ['options', 'Email with Options', onOptions], ['save', 'Save to iCloud', onSave]].map(([key, name, action]) => /*#__PURE__*/React.createElement("button", {
    key: key,
    type: "button",
    className: `header-${key}`,
    title: `${name}: ${label}`,
    "aria-label": `${name}: ${label}`,
    disabled: disabled || busy || !action,
    onClick: action
  }, /*#__PURE__*/React.createElement("svg", {
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: "1.8",
    "aria-hidden": "true"
  }, paths[key]), /*#__PURE__*/React.createElement("span", null, name))));
}