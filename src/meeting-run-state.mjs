export function missingMeetingViewMessage(row, key) {
  if (row?.status === 'failed') return 'Not generated: this run stopped with an error. See the failure details above. Your original and saved outputs are preserved.';
  if (row?.status === 'cancelled') return 'Not generated: this run was stopped. Your original and saved outputs are preserved.';
  if (key === 'investor_note' && row?.state?.qualityGate?.writingBlocked) return 'Investor Meeting Note withheld: important evidence needs review. See the private claim checks below.';
  if (['queued', 'running'].includes(row?.status)) return 'Waiting for this view. It is included in generation.';
  if (['complete', 'needs_review'].includes(row?.status)) return 'This view was not produced. Review the saved findings; generation is no longer running.';
  return 'No saved output is available for this view.';
}
