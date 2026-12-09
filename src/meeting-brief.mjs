export const meetingPurposes={
 brief:'Key takeaways, then every exchange with shortened questions and answers.',
 investor_note:'Polished investment synthesis: conclusion, thematic detail and unresolved debates.',
 meeting_notes:'Raw-style notes by topic: shorthand bullets, fragments, figures and qualifications.',
 qa_detailed:'Complete substantive questions and answers, including premises, subquestions and supporting detail.',
 qa_working:'Every exchange in natural shorthand, preserving the question-by-question flow.',
 meeting_assessment:'Private assessment of candor, answer quality, questioning and unresolved responses.',
 followup_questions:'Questions to pursue after the meeting.',
 private_review:'Source uncertainties and checks kept separate from shareable notes.',
 corrections_log:'Contextual terminology corrections; original source remains unchanged.'
};
export function meetingBrief(state={}){
 const sections=state.sections||{};
 const entries=(state.qaEntries||[]).filter(e=>(e.visibility==='public'||e.visibility==null)&&!e.visibilityReviewRequired);
 const qa=(state.qaEntries||[]).length?entries.map(e=>'**Q:** '+(e.briefQuestion||e.question).replace(/^Q:\s*/i,'')+'\n\n**A:** '+(e.concise||e.detailed||'Answer not yet available.').replace(/^A:\s*/i,'')).join('\n\n'):sections.qa_concise||'';
 if(!sections.quick_take&&!qa)return '';
 return '## Key takeaways\n\n'+(sections.quick_take||'Key takeaways are not yet available.')+'\n\n## Brief Q&A\n\n'+(qa||'Q&A is not yet available.');
}
