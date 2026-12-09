import test from 'node:test';
import assert from 'node:assert/strict';
import {meetingBrief,meetingPurposes} from '../../src/meeting-brief.mjs';
test('Brief combines takeaways and each public short exchange without mutating full questions',()=>{
 const state={sections:{quick_take:'- Growth improved.'},qaEntries:[{id:'1',visibility:'public',question:'Full question with premises?',briefQuestion:'Growth?',concise:'Improved.'},{id:'2',visibility:'private',question:'Secret?',concise:'Private.'},{id:'3',visibility:'public',question:'Legacy full question?',concise:'Unchanged.'}]};
 const original=JSON.stringify(state),out=meetingBrief(state);
 assert.match(out,/Key takeaways/);assert.match(out,/Brief Q&A/);assert.match(out,/Q:\*\* Growth\?/);assert.match(out,/Legacy full question/);assert.doesNotMatch(out,/Secret|Full question with premises/);assert.equal(JSON.stringify(state),original);
});
test('private-only entries cannot fall back to an unfiltered old Q&A section',()=>{
 assert.doesNotMatch(meetingBrief({sections:{quick_take:'Public',qa_concise:'Secret'},qaEntries:[{visibility:'private',question:'Secret',concise:'Secret'}]}),/Secret/);
});
test('all three note styles have distinct descriptions',()=>{
 assert.match(meetingPurposes.meeting_notes,/by topic/);assert.match(meetingPurposes.qa_working,/question-by-question/);assert.match(meetingPurposes.qa_detailed,/premises/);
});
