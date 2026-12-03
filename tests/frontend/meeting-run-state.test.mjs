import test from 'node:test';
import assert from 'node:assert/strict';
import {missingMeetingViewMessage as message} from '../../src/meeting-run-state.mjs';
test('waiting is reserved for active work',()=>{
 for (const status of ['queued','running']) assert.match(message({status},'qa_concise'),/Waiting/);
 for (const status of ['failed','cancelled','complete','needs_review',undefined]) assert.doesNotMatch(message({status},'qa_concise'),/Waiting/);
});
test('failure and withheld note are distinct',()=>{
 assert.match(message({status:'failed'},'investor_note'),/stopped with an error/);
 assert.match(message({status:'needs_review',state:{qualityGate:{writingBlocked:true}}},'investor_note'),/withheld/);
});
