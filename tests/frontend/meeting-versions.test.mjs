import test from 'node:test';
import assert from 'node:assert/strict';
import {meetingRoot,meetingVersions,latestMeetings} from '../../src/meeting-versions.mjs';
import {readRoute,viewGroup} from '../../src/workspace-model.mjs';
const rows=[{id:'a',title:'Original'},{id:'b',sourceType:'review-import',sourceMeta:{parentSummaryId:'a'},createdAt:'2026-12-01'},{id:'c',sourceType:'review-import',sourceMeta:{parentSummaryId:'b'},createdAt:'2026-12-02'},{id:'unrelated'}];
test('meeting versions retain originals and nested generation history',()=>{assert.equal(meetingRoot(rows[2],rows),'a');assert.deepEqual(meetingVersions(rows[2],rows).map(x=>x.id),['a','b','c']);assert.deepEqual(latestMeetings(rows).map(x=>x.id),['c','unrelated']);assert.equal(rows.length,4);});
test('legacy lab links still resolve inside the library',()=>{assert.equal(readRoute('#view=summarylab').view,'summarylab');assert.equal(viewGroup('summarylab').id,'library');});
