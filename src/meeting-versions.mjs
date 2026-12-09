export function meetingRoot(row,rows){
 const map=new Map(rows.map(x=>[x.id,x]));let current=row;const seen=new Set();
 while(current?.sourceMeta?.parentSummaryId&&!seen.has(current.id)){
  seen.add(current.id);const id=current.sourceMeta.parentSummaryId;
  if(!map.has(id))return id;current=map.get(id);
 }
 return current?.id;
}
export function meetingVersions(row,rows){const root=meetingRoot(row,rows);return rows.filter(x=>meetingRoot(x,rows)===root);}
export function latestMeetings(rows){
 const groups=new Map();for(const row of rows){const root=meetingRoot(row,rows);const prior=groups.get(root);
 const candidate=!!row.sourceMeta?.candidateProfile;const priorCandidate=!!prior?.sourceMeta?.candidateProfile;
 if(prior&&!priorCandidate&&candidate)continue;
 if(!prior||(priorCandidate&&!candidate)||(row.sourceType==='review-import'&&prior.sourceType!=='review-import')||(row.sourceType===prior.sourceType&&Date.parse(row.createdAt)>Date.parse(prior.createdAt)))groups.set(root,row);}
 return [...groups.values()];
}
