import test from 'node:test';
import assert from 'node:assert/strict';
import {build} from 'esbuild';
import {createRequire} from 'node:module';
const require=createRequire(import.meta.url);
const React=require('react'),{renderToStaticMarkup}=require('react-dom/server');
const bundle=await build({entryPoints:['src/investor-meeting-note.jsx'],bundle:true,write:false,format:'cjs',platform:'node',external:['react','react-dom']});
const module={exports:{}};new Function('require','module','exports',bundle.outputFiles[0].text)(require,module,module.exports);
const render=state=>renderToStaticMarkup(React.createElement(module.exports.ClaimReview,{state}));
const claim={id:'F1',statement:'AI share is a next-year target.',subject:'company',period:'next year',status:'target',attribution:'management',qualification:'not achieved',required:true,evidenceIds:['S1']};
test('old saved versions have no invented claim review',()=>assert.equal(render({}),''));
test('blocked source claims explain that no draft was purchased',()=>{
 const html=render({atomicClaims:{F1:claim},allowedClaims:{},qualityGate:{writingBlocked:true},claimSourceCheck:{decisions:[{id:'F1',reason:'Period is unresolved.'}]}});
 assert.match(html,/Writing stopped before purchasing a draft/);assert.match(html,/Held for review/);assert.match(html,/Period is unresolved/);assert.match(html,/Private/);assert.match(html,/not investor approval/);
});
test('supported claims retain status and qualification and escape content',()=>{
 const html=render({atomicClaims:{F1:{...claim,statement:'<script>bad</script>'}},allowedClaims:{F1:claim},claimEvidence:{S1:{origin:'meeting',text:'Original <sample> passage'}}});
 assert.match(html,/Available to writer/);assert.match(html,/not achieved/);assert.match(html,/next year/);assert.doesNotMatch(html,/<script>/);assert.doesNotMatch(html,/Send email/);assert.match(html,/Original &lt;sample&gt; passage/);assert.match(html,/Meeting evidence/);
});
