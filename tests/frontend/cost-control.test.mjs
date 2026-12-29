// Run the production handlers with synthetic network responses only.
import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import vm from 'node:vm'

const source = readFileSync(new URL('../../src/app.jsx', import.meta.url), 'utf8')
const handlers = source.slice(source.indexOf('const loadUsage ='), source.indexOf('const loadReviewList ='))

function fixture(input, confirm=true) {
  const f = {
    usageSeq:{current:0}, savingCap:false, usageDays:30, API_URL:'', budgetInput:input,
    window:{confirm:()=>confirm}, sent:[], cap:0,
    setSavingCap(v){ f.savingCap=v }, setBudgetInput(v){ f.budgetInput=v },
    setCapMessage(v){ f.message=v }, setUsageLoading(v){ f.loading=v },
    setUsageData(v){ f.data=v },
    async fetch(url, options){
      if (options.method==='POST') {
        f.cap=JSON.parse(options.body).cap
        f.sent.push(f.cap)
      }
      return {ok:true,json:async()=>({cap:f.cap})}
    }
  }
  vm.runInNewContext(handlers+';this.load=loadUsage; this.save=saveBudget', f)
  return f
}

test('removal requires confirmation and never submits a stale input',async()=>{
  const f=fixture('85.25',false)
  await f.save(true)
  assert.deepEqual(f.sent,[])
  f.window.confirm=()=>true
  await f.save(true)
  assert.deepEqual(f.sent,[0])
})

test('setting the cap validates cents and rejects implicit removal',async()=>{
  for(const x of ['-1','0','','2.345','2a','Infinity','1000000']){
    const f=fixture(x)
    await f.save()
    assert.deepEqual(f.sent,[])
  }
  const f=fixture('10.25')
  await f.save()
  assert.deepEqual(f.sent,[10.25])
  assert.equal(f.data.cap,10.25)
})

test('uncertain settings changes are not automatically submitted again',async()=>{
  const f=fixture('20')
  let count=0
  f.fetch=async()=>{count++;throw Error('offline')}
  await f.save()
  assert.equal(count,1)
  assert.match(f.message,/unconfirmed/)
  assert.equal(f.budgetInput,'20')
})

test('a slow response cannot replace a newer period',async()=>{
  const f=fixture('')
  let finish
  f.fetch=async url=>{
    if(url.endsWith('7'))await new Promise(resolve=>{finish=resolve})
    return {ok:true,json:async()=>({url})}
  }
  const early=f.load(7)
  await f.load(90)
  finish()
  await early
  assert.ok(f.data.url.endsWith('90'))
})
