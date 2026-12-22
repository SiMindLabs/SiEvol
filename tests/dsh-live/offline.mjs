// Release check only, in a disposable source tree. Exercise the real DSH loop
// with scripted provider responses. These captures are never training evidence.
import assert from 'node:assert/strict'

const calls = [
  ['check_colour', { colour: 'blue' }],
  ['read', { path: 'settings.json' }],
  ['check_colour', { colour: 'violet' }],
]
let count = 0
globalThis.fetch = async (request) => {
  assert.equal(request.url, 'http://127.0.0.1:11473/api/chat')
  const call = calls[count++]
  const message = { role: 'assistant', content: call ? '' : 'violet' }
  if (call) message.tool_calls = [{ function: { name: call[0], arguments: call[1] } }]
  return Response.json({ done: true, done_reason: 'stop', message })
}

await import(process.argv.includes('--plugin-test') ? './run.mjs?plugin-test' : './run.mjs')
assert.equal(count, 4)
