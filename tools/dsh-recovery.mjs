// Optional integration check. Run from the repository root after installing
// the DSH packages under local/dsh as described in README.md.
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
import { resolve } from 'node:path'

const local = createRequire(resolve('local/dsh/package.json'))
const load = name => import(pathToFileURL(local.resolve('@deepseek-ai/' + name)))
const { ToolCallRecovery, snapshotSessionEvent, checkSessionLog, buildSessionHeader } = await load('dsh-session')
const { createAssistantMessage } = await load('dsh-llm')

const step = { turn: 1, step: 1 }
const content = ['started', 'pending'].map(id => ({
  type: 'tool-call', id, name: 'read', arguments: '{}',
}))
const message = createAssistantMessage({
  source: { provider: 'local', model: 'fixture' }, content,
})
const recovery = new ToolCallRecovery()
const events = [
  { type: 'step/start', data: step },
  { type: 'assistant/message', surfaceOp: 'append', data: { ...step, message, stream: [] } },
  { type: 'tool/call', data: { ...step, callId: 'started', name: 'read', arguments: '{}' } },
].map((event, seq) => snapshotSessionEvent({ ...event, seq, time: 1000 + seq }))
for (const event of events) recovery.observe(event)
events.push(...recovery.results().map(event => snapshotSessionEvent(event)))
const { ArraySessionData, SessionDataService } = await load('dsh-session-data')
const { Session } = await load('dsh-session-store')
const { Context } = await load('cordis')
const id = 'sievol-check'
const log = checkSessionLog(id, buildSessionHeader(id), events, 0, 'restore')
class RecoveryData extends SessionDataService {
  async open() {
    return new ArraySessionData(log, this)
  }
}
const root = new Context()
try {
  await root.plugin(RecoveryData)
  const data = await root.sessionData.open(id, { mode: 'write' })
  const session = Session.fromData(data, { mode: 'restore' })
  for (const event of await session.readEvents()) console.log(JSON.stringify(event))
} finally {
  await root.fiber.dispose()
}
