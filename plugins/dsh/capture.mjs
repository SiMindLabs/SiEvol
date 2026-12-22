// Observe the DSH request boundary, before provider-specific serialization.
// Retain hashes only. Never reconstruct a missing request from the session.
import { createHash } from 'node:crypto'

const digest = value => 'sha256:' + createHash('sha256').update(JSON.stringify(value)).digest('hex')

export function observeRequests(ctx) {
  const pending = new Map()
  const records = new Map()
  ctx.on('agent/assistant-stream', ({ agent, frame }) => {
    if (frame.type === 'chunk') return
    const session = agent.session
    const id = session.id
    if (frame.type === 'start') {
      pending.set(id, { attempt: frame.attemptId })
      return
    }
    const attempt = pending.get(id)
    pending.delete(id)
    if (!attempt?.request || attempt.attempt !== frame.attemptId || !attempt.complete) return
    const outcome = frame.outcome
    if (outcome?.kind !== 'committed' || outcome.eventType !== 'assistant/message') return
    try {
      const event = session.eventAt(outcome.seq)
      if (event?.type !== 'assistant/message' || event.data.interrupted) return
      const key = JSON.stringify([id, outcome.seq])
      records.set(key, { ...attempt.request, message: digest(event.data.message) })
      if (records.size > 4096) records.delete(records.keys().next().value)
    } catch { /* An unavailable event leaves the step unverified. */ }
  }, { global: true })
  ctx.on('agent/disposed', ({ agent }) => pending.delete(agent.session.id), { global: true })
  ctx.on('llm/stream', (options, next) => {
    const stream = next()
    if (!options.sessionId || options.purpose || options.system !== undefined ||
        !Object.isFrozen(options) || !Array.isArray(options.tools)) return stream
    return observe(stream, options)
  }, { global: true })

  async function* observe(stream, options) {
    // The agent emits start after stream construction, before iteration.
    const attempt = pending.get(options.sessionId)
    if (attempt) {
      try {
        if (attempt.seen) attempt.request = undefined
        else {
          attempt.seen = true
          attempt.request = { snapshot_ref: digest(options.messages), tools_ref: digest(options.tools) }
        }
      } catch { attempt.request = undefined }
    }
    for await (const chunk of stream) {
      if (attempt && chunk.type === 'finish' && chunk.reason?.kind === 'tool-calls') attempt.complete = true
      yield chunk
    }
  }

  return (id, event) => {
    const entry = records.get(JSON.stringify([id, event.seq]))
    if (!entry || entry.message !== digest(event.data.message)) return
    return { decision_seq: event.seq, snapshot_ref: entry.snapshot_ref, tools_ref: entry.tools_ref }
  }
}
