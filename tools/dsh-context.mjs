// Read a complete SessionEvent stream from stdin. Only references leave this process.
import { isDeepStrictEqual } from 'node:util'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'

const local = createRequire(new URL('../local/dsh/package.json', import.meta.url))
const load = name => import(pathToFileURL(local.resolve('@deepseek-ai/' + name)))
const digest = (value, replacer) =>
  'sha256:' + createHash('sha256').update(JSON.stringify(value, replacer)).digest('hex')
const verifySource = process.argv.includes('--verify-source')
const splitKeys = process.argv.includes('--split-keys')

// Ignore JSON object insertion order. Preserve array order and raw text, including arguments.
function canonicalDigest(value) {
  return digest(value, (_, item) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return item
    return Object.fromEntries(Object.keys(item).sort().map(key => [key, item[key]]))
  })
}

function historyKey(messages) {
  const calls = new Map()
  const position = id => {
    if (!calls.has(id)) calls.set(id, calls.size)
    return calls.get(id)
  }
  return canonicalDigest(messages.map(message => {
    const content = message.content.map(block => block.type === 'tool-call'
      ? { ...block, id: position(block.id) } : block)
    const projected = { role: message.role, content }
    if (message.role === 'tool') {
      projected.toolCallId = position(message.toolCallId)
      projected.isError = message.isError === true
    }
    return projected
  }))
}

async function replay() {
  const { checkSessionLog, deriveEventMessage, MESSAGE_PROJECTION_EVENT_TYPES } = await load('dsh-session')
  const { foldSurface } = await load('dsh-session-store')
  const input = readFileSync(0, 'utf8').split('\n').filter(line => line.trim()).map(line => JSON.parse(line))
  const { events } = checkSessionLog('sievol-context', undefined, input, 0, 'snapshot')
  const snapshots = []
  const verified = new Map()
  const prefix = []
  let header
  for (const event of events) {
    if (MESSAGE_PROJECTION_EVENT_TYPES.has(event.type)) {
      throw new Error('projection plugin required')
    }
    if (event.type === 'request/header') {
      const tools = event.data.header.tools ?? []
      if (!Array.isArray(tools) || tools.some(tool => typeof tool.name !== 'string' ||
        !tool.name.trim() || typeof tool.description !== 'string' || !tool.parameters ||
        typeof tool.parameters !== 'object' || Array.isArray(tool.parameters))) {
        throw new Error('invalid tool schema')
      }
      const indices = new Map(tools.map((tool, index) => [tool.name, index]))
      const scope = indices.size !== tools.length ? 'ambiguous'
        : tools.some(tool => tool.deferLoading) ? 'dynamic' : 'static'
      header = { seq: event.seq, count: tools.length, ref: digest(tools), indices, scope }
      if (splitKeys) header.key = canonicalDigest(tools)
    }
    if (event.type === 'assistant/message') {
      // A later compaction or rewrite must not affect a previous decision.
      const surface = foldSurface(prefix)
      const messages = []
      const refs = []
      for (const seq of surface.nodes) {
        const message = deriveEventMessage(prefix[seq], surface.projectedMessages)
        if (!message) continue
        // Only dereference a visible coordinate later if its raw body exactly
        // represents this prefix's projection. Never return bodies on stdout.
        if (verifySource && verified.get(seq) !== message) {
          const raw = input[seq]
          const body = raw.type === 'user/message' ? raw.data : raw.data.message
          if (!isDeepStrictEqual(body, message)) throw new Error('projected message requires an adapter')
          verified.set(seq, message)
        }
        messages.push(message)
        refs.push({ seq, role: message.role })
      }
      const hasUpdates = messages.some(message => message.role === 'developer' &&
        message.content.some(block => block.type === 'tool-addition' || block.type === 'tool-removal'))
      const toolScope = hasUpdates ? 'dynamic' : header?.scope ?? 'unknown'
      const requests = event.data.message.content.filter(block => block.type === 'tool-call')
      snapshots.push({
        ...(splitKeys ? { history_key: historyKey(messages), tools_key: header?.key ?? null } : {}),
        before_seq: event.seq,
        snapshot_ref: digest(messages),
        messages: refs,
        header_seq: header?.seq ?? null,
        tools_ref: header?.ref ?? null,
        tool_count: header?.count ?? null,
        tool_scope: toolScope,
        // Selected indices depend on this output. The adapter must keep them out of state.
        declared_tool_indices: requests.map(block =>
          toolScope === 'static' ? header.indices.get(block.name) ?? null : null),
      })
    }
    prefix.push(event)
  }
  foldSurface(prefix)
  return snapshots
}

try {
  process.stdout.write(JSON.stringify(await replay()))
} catch (error) {
  // DSH parsing errors may contain user content. Do not forward exception text.
  process.exitCode = error.code === 'MODULE_NOT_FOUND' ? 2 : 1
}
