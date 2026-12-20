// Local pipe only. No persistent writes and no tool execution.
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'

const local = createRequire(new URL('../local/dsh/package.json', import.meta.url))
const load = name => import(pathToFileURL(local.resolve('@deepseek-ai/' + name)))

async function convert(rows) {
  const { releasedV3SessionFormatCodec, createSessionFormatV3ToV4, restoreReleasedV4Artifact } =
    await load('dsh-session-format-v3-to-v4')
  const { KNOWN_SESSION_EVENT_TYPES, checkSessionLog } = await load('dsh-session')
  const decoder = releasedV3SessionFormatCodec.createDecoder(rows[0], 'strict')
  const sourceHeader = decoder.header
  if (sourceHeader.isSeeded || sourceHeader.parentSession || sourceHeader.delegationDepth !== 0 ||
    rows.some(row => row.type?.startsWith('subagent/'))) throw new Error('requires related sessions')
  const edge = createSessionFormatV3ToV4([])
  const header = edge.migrateHeader(sourceHeader)
  edge.validateTargetHeader(header)
  const stage = edge.createStage({ sourceHeader, targetHeader: header,
    sourceInheritedEventCount: 0, sourceKind: 'decoded' })
  const events = []
  const sink = {
    emitEvent: event => events.push(event),
    emitRun: run => { for (const event of run.expand()) events.push(event) },
  }
  const channel = {
    emitEvent: event => stage.transformEvent(event, sink),
    emitRun: run => stage.transformRun(run, sink),
  }
  for (const row of rows.slice(1)) decoder.decodeRow(row, channel)
  if (decoder.finish(channel) !== 0 || stage.finish(sink) !== 0 ||
      events.length !== rows.length - 1 ||
      events.some((event, i) => event.seq !== rows[i + 1].seq || event.type !== rows[i + 1].type)) {
    throw new Error('source coordinates changed')
  }
  restoreReleasedV4Artifact({ header, events, inheritedEventCount: 0 }, KNOWN_SESSION_EVENT_TYPES)
  checkSessionLog(header.id, header, events, 0, 'restore')
  return events
}

try {
  const rows = readFileSync(0, 'utf8').split('\n').filter(line => line.trim()).map(line => JSON.parse(line))
  const events = await convert(rows)
  process.stdout.write(events.map(event => JSON.stringify(event)).join('\n') + '\n')
} catch (error) {
  process.exitCode = error.code === 'MODULE_NOT_FOUND' ? 2 : 1
}
