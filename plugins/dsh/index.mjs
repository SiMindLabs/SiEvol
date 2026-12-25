import { execFile } from 'node:child_process'
import { resolve as absolutePath } from 'node:path'
import { fileURLToPath } from 'node:url'

import { observeRequests } from './capture.mjs'

export const name = 'sievol'
export const inject = ['commands']

const root = fileURLToPath(new URL('.', import.meta.url))
const limit = 64 * 1024 * 1024
const usage = '/sievol 或 /sievol report  只读复盘当前会话\n/sievol path [页码]  查看完整决策路径\n/sievol decision <决策序号> [页码]  只读查看请求、返回和复查证据\n/sievol check  预览工具调用候选并检查准入条件\n/sievol review <决策序号>  查看并复核单条候选\n/sievol policy allow <工具名...>  设置本会话的训练工具范围\n/sievol policy  查看范围，policy clear 清除\n/sievol export <决策序号>  导出一条已授权的本地 SFT 样本'
const failure = (text) => ({ kind: 'error', text })

function analyze(mode, lines, signal, sessionId) {
  const python = process.env.SIEVOL_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')
  const env = { ...process.env, SIEVOL_SESSION_ID: sessionId, SIEVOL_NODE: process.execPath }
  if (env.DSH_HOME) env.DSH_HOME = absolutePath(env.DSH_HOME)
  return new Promise((resolve) => {
    const child = execFile(
      python, ['-I', '-S', '-B', '-X', 'utf8', 'runner.py', ...mode.split(/\s+/)],
      { cwd: root, env, signal, timeout: 60000, maxBuffer: 256 * 1024, windowsHide: true },
      (err, stdout) => {
        // DSH persists command results. Never forward raw exceptions or stderr.
        if (signal.aborted) return resolve(failure('SiEvol 已取消。'))
        if (err?.code === 'ENOENT' || err?.code === 78) return resolve(failure('请安装含 SQLite 的 Python 3.10+，或用 SIEVOL_PYTHON 指定解释器路径。'))
        if (err?.code === 65 && stdout.trim()) return resolve(failure(stdout.trim()))
        if (err?.killed) return resolve(failure('分析超时，请稍后重试。'))
        if (err || !stdout.trim()) return resolve(failure('无法分析会话，请检查 Python 版本和会话完整性。'))
        resolve({ kind: 'success', text: stdout.trim() })
      },
    )
    child.stdin?.on('error', () => child.kill())
    child.stdin?.end(lines)
  })
}

async function run({ agent, rawInput, commandId, signal }, lookup) {
  const command = rawInput.trim()
  const input = command === 'report' ? '' : command
  if (input === 'help') return { kind: 'success', text: usage }
  const inspect = /^(?:path|decision (?:0|[1-9]\d{0,9}))(?: [1-9]\d{0,9})?$/.test(input)
  const review = /^review\s+(?:0|[1-9]\d{0,9})(?:\s+(?:approve|deny|revoke)\s+[0-9a-f]{12})?$/.test(input)
  const exporting = /^export (?:0|[1-9]\d{0,9})$/.test(input)
  const policy = /^policy(?: clear| allow(?: [a-zA-Z0-9_.:-]{1,100}){1,32})?$/.test(input)
  if (input && !inspect && input !== 'check' && !review && !exporting && !policy) return failure(usage)
  const needsCapture = input && !inspect
  const id = agent.session.id
  if (needsCapture && (typeof id !== 'string' || !id)) return failure('无法确认会话身份。')
  try {
    signal.throwIfAborted()
    if (policy) return await analyze(input, '', signal, id)
    const captures = []
    const events = await agent.session.readonlyView().readEvents()
    signal.throwIfAborted()
    const lines = []
    let bytes = 0
    let decisions = 0
    let found = false
    let snapshotEnd = 0
    for (const event of events) {
      // Exclude this command and anything appended while reading the snapshot.
      if (event.type === 'command/run' && event.data.commandId === commandId) {
        found = true
        break
      }
      if (event.type === 'assistant/message') {
        decisions++
        if (needsCapture) {
          const request = lookup(id, event)
          if (request) captures.push(request)
        }
      }
      const line = JSON.stringify(event) + '\n'
      bytes += Buffer.byteLength(line)
      if (bytes > limit) return failure('会话超过 64 MiB，请使用离线复盘。')
      lines.push(line)
      // Trailing command receipts must not change the evidence snapshot.
      if (event.type !== 'command/run' && event.type !== 'command/done') snapshotEnd = lines.length
    }
    if (!found) return failure('当前会话快照不完整，请重试。')
    if (!decisions && (review || exporting)) return failure('当前会话还没有可复核或导出的模型决策。')
    if (!decisions) return { kind: 'success', text: '当前会话还没有可复盘的模型决策。' }
    if (needsCapture) {
      lines.length = snapshotEnd
      lines.unshift(JSON.stringify(captures) + '\n')
    }
    return await analyze(input || 'report', lines.join(''), signal, id)
  } catch {
    return failure(signal.aborted ? 'SiEvol 已取消。' : '无法读取或分析当前会话。')
  }
}

export function apply(ctx) {
  const lookup = observeRequests(ctx)
  const active = new Set()
  ctx.effect(function* () {
    yield async () => { await Promise.allSettled(active) }
    yield ctx.commands.register({
      name, description: 'SiEvol · 复盘当前会话，检查工具调用样本',
      input: { hint: '留空复盘，path 查看路径，decision 查看决策，check 检查样本，review 单条复核，policy 设置范围，export 导出，help 查看帮助' },
      recordInput: false,
      handler(invocation) {
        const operation = run(invocation, lookup)
        active.add(operation)
        operation.finally(() => active.delete(operation))
        return operation
      },
    })
  }, 'SiEvol command')
}
