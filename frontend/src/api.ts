import type {
  ChatEvent, ChatStreamRequest, CheckoutConfirmRequest, ConfirmOrderResult, DriftDrillRequest,
  DriftResult, Health, LLMUsage, PostCommitTimeout, Session,
} from './types'

function post(body: unknown): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, init)
  const data = await response.json().catch(() => null)
  if (response.status === 504 && path === '/checkout/confirm' && data?.error_code === 'POST_COMMIT_TIMEOUT')
    return data
  if (!response.ok || !data) throw new Error(data?.detail || '请求失败 · HTTP ' + response.status)
  return data
}

const sessionPath = (id: string) => '/sessions/' + encodeURIComponent(id)
export const getHealth = () => request<Health>('/health')
export const getSession = (sessionId: string) => request<Session>(sessionPath(sessionId))
export const resetSession = (sessionId: string) =>
  request<{ ok: true; session_id: string }>(sessionPath(sessionId) + '/reset', { method: 'POST' })
export const confirmCheckout = (req: CheckoutConfirmRequest) =>
  request<ConfirmOrderResult | PostCommitTimeout>('/checkout/confirm', post(req))
export const triggerDrift = (req: DriftDrillRequest) => request<DriftResult>('/drill/drift', post(req))

export async function streamChat(
  sessionId: string, message: string, onEvent: (event: ChatEvent) => void | Promise<void>, signal?: AbortSignal,
) {
  const body: ChatStreamRequest = { session_id: sessionId, message }
  const response = await fetch('/api/chat/stream', { ...post(body), signal })
  if (!response.ok || !response.body) throw new Error('对话连接失败 · HTTP ' + response.status)
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  try {
    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const frames = buffer.split(/\r?\n\r?\n/)
      buffer = frames.pop()!
      if (done && buffer.trim()) frames.push(buffer)
      for (const frame of frames) {
        const lines = frame.split(/\r?\n/)
        const type = lines.find(line => line.startsWith('event:'))?.slice(6).trim()
        const json = lines.filter(line => line.startsWith('data:')).map(line => line.slice(5)).join('\n')
        if (!type || !json) continue
        await onEvent({ type, data: JSON.parse(json) } as ChatEvent)
        if (type === 'done') return
      }
      if (done) throw new Error('对话流意外中断，请重试。')
    }
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}

export const usd = (cents: number) => '$' + (cents / 100).toFixed(2)
export const cacheRate = (u: LLMUsage) =>
  (u.prompt_tokens ? 100 * u.cached_tokens / u.prompt_tokens : 0).toFixed(1) + '%'
export const newId = () => crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-')
