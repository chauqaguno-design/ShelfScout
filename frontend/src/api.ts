import type {
  Candidate, QuoteCardData, SkuQuantity, Replacement, Shortlist, SwapRequest, Tab,
  ChatEvent, ChatStreamRequest, CheckoutConfirmRequest, ConfirmOrderResult, DriftDrillRequest,
  DriftResult, Health, LLMUsage, PostCommitTimeout, Session,
  MemoryFact, MemoryRevision, PreferenceLedger, PreferencePatchRequest, ProductDetailResponse,
} from './types'

const userKey = 'shelfscout_user_id'
// Keep the request identity paired with this tab's visible session.
let activeUserId = localStorage.getItem(userKey) || 'default'

export function getActiveUserId() {
  return activeUserId
}

export function setActiveUserId(uid: string) {
  activeUserId = uid || 'default'
  localStorage.setItem(userKey, activeUserId)
}

function withUser(init?: RequestInit): RequestInit {
  const headers = new Headers(init?.headers)
  headers.set('X-User-Id', getActiveUserId())
  return { ...init, headers }
}

function post(body: unknown): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, withUser(init))
  const data = await response.json().catch(() => null)
  if (response.status === 504 && path === '/checkout/confirm' && data?.error_code === 'POST_COMMIT_TIMEOUT')
    return data
  if (!response.ok || !data) throw new Error(data?.detail || '请求失败 · HTTP ' + response.status)
  return data
}

const sessionPath = (id: string) => '/sessions/' + encodeURIComponent(id)
export const getHealth = () => request<Health>('/health')
export async function getSession(sessionId: string) {
  const state = await request<Session>(sessionPath(sessionId))
  // Saved traces only persist steps and usage. Recover successful skill loads for restored turns.
  for (const trace of state.recent_traces) {
    trace.loaded_skills ??= [...new Set(trace.steps.flatMap(s =>
      s.name === 'load_skill' && !s.error && typeof s.args.name === 'string' ? [s.args.name] : []))]
  }
  return state
}
export const putShortlist = (id: string, asins: string[]) =>
  request<Shortlist>(sessionPath(id) + '/shortlist', { ...post({ asins }), method: 'PUT' })
export const swap = (id: string, req: SwapRequest) =>
  request<{ candidates: Candidate[]; message: string }>(sessionPath(id) + '/swap', post(req))
export const patchStage = (id: string, active_tab: Tab, replace?: Replacement) =>
  request<{ active_tab: Tab }>(sessionPath(id) + '/stage', { ...post({ active_tab, replace }), method: 'PATCH' })
export const getProductDetail = (asin: string, translate = true) =>
  request<ProductDetailResponse>('/products/' + encodeURIComponent(asin) + (translate ? '' : '?translate=false'))
export const bundleQuote = (session_id: string, items: SkuQuantity[]) =>
  request<QuoteCardData>('/checkout/bundle-quote', post({ session_id, items }))
const memoryPath = (key: string) => '/memories/' + encodeURIComponent(key)
export const listMemories = () => request<{ items: MemoryFact[] }>('/memories')
export const memoryHistory = () => request<{ items: MemoryRevision[] }>('/memories/history')
export const retractMemory = (key: string) => request<{ ok: true; key: string }>(memoryPath(key) + '/retract', post({}))
export const saveMemory = (key: string, value: string) =>
  request<MemoryFact>(memoryPath(key), { ...post({ value }), method: 'PUT' })
export const deleteMemory = (key: string) => request<{ ok: true; key: string }>(memoryPath(key), { method: 'DELETE' })
export const clearMemories = () => request<{ ok: true; deleted: number }>('/memories', { method: 'DELETE' })
export const patchPreferences = (sessionId: string, patch: PreferencePatchRequest) =>
  request<PreferenceLedger>(sessionPath(sessionId) + '/preferences', { ...post(patch), method: 'PATCH' })
export const confirmCheckout = (req: CheckoutConfirmRequest) =>
  request<ConfirmOrderResult | PostCommitTimeout>('/checkout/confirm', post(req))
export const triggerDrift = (req: DriftDrillRequest) => request<DriftResult>('/drill/drift', post(req))

export function memoryCandidates(p?: PreferenceLedger, currency: 'USD' | 'CNY' = 'USD') {
  const facts: Record<string, string> = {}
  if (!p) return facts
  if (currency === 'CNY') {
    if (p.max_price_usd != null && p.max_price_usd >= 5 && p.max_price_usd <= 50000)
      facts.typical_max_budget_cny = String(p.max_price_usd)
  } else if (p.max_price_usd != null && p.max_price_usd >= 1 && p.max_price_usd <= 5000) {
    facts.typical_max_budget_usd = String(p.max_price_usd)
  }
  if (p.hard_constraints.color) facts.preferred_color = p.hard_constraints.color
  const { size, shoe_size, brand } = p.hard_constraints
  if (/^(XS|S|M|L|XL|XXL)$/i.test(size)) facts.usual_size = size
  if (shoe_size) facts.usual_shoe_size = shoe_size
  if (brand) facts.preferred_brand = brand
  const material = /^(leather|wool|suede|fur|silk|polyester|nylon|cotton|linen|denim|canvas|真皮|皮革|牛皮|羊毛|麂皮|翻毛皮|皮草|毛皮|丝绸|真丝|涤纶|聚酯|聚酯纤维|尼龙|棉|纯棉|塑料|硅胶|蔗糖|香精|人工香精|防腐剂|酒精|羽绒|不锈钢)$/i
  for (const term of p.excluded_terms) if (material.test(term)) facts.excluded_material = term
  return facts
}

export async function streamChat(
  sessionId: string, message: string, onEvent: (event: ChatEvent) => void | Promise<void>, signal?: AbortSignal,
) {
  const body: ChatStreamRequest = { session_id: sessionId, message }
  const response = await fetch('/api/chat/stream', withUser({ ...post(body), signal }))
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
        signal?.throwIfAborted()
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
export const money = (cents: number, currency: 'USD' | 'CNY' = 'USD') =>
  (currency === 'CNY' ? '¥' : '$') + (cents / 100).toFixed(2)
export const nativePrice = (p: { currency?: 'USD' | 'CNY'; price_usd: number | null; price_cny: number | null }) =>
  p.currency === 'CNY' ? p.price_cny : p.price_usd
export function couponRule(title: string | null, code: string | null, currency: 'USD' | 'CNY' = 'USD') {
  if (!code) return '未使用优惠券'
  const sym = currency === 'CNY' ? '¥' : '$'
  const rule = title?.replace(/^满([\d.]+)减([\d.]+)$/, (_, min, off) => '满 ' + sym + min + ' 减 ' + sym + off)
  return rule ? rule + ' · ' + code : code
}
export const cacheRate = (u: LLMUsage) =>
  (u.prompt_tokens ? 100 * u.cached_tokens / u.prompt_tokens : 0).toFixed(1) + '%'
export const newId = () => crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-')
