export interface ProductRecord {
  parent_asin: string
  title: string
  title_zh: string | null
  price_usd: number | null
  price_cny: number | null
  store: string
  categories: string[]
  features: string[]
  description: string[]
  details: Record<string, unknown>
  average_rating: number | null
  rating_number: number
}
export interface PreferenceLedger {
  category: string | null
  hard_constraints: Record<string, string>
  soft_preferences: string[]
  excluded_terms: string[]
  max_price_usd: number | null
  min_price_usd: number | null
  min_rating: number | null
  revoked_history: string[]
}
export interface CompareItem {
  parent_asin: string
  title: string
  price_display: string
  rating_display: string
  pros: string[]
  cons: string[]
  attributes: Record<string, string>
}
export interface CompareReport {
  summary: string
  items: CompareItem[]
  recommendation: string
  missing_fields_note: string
}
export interface LLMUsage {
  prompt_tokens: number
  cached_tokens: number
  completion_tokens: number
  latency_ms: number
}
export interface TraceStep {
  step: number
  kind: 'precheck' | 'llm_turn' | 'tool_call' | 'subagent_compare' | 'guard'
  name: string
  args: Record<string, unknown>
  summary: string
  error: string | null
  duration_ms: number
  usage: LLMUsage | null
}
export interface Trace { steps: TraceStep[]; usage: LLMUsage }
export interface SavedTrace extends Trace {
  trace_id: number; session_id: string; turn_index: number; user_message: string; created_at: string
}
export interface SkuInfo {
  sku_id: string
  parent_asin: string
  color: string
  size: string
  price_cents: number
  stock: number
  version: number
}
export interface CouponInfo {
  coupon_code: string
  title: string
  min_spend_cents: number
  discount_cents: number
  active: boolean
  remaining_uses: number
}
export interface QuoteSnapshot {
  quote_id: string
  session_id: string
  sku_id: string
  quantity: number
  unit_price_cents: number
  sku_version: number
  coupon_code: string | null
  discount_cents: number
  final_price_cents: number
  status: 'PENDING' | 'EXPIRED' | 'DRIFTED' | 'CONFIRMED'
  expires_at: string
  subtotal_cents: number
}
export interface QuoteCardData { quote: QuoteSnapshot; sku: SkuInfo | null; product: ProductRecord | null }
export interface OrderRecord {
  order_id: string
  idempotency_key: string
  session_id: string
  quote_id: string
  sku_id: string
  quantity: number
  coupon_code: string | null
  subtotal_cents: number
  discount_cents: number
  final_price_cents: number
  status: string
  created_at: string
}
export interface CheckoutConfirmRequest {
  session_id: string; quote_id: string; idempotency_key: string; simulate_timeout_after_commit?: boolean
}
export interface ConfirmOrderResult {
  ok: boolean
  order: OrderRecord | null
  idempotent_replay: boolean
  error_code: string | null
  substitutes: ProductRecord[]
}
export interface PostCommitTimeout {
  ok: false; error_code: 'POST_COMMIT_TIMEOUT'; retryable: true; idempotency_key: string; message: string
}
export type DriftMode = 'stockout' | 'price_up' | 'version_bump' | 'restock'
export interface DriftDrillRequest { sku_id: string; mode: DriftMode; price_delta_cents?: number }
export interface DriftResult { sku_id: string; mode: DriftMode; before: SkuInfo; after: SkuInfo }
export interface Health {
  status: 'ok'; total_products: number; priced_products: number
  model: string; cache_backend: 'memory' | 'redis'; usd_to_cny: number
}
export interface Session {
  session_id: string
  preferences: PreferenceLedger
  history: { role: 'user' | 'assistant'; content: string }[]
  pending_quote: QuoteCardData | null
  orders: OrderRecord[]
  recent_traces: SavedTrace[]
  active_coupons: CouponInfo[]
}
export interface ChatStreamRequest { session_id: string; message: string }
interface EventPayload {
  status: { type: 'status'; stage: 'thinking' | 'tool' | 'subagent'; step: number; message: string; tool?: string }
  text_delta: { delta: string }
  product_card: { products: ProductRecord[] }
  compare_report: CompareReport
  quote_card: QuoteCardData
  trace: Trace & { preferences: PreferenceLedger; ask_attribute: string | null }
  error: { message: string }
  done: { session_id: string; ok: boolean }
}
export type ChatEvent = { [K in keyof EventPayload]: { type: K; data: EventPayload[K] } }[keyof EventPayload]
