export interface ProductRecord {
  parent_asin: string
  title: string
  title_zh: string | null
  summary_zh: string | null
  currency?: 'USD' | 'CNY'
  price_usd: number | null
  price_cny: number | null
  image_url?: string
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
export interface Trace { steps: TraceStep[]; usage: LLMUsage; loaded_skills?: string[] }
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
export interface SkuQuantity { sku_id: string; quantity: number }
export interface Selection extends SkuQuantity { skus: SkuInfo[] }
export interface OrderLineItem extends SkuQuantity {
  parent_asin: string; color: string; size: string
  unit_price_cents: number; line_subtotal_cents: number
}
export interface QuoteLineItem extends OrderLineItem { sku_version: number }
export interface QuoteSnapshot {
  quote_id: string
  session_id: string
  sku_id: string | null
  quantity: number
  unit_price_cents: number | null
  sku_version: number | null
  item_count: number
  items: QuoteLineItem[]
  coupon_code: string | null
  discount_cents: number
  final_price_cents: number
  status: 'PENDING' | 'EXPIRED' | 'DRIFTED' | 'CONFIRMED'
  expires_at: string
  subtotal_cents: number
}
export interface QuoteCardData {
  quote: QuoteSnapshot; sku: SkuInfo | null; product: ProductRecord | null
  items: (QuoteLineItem & { sku: SkuInfo; product: ProductRecord })[]
  coupon_title: string | null
}
export interface OrderRecord {
  order_id: string
  idempotency_key: string
  session_id: string
  quote_id: string
  sku_id: string | null
  item_count: number
  items: OrderLineItem[]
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
  current_sku?: SkuInfo | null
  drifted_sku_id: string | null
  drifted_parent_asin: string | null
}
export interface ProductDetailResponse { product: ProductRecord; skus: SkuInfo[]; active_coupons: CouponInfo[] }
export type MemoryCategory = 'constraint' | 'preference' | 'context'
export interface MemoryFact {
  key: string
  value: string
  category?: MemoryCategory
  exclude_terms?: string[]
  source: string
  updated_at: string
}
export interface MemoryRevision {
  id: number; key: string; version: number; operation: 'set' | 'retract'
  value: string | null; source: string; source_quote: string | null; created_at: string
}
export interface PreferencePatchRequest {
  remove_excluded?: string
  remove_hard_key?: string
  remove_soft?: string
  clear_max_price?: boolean
  clear_min_price?: boolean
  clear_min_rating?: boolean
  clear_category?: boolean
}
export interface BundleItem { parent_asin: string; title: string; title_zh?: string | null; price_usd: number; price_cents: number }
export interface BundleEstimate {
  items: BundleItem[]
  missing_price_asins: string[]
  subtotal_cents: number
  best_coupon_code: string | null
  discount_cents: number
  final_price_cents: number
  budget_usd: number | null
  within_budget: boolean | null
  next_coupon_code: string | null
  amount_to_next_coupon_cents: number | null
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
  catalog_locale?: 'en' | 'zh'; currency?: 'USD' | 'CNY'; embedding_model?: string | null
}
export type Tab = 'results' | 'compare' | 'shortlist'
export type SwapGoal = 'higher_rating' | 'lower_price'
export interface SwapRequest { parent_asin: string; goal: SwapGoal; exclude_asins: string[] }
export interface Replacement extends SwapRequest { replacement_asin: string }
export interface Candidate extends ProductRecord {
  price_delta_usd: number | null
  rating_delta: number | null
  preserved_constraints: string[]
}
export interface Shortlist {
  shortlist: ProductRecord[]
  shortlist_summary: {
    subtotal_cents: number; missing_price_count: number
    split_discount_cents: number; split_final_cents: number
    reference_threshold_cents: number | null; reference_discount_cents: number | null
    bundle_coupon_code: string | null; bundle_coupon_title: string | null
    bundle_discount_cents: number; bundle_final_cents: number
    next_coupon_code: string | null; next_coupon_title: string | null
    gap_cents: number | null
  }
}
export interface Stage extends Shortlist {
  products: ProductRecord[]
  compare_report: CompareReport | null
  bundle_estimate: BundleEstimate | null
  active_tab: Tab
}
export interface Session {
  user_id: string
  stage: Stage
  session_id: string
  preferences: PreferenceLedger
  last_search_filters?: Record<string, unknown>
  memories: MemoryFact[]
  history: { role: 'user' | 'assistant'; content: string }[]
  pending_quote: QuoteCardData | null
  orders: (Omit<OrderRecord, 'items'> & {
    items: (OrderLineItem & { title: string; title_zh: string | null })[]
    coupon_title: string | null
  })[]
  recent_traces: SavedTrace[]
  active_coupons: CouponInfo[]
}
export interface Message {
  role: 'user' | 'assistant'
  content: string
  update?: string
  askAttribute?: string
  skills?: string[]; suggestions?: string[]; saved?: MemoryFact[]
  error?: string; stopped?: boolean
}
export interface ChatStreamRequest { session_id: string; message: string }
interface EventPayload {
  status: { type: 'status'; stage: 'thinking' | 'tool' | 'subagent'; step: number; message: string; tool?: string }
  text_delta: { delta: string }
  product_card: { products: ProductRecord[] }
  compare_report: CompareReport
  quote_card: QuoteCardData
  cart_update: {
    cart: {
      item_count: number
      subtotal_cents: number
      final_price_cents: number
      best_coupon_code: string | null
      amount_to_next_coupon_cents: number | null
      shortlist_asins: string[]
    }
    shortlist?: ProductRecord[]
    shortlist_summary?: Shortlist['shortlist_summary']
  }
  bundle_plan: BundleEstimate
  suggestions: { items: string[] }
  memory_saved: { items: MemoryFact[] }
  trace: Trace & {
    preferences: PreferenceLedger
    last_search_filters?: Record<string, unknown>
    ask_attribute: string | null
  }
  error: { message: string }
  done: { session_id: string; ok: boolean }
}
export type ChatEvent = { [K in keyof EventPayload]: { type: K; data: EventPayload[K] } }[keyof EventPayload]
