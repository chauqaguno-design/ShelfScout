<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref } from 'vue'
import { cacheRate, getHealth, getSession, newId, resetSession, streamChat, triggerDrift, usd } from './api'
import type { CompareReport, DriftMode, DriftResult, Health, ProductRecord, QuoteCardData, Session, Trace } from './types'
import QuoteCard from './components/QuoteCard.vue'
import TraceDrawer from './components/TraceDrawer.vue'

interface Message {
  role: 'user' | 'assistant'
  content: string
  products?: ProductRecord[]
  report?: CompareReport
  card?: QuoteCardData
  error?: string
}
const starters = [
  ['search', '帮我找 50 美元以内防水徒步靴，不要真皮'],
  ['compare', '把前两款做个横向对比，重点看价格、材质和评分'],
  ['receipt', '我想买 B07FTHYL4G 黑色 M 码 1 双，帮我用 SAVE10 优惠券出报价单'],
  ['sliders', '还是改要 30 美元以内，不要黑色'],
]
const drills: Record<DriftMode, string> = {
  price_up: '模拟涨价 +$5', stockout: '模拟售罄', version_bump: '模拟改版本', restock: '恢复库存原价',
}
const sessionId = localStorage.getItem('shelfscout_session_id') || newId()
localStorage.setItem('shelfscout_session_id', sessionId)
const health = ref<Health>(), session = ref<Session>(), trace = ref<Trace>()
const messages = ref<Message[]>([]), pending = ref<QuoteCardData>(), diff = ref<DriftResult>()
const draft = ref(''), status = ref(''), error = ref('')
const loading = ref(true), submitting = ref(false), drawer = ref(false)
const busy = computed(() => loading.value || submitting.value)
const timeline = ref<HTMLElement>(), selected = ref<string[]>([])
const prefs = computed(() => session.value?.preferences)
const tags = computed(() => {
  const p = prefs.value
  if (!p) return []
  return [p.category, p.min_price_usd != null && '最低 $' + p.min_price_usd,
    p.max_price_usd != null && '预算 ≤ $' + p.max_price_usd, p.min_rating != null && '评分 ≥ ' + p.min_rating,
    ...Object.entries(p.hard_constraints).map(([k, v]) => k + ' · ' + v), ...p.soft_preferences].filter(Boolean)
})
function scroll(force = false) {
  const pane = timeline.value
  if (pane && (force || pane.scrollHeight - pane.scrollTop - pane.clientHeight < 65))
    nextTick(() => { pane.scrollTop = pane.scrollHeight })
}
function restore({ role, content }: Message): Message {
  if (role === 'assistant' && content.startsWith('{')) {
    try { content = JSON.parse(content).reply ?? content } catch { /* Plain text */ }
  }
  return { role, content }
}
async function hydrate(reset = false) {
  loading.value = true
  error.value = ''
  try {
    if (reset) await resetSession(sessionId)
    const [info, state] = await Promise.all([getHealth(), getSession(sessionId)])
    health.value = info
    session.value = state
    messages.value = state.history.map(restore)
    trace.value = state.history.length ? state.recent_traces[0] : undefined
    pending.value = state.pending_quote ?? undefined
    if (pending.value) messages.value.push({ role: 'assistant', content: '', card: pending.value })
    selected.value = []
    diff.value = undefined
    drawer.value = false
    draft.value = ''
    scroll(true)
  } catch (e) { error.value = '会话加载失败，请检查后端连接。' + String(e) }
  finally { loading.value = false }
}
onMounted(() => hydrate())

async function send(message: string) {
  message = message.trim()
  if (!message || busy.value || !session.value) return
  loading.value = true
  if (message === draft.value.trim()) draft.value = ''
  selected.value = []
  error.value = ''
  status.value = '正在连接...'
  const reply = reactive<Message>({ role: 'assistant', content: '' })
  messages.value.push({ role: 'user', content: message }, reply)
  scroll(true)
  try {
    await streamChat(sessionId, message, async event => {
      const { type, data } = event
      if (type === 'status') status.value = data.message
      if (type === 'text_delta') { status.value = ''; reply.content += data.delta }
      if (type === 'product_card') reply.products = data.products
      if (type === 'compare_report') reply.report = data
      if (type === 'quote_card') {
        reply.card = pending.value = data
        diff.value = undefined
      }
      if (type === 'trace') {
        trace.value = data
        session.value!.preferences = data.preferences
      }
      if (type === 'error') reply.error = data.message
      if (type === 'done' && !data.ok) reply.error ||= '对话未完成，请重试。'
      scroll()
      // The server can flush all 24-character deltas in a single read.
      if (type === 'text_delta' && !document.hidden) await new Promise(resolve => setTimeout(resolve, 24))
    })
  } catch (e) { reply.error = String(e) }
  finally { status.value = ''; loading.value = false }
}
function toggle(id: string) {
  const ids = selected.value
  if (ids.includes(id)) ids.splice(ids.indexOf(id), 1)
  else if (ids.length < 4) ids.push(id)
}
function attributes(report: CompareReport) {
  return new Set(report.items.flatMap(item => Object.keys(item.attributes)))
}
async function closeQuote(id: string, committed: boolean) {
  if (pending.value?.quote.quote_id === id) pending.value = undefined
  if (!committed) return
  try {
    const fresh = await getSession(sessionId)
    session.value!.orders = fresh.orders
    session.value!.active_coupons = fresh.active_coupons
  } catch (e) { error.value = '订单刷新失败。' + String(e) }
}
async function drill(mode: DriftMode) {
  const sku_id = pending.value?.quote.sku_id ?? diff.value?.sku_id
  if (busy.value || !sku_id || (!pending.value && mode !== 'restock')) return
  loading.value = true
  error.value = ''
  try { diff.value = await triggerDrift({ sku_id, mode }) }
  catch (e) { error.value = String(e) }
  finally { loading.value = false }
}
</script>

<template>
  <header><div class="wrap bar">
    <div class="row brand"><i><Icon name="bag"/></i>ShelfScout · 寻架</div>
    <span v-if="health" class="health tag"><i/>{{ health.total_products.toLocaleString('en-US') }} 商品 · {{ health.model }} · {{ health.cache_backend === 'redis' ? 'Redis' : 'Memory' }}</span>
    <button class="trace-toggle" :aria-expanded="drawer" aria-controls="trace" @click="drawer = !drawer">
      <Icon name="trace-icon"/>调用追踪<span v-if="trace" class="tag">Prefix Cache {{ cacheRate(trace.usage) }}</span><Icon name="down"/>
    </button>
    <button :disabled="busy" @click="hydrate(true)"><Icon name="plus"/>新会话</button>
  </div></header>
  <main class="wrap">
    <TraceDrawer v-if="drawer" :trace="trace"/>
    <div v-if="error" class="notice danger" role="alert">{{ error }} <button :disabled="busy" @click="hydrate()">重新加载</button></div>
    <div class="layout">
      <section class="panel chat" aria-label="购物对话">
        <div ref="timeline" class="timeline">
          <div v-if="!messages.length" class="welcome">
            <svg class="art" viewBox="0 0 220 116" aria-hidden="true">
              <ellipse cx="110" cy="103" rx="85" ry="5" fill="#e6f3ef" stroke="none"/>
              <path fill="#c1ebe0" d="M66 35h77l8 64H54Z"/>
              <path fill="#f0fbf6" d="M66 35h61l5 64H54Z"/>
              <path d="M80 43V28a16 16 0 1 1 32 0v15" stroke-width="3"/>
              <path fill="#f6cd7b" d="m53 57 21-3 9 18-23 18-18-18z"/>
              <path d="M65 63q-4-22 15-23M60 75l7-6" />
              <circle cx="137" cy="64" r="27" fill="white" stroke-width="3"/>
              <circle cx="137" cy="64" r="21" fill="#ccf0e6"/>
              <path d="M126 60q2-6 9-7" stroke="white" stroke-width="4"/>
              <path d="m156 84 17 17" stroke-width="9"/><path d="m157 85 15 15" stroke="#50aa9b" stroke-width="5"/>
              <path d="M37 30v14m-7-7h14m133-14v10m-5-5h10M191 65h8m-4-4v8" stroke="#50aa9b"/>
              <circle cx="155" cy="14" r="3" fill="#f6cd7b" stroke="none"/>
            </svg>
            <h1>今天想找点什么？</h1>
            <p>告诉我你的需求和预算，帮你筛选商品、对比规格、生成报价。</p>
            <div class="starters">
              <button v-for="[icon, text] in starters" :key="icon" :disabled="busy || !session" @click="send(text)">
                <i><Icon :name="icon"/></i><span>{{ text }}</span><Icon name="arrow"/>
              </button>
            </div>
          </div>
          <article v-for="(m, i) in messages" :key="i" :class="m.role">
            <div v-if="m.role === 'assistant'" class="row byline"><Icon name="bag"/>寻架</div>
            <div v-if="m.content" class="bubble">{{ m.content }}</div>
            <div v-if="m.error" class="notice danger" role="alert">{{ m.error }}</div>
            <div v-if="m.products?.length" class="products">
              <section v-for="p in m.products" :key="p.parent_asin" class="product">
                <strong>{{ p.title_zh || p.title }}</strong>
                <small class="row"><Icon name="star"/>{{ p.average_rating ?? '暂无评分' }} · {{ p.store || '未标注店铺' }}</small>
                <b class="price">{{ p.price_usd == null ? '暂无标价' : '$' + p.price_usd.toFixed(2) }}
                  <small v-if="p.price_cny != null">≈ ¥{{ p.price_cny.toFixed(2) }}</small></b>
                <div class="row">
                  <button :disabled="busy || (selected.length >= 4 && !selected.includes(p.parent_asin))" @click="toggle(p.parent_asin)">
                    {{ selected.includes(p.parent_asin) ? '移出对比' : '加入对比' }}</button>
                  <button :disabled="busy" @click="send('请查 ' + p.parent_asin + ' 的规格、库存和优惠，帮我报价')">查规格报价</button>
                </div>
              </section>
            </div>
            <section v-if="m.report" class="report">
              <strong>{{ m.report.summary }}</strong>
              <div><table>
                <thead><tr><th>横向对比</th><th v-for="p in m.report.items" :key="p.parent_asin">{{ p.title }}</th></tr></thead>
                <tbody>
                  <tr><th>价格</th><td v-for="p in m.report.items">{{ p.price_display }}</td></tr>
                  <tr><th>评分</th><td v-for="p in m.report.items">{{ p.rating_display }}</td></tr>
                  <tr v-for="key in attributes(m.report)" :key="key"><th>{{ key }}</th><td v-for="p in m.report.items">{{ p.attributes[key] || '未标注' }}</td></tr>
                  <tr><th>优点</th><td v-for="p in m.report.items">{{ p.pros.join('、') || '—' }}</td></tr>
                  <tr><th>不足</th><td v-for="p in m.report.items">{{ p.cons.join('、') || '—' }}</td></tr>
                </tbody>
              </table></div>
              {{ m.report.recommendation }}<small>{{ m.report.missing_fields_note }}</small>
            </section>
            <QuoteCard v-if="m.card" :key="m.card.quote.quote_id" :card="m.card" :rate="health?.usd_to_cny" :disabled="busy"
              :current="m.card.quote.quote_id === pending?.quote.quote_id" @submitting="submitting = $event"
              @confirmed="closeQuote(m.card.quote.quote_id, true)" @closed="closeQuote(m.card.quote.quote_id, $event)"
              @pick-substitute="send('改选平替 ' + $event.parent_asin + '，请按原颜色、尺码和数量查询库存并重新报价')"/>
          </article>
          <span v-if="status" class="tag status" role="status">{{ status }}</span>
        </div>
        <div v-if="selected.length" class="row selection">
          已选 {{ selected.length }} / 4
          <button :disabled="busy || selected.length < 2" @click="send('请横向对比 ' + selected.join('、') + ' 的价格、材质和评分')">开始对比</button>
          <button @click="selected = []">清空</button>
        </div>
        <form @submit.prevent="send(draft)">
          <textarea v-model="draft" rows="2" maxlength="2000" aria-label="购物需求" placeholder="输入购物需求，或继续追问…"
            @keydown.enter.exact="!$event.isComposing && ($event.preventDefault(), send(draft))"></textarea>
          <div class="row spread"><small>Enter 发送 · Shift + Enter 换行</small>
            <button class="primary" :disabled="busy || !draft.trim() || !session"><Icon name="send"/>发送</button></div>
        </form>
      </section>
      <aside>
        <section class="panel">
          <h2><Icon name="sliders"/>偏好账本</h2>
          <div v-if="tags.length || prefs?.excluded_terms.length || prefs?.revoked_history.length" class="row">
            <span v-for="tag in tags" class="tag">{{ tag }}</span>
            <span v-for="word in prefs?.excluded_terms" class="tag danger">排除 · {{ word }}</span>
            <s v-for="word in prefs?.revoked_history" class="tag">{{ word }}</s>
          </div>
          <p v-else>对话中提到的品类、预算和偏好会显示在这里。</p>
        </section>
        <section class="panel">
          <h2><Icon name="flask"/>故障演练<span class="tag" :class="{ neutral: !pending }">{{ pending ? '可演练' : '等待报价' }}</span></h2>
          <p>{{ pending ? 'SKU · ' + pending.quote.sku_id : '生成报价后，可模拟价格、库存或版本变化。' }}</p>
          <div class="drills">
            <button v-for="(label, mode) in drills" :key="mode" :disabled="busy || (!pending && !(diff && mode === 'restock'))" @click="drill(mode)">
              <Icon :name="mode"/>{{ label }}
            </button>
          </div>
          <div v-if="diff" class="notice warning" role="status">
            {{ diff.sku_id }} · {{ drills[diff.mode] }}
            <div>价格 {{ usd(diff.before.price_cents) }} → {{ usd(diff.after.price_cents) }}</div>
            库存 {{ diff.before.stock }} → {{ diff.after.stock }} · 版本 v{{ diff.before.version }} → v{{ diff.after.version }}
          </div>
        </section>
        <section class="panel orders">
          <h2><Icon name="receipt"/>会话订单<span class="count">{{ session?.orders.length ?? 0 }}</span></h2>
          <p v-if="!session?.orders.length">暂无订单</p>
          <div v-for="order in session?.orders" :key="order.order_id" class="order">
            <div class="row spread">{{ order.sku_id }} × {{ order.quantity }}<b>{{ usd(order.final_price_cents) }}</b></div>
            <small>{{ order.order_id }}</small>
          </div>
          <h2><Icon name="ticket"/>可用优惠券</h2>
          <p v-if="!session?.active_coupons.length">暂无可用优惠券</p>
          <div v-for="c in session?.active_coupons" :key="c.coupon_code" class="coupon">
            <b>{{ c.coupon_code }}</b><span>满 ${{ c.min_spend_cents / 100 }} 减 ${{ c.discount_cents / 100 }}</span>
            <small>剩 {{ c.remaining_uses }} 张</small>
          </div>
        </section>
      </aside>
    </div>
  </main>
</template>
