<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, shallowRef } from 'vue'
import { cacheRate, clearMemories, deleteMemory, getHealth, getSession, memoryCandidates, newId,
  patchPreferences, saveMemory, streamChat, triggerDrift, usd } from './api'
import type { CompareReport, DriftMode, DriftResult, Health, MemoryFact, Message, PreferencePatchRequest,
  ProductRecord, QuoteCardData, Session, SkuInfo, Trace } from './types'
import ProductDrawer from './components/ProductDrawer.vue'
import QuoteCard from './components/QuoteCard.vue'
import TraceDrawer from './components/TraceDrawer.vue'

const starters = [
  ['bookmark', '记住我平时穿 M 码、预算 50 美元以内、避开真皮'],
  ['sparkles', '帮我配一套徒步装备（靴子 + 背包 + 帽子），总预算 100 美元，尽量用上 SAVE20'],
  ['receipt', '我想买 B07FTHYL4G 黑色 M 码 1 双，帮我用 SAVE10 优惠券出报价单'],
  ['sliders', '这次帮朋友买双真皮 L 码徒步靴，预算 60 美元以内'],
]
const drills: Record<DriftMode, string> = {
  price_up: '模拟涨价 +$5', stockout: '模拟售罄', version_bump: '模拟改版本', restock: '恢复库存原价',
}
const storageKey = 'shelfscout_session_id'
let sessionId = localStorage.getItem(storageKey) || newId(), turnGeneration = 0
const activeController = shallowRef<AbortController>()
const health = ref<Health>(), session = ref<Session>(), trace = ref<Trace>()
const messages = ref<Message[]>([]), pending = ref<QuoteCardData>(), diff = ref<DriftResult>()
const draft = ref(''), status = ref(''), error = ref('')
const loading = ref(true), submitting = ref(false), drawer = ref(false)
const busy = computed(() => loading.value || submitting.value || !!activeController.value)
const timeline = ref<HTMLElement>(), selected = ref<string[]>([])
const asin = ref<string | null>(null), edited = ref(false), memories = ref<MemoryFact[]>([])
const labels: Record<string, string> = {
  usual_size: '服装尺码', usual_shoe_size: '常用鞋码', preferred_color: '偏好颜色',
  excluded_material: '避开材质', typical_max_budget_usd: '常用预算', preferred_brand: '偏好品牌',
}
const describe = (m: MemoryFact) => (labels[m.key] || m.key) + ' · ' + (m.key === 'typical_max_budget_usd' ? '$' : '') + m.value
const prefs = computed(() => session.value?.preferences)
const tags = computed(() => {
  const p = prefs.value
  const chips: [string, PreferencePatchRequest][] = []
  if (!p) return chips
  if (p.category) chips.push([p.category, { clear_category: true }])
  if (p.min_price_usd != null) chips.push(['最低 $' + p.min_price_usd, { clear_min_price: true }])
  if (p.max_price_usd != null) chips.push(['预算 ≤ $' + p.max_price_usd, { clear_max_price: true }])
  if (p.min_rating != null) chips.push(['评分 ≥ ' + p.min_rating, { clear_min_rating: true }])
  for (const [k, v] of Object.entries(p.hard_constraints)) chips.push([k + ' · ' + v, { remove_hard_key: k }])
  for (const v of p.soft_preferences) chips.push([v, { remove_soft: v }])
  for (const v of p.excluded_terms) chips.push(['排除 · ' + v, { remove_excluded: v }])
  return chips
})
const eligible = computed(() => memoryCandidates(prefs.value))
function remember(fact: MemoryFact) {
  memories.value = [...memories.value.filter(m => m.key !== fact.key), fact]
}
const forget = (key?: string) => run(async () => {
  if (key) await deleteMemory(key)
  else await clearMemories()
  memories.value = key ? memories.value.filter(m => m.key !== key) : []
})
const saveDefaults = () => run(async () => {
  for (const [key, value] of Object.entries(eligible.value)) remember(await saveMemory(key, value))
})
const removeTag = (patch: PreferencePatchRequest) => run(async () => {
  session.value!.preferences = await patchPreferences(sessionId, patch)
  edited.value = true
})
function scroll(force = false) {
  const pane = timeline.value
  if (pane && (force || pane.scrollHeight - pane.scrollTop - pane.clientHeight < 65))
    nextTick(() => { pane.scrollTop = pane.scrollHeight })
}
function restore({ role, content }: Message): Message {
  if (role === 'user') return { role, content: content.replace(/\n本轮状态：[\s\S]*$/, '') }
  if (content.startsWith('{')) {
    try { content = JSON.parse(content).reply ?? content } catch { /* Plain text */ }
  }
  return { role, content }
}
async function run(action: () => Promise<void>) {
  loading.value = true
  error.value = ''
  try { await action() }
  catch (e) { error.value = String(e) }
  finally { loading.value = false }
}
function stop() {
  ++turnGeneration
  activeController.value?.abort()
  activeController.value = undefined
  status.value = ''
}
function hydrate(fresh = false) {
  stop()
  if (fresh) {
    sessionId = newId()
    session.value = pending.value = trace.value = undefined
    messages.value = []
  }
  localStorage.setItem(storageKey, sessionId)
  edited.value = drawer.value = false
  selected.value = []
  diff.value = undefined
  asin.value = null
  draft.value = ''
  return run(async () => {
    const [info, state] = await Promise.all([getHealth(), getSession(sessionId)])
    health.value = info
    session.value = state
    memories.value = state.memories
    messages.value = state.history.map(restore)
    const replies = messages.value.filter(m => m.role === 'assistant').reverse()
    replies.forEach((m, i) => { m.skills = state.recent_traces[i]?.loaded_skills })
    trace.value = state.history.length ? state.recent_traces[0] : undefined
    pending.value = state.pending_quote ?? undefined
    if (pending.value) messages.value.push({ role: 'assistant', content: '', card: pending.value })
    scroll(true)
  })
}
onMounted(() => hydrate())
async function send(message: string) {
  message = message.trim()
  if (!message || busy.value || !session.value) return
  const myGen = ++turnGeneration, controller = new AbortController()
  activeController.value = controller
  edited.value = false
  if (message === draft.value.trim()) draft.value = ''
  selected.value = []
  error.value = ''
  status.value = '正在连接...'
  const reply = reactive<Message>({ role: 'assistant', content: '' })
  controller.signal.onabort = () => { reply.stopped = true }
  messages.value.push({ role: 'user', content: message }, reply)
  scroll(true)
  try {
    await streamChat(sessionId, message, async event => {
      if (myGen !== turnGeneration) return
      const { type, data } = event
      if (type === 'status') status.value = data.message
      if (type === 'text_delta') { status.value = ''; reply.content += data.delta }
      if (type === 'product_card') reply.products = data.products
      if (type === 'compare_report') reply.report = data
      if (type === 'bundle_plan') reply.bundle = data
      if (type === 'suggestions') reply.suggestions = data.items.slice(0, 3)
      if (type === 'memory_saved') {
        reply.saved = data.items
        data.items.forEach(remember)
      }
      if (type === 'quote_card') {
        reply.card = pending.value = data
        diff.value = undefined
      }
      if (type === 'trace') {
        reply.skills = data.loaded_skills
        trace.value = data
        session.value!.preferences = data.preferences
      }
      if (type === 'error') reply.error = data.message
      if (type === 'done' && !data.ok) reply.error ||= '对话未完成，请重试。'
      scroll()
      // The server can flush all 24-character deltas in a single read.
      if (type === 'text_delta' && !document.hidden) await new Promise(resolve => setTimeout(resolve, 24))
    }, controller.signal)
  } catch (e) {
    if (myGen === turnGeneration && !controller.signal.aborted) reply.error = String(e)
  } finally {
    if (myGen === turnGeneration) { status.value = ''; activeController.value = undefined }
  }
}
function selectSku(p: ProductRecord, sku: SkuInfo) {
  asin.value = null
  send('请为 ' + p.parent_asin + ' ' + sku.color + ' ' + sku.size + '（SKU ' + sku.sku_id + '）1 件出报价单')
}
function requote({ quote: q }: QuoteCardData) {
  send('请按最新价格重新询价，SKU ' + q.sku_id + '，数量 ' + q.quantity + (q.coupon_code ? '，使用 ' + q.coupon_code : ''))
}
function toggle(id: string) {
  const ids = selected.value
  if (ids.includes(id)) ids.splice(ids.indexOf(id), 1)
  else if (ids.length < 4) ids.push(id)
}
const attributes = (report: CompareReport) => new Set(report.items.flatMap(item => Object.keys(item.attributes)))
async function closeQuote(id: string, committed: boolean) {
  if (pending.value?.quote.quote_id === id) pending.value = undefined
  if (!committed) return
  await run(async () => {
    const { orders, active_coupons } = await getSession(sessionId)
    Object.assign(session.value!, { orders, active_coupons })
  })
}
async function drill(mode: DriftMode) {
  const sku_id = pending.value?.quote.sku_id ?? diff.value?.sku_id
  if (busy.value || !sku_id || (!pending.value && mode !== 'restock')) return
  await run(async () => { diff.value = await triggerDrift({ sku_id, mode }) })
}
</script>

<template>
  <header><div class="wrap bar">
    <div class="row brand"><i><Icon name="bag"/></i>ShelfScout · 寻架</div>
    <span v-if="health" class="health tag"><i/>{{ health.total_products.toLocaleString('en-US') }} 商品 · {{ health.model }} · {{ health.cache_backend === 'redis' ? 'Redis' : 'Memory' }}</span>
    <button class="trace-toggle" :aria-expanded="drawer" aria-controls="trace" @click="drawer = !drawer">
      <Icon name="trace-icon"/>调用追踪<span v-if="trace" class="tag">Prefix Cache {{ cacheRate(trace.usage) }}</span><Icon name="down"/>
    </button>
    <button :disabled="loading || submitting" @click="hydrate(true)"><Icon name="plus"/>新会话</button>
  </div></header>
  <ProductDrawer :asin="asin" :rate="health?.usd_to_cny" :busy="busy" @close="asin = null" @select-sku="selectSku"/>
  <main class="wrap">
    <TraceDrawer v-if="drawer" :trace="trace"/>
    <div v-if="error" class="notice danger" role="alert">{{ error }} <button :disabled="busy" @click="hydrate()">重新加载</button></div>
    <div class="layout">
      <section class="panel chat" aria-label="购物对话">
        <div ref="timeline" class="timeline">
          <div v-if="!messages.length" class="welcome">
            <svg class="art" viewBox="0 0 220 116" aria-hidden="true"><use href="#welcome-art"/></svg>
            <h1>今天想找点什么？</h1>
            <p>告诉我你的需求和预算，帮你筛选商品、对比规格、生成报价。</p>
            <div class="starters">
              <button v-for="[icon, text] in starters" :key="icon" :disabled="busy || !session" @click="send(text)">
                <i><Icon :name="icon"/></i><span>{{ text }}</span><Icon name="arrow"/>
              </button>
            </div>
          </div>
          <article v-for="(m, i) in messages" :key="i" :class="m.role">
            <div v-if="m.role === 'assistant'" class="row byline"><Icon name="bag"/>寻架
              <span v-for="skill in m.skills" :key="skill" class="tag skill"><Icon name="sparkles"/>技能 · {{ skill }}</span>
            </div>
            <div v-if="m.content" class="bubble">{{ m.content }}</div>
            <small v-if="m.stopped">已停止接收</small>
            <div v-if="m.error" class="notice danger" role="alert">{{ m.error }}</div>
            <div v-if="m.products?.length" class="products">
              <section v-for="p in m.products" :key="p.parent_asin" class="product">
                <button class="title-link" @click="asin = p.parent_asin">{{ p.title_zh || p.title }}</button>
                <small class="row"><Icon name="star"/>{{ p.average_rating ?? '暂无评分' }} · {{ p.store || '未标注店铺' }}</small>
                <b class="price">{{ p.price_usd == null ? '暂无标价' : '$' + p.price_usd.toFixed(2) }}
                  <small v-if="p.price_cny != null">≈ ¥{{ p.price_cny.toFixed(2) }}</small></b>
                <div class="row">
                  <button @click="asin = p.parent_asin"><Icon name="eye"/>详情与证据</button>
                  <button :disabled="busy || (selected.length >= 4 && !selected.includes(p.parent_asin))" @click="toggle(p.parent_asin)">
                    {{ selected.includes(p.parent_asin) ? '移出对比' : '加入对比' }}</button>
                  <button v-if="p.price_usd != null" :disabled="busy" @click="send('请查 ' + p.parent_asin + ' 的规格、库存和优惠，帮我报价')">查规格报价</button>
                </div>
              </section>
            </div>
            <section v-if="m.report" class="report">
              <strong>{{ m.report.summary }}</strong>
              <div><table>
                <thead><tr><th>横向对比</th><th v-for="p in m.report.items" :key="p.parent_asin">
                  <button class="title-link" @click="asin = p.parent_asin">{{ p.title }}<Icon name="eye"/></button>
                </th></tr></thead>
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
            <section v-if="m.bundle" class="quote bundle">
              <div class="row spread"><h3>组合方案</h3>
                <span v-if="m.bundle.within_budget != null && m.bundle.items.length" class="tag" :class="{ danger: !m.bundle.within_budget }">
                  {{ m.bundle.missing_price_asins.length ? '已计价部分 · ' : '' }}{{ m.bundle.within_budget ? '预算内' : '超出预算' }} · ${{ m.bundle.budget_usd }}
                </span>
              </div>
              <button v-for="item in m.bundle.items" :key="item.parent_asin" class="bundle-item" @click="asin = item.parent_asin">
                <span>{{ item.title_zh || item.title }}</span><b>{{ usd(item.price_cents) }}</b><Icon name="eye"/>
              </button>
              <div v-if="m.bundle.missing_price_asins.length" class="notice warning row">缺少标价，未计入估算
                <button v-for="id in m.bundle.missing_price_asins" :key="id" class="link" @click="asin = id">{{ id }}</button>
              </div>
              <div v-if="m.bundle.items.length" class="breakdown">
                <div>小计<b>{{ usd(m.bundle.subtotal_cents) }}</b></div>
                <div>最优券 {{ m.bundle.best_coupon_code || '暂无可用券' }}<b>− {{ usd(m.bundle.discount_cents) }}</b></div>
                <div>组合预估实付<b class="price">{{ usd(m.bundle.final_price_cents) }}
                  <small v-if="health">≈ ¥{{ (m.bundle.final_price_cents * health.usd_to_cny / 100).toFixed(2) }}</small></b></div>
              </div>
              <div v-if="m.bundle.next_coupon_code && m.bundle.amount_to_next_coupon_cents != null" class="row unlock">
                <Icon name="ticket"/>再凑 {{ usd(m.bundle.amount_to_next_coupon_cents) }} 可解锁 {{ m.bundle.next_coupon_code }}
              </div>
            </section>
            <QuoteCard v-if="m.card" :key="m.card.quote.quote_id" :card="m.card" :rate="health?.usd_to_cny" :disabled="busy"
              @requote="requote" @inspect-product="asin = $event"
              :current="m.card.quote.quote_id === pending?.quote.quote_id" @submitting="submitting = $event"
              @confirmed="closeQuote(m.card.quote.quote_id, true)" @closed="closeQuote(m.card.quote.quote_id, $event)"
              @pick-substitute="send('改选平替 ' + $event.parent_asin + '，请按原颜色、尺码和数量查询库存并重新报价')"/>
            <div v-for="fact in m.saved?.filter(f => memories.includes(f))" :key="fact.key" class="row saved">
              <Icon name="bookmark"/>已记住：{{ describe(fact) }}<button class="link" :disabled="busy" @click="forget(fact.key)">撤销</button>
            </div>
            <div v-if="i === messages.length - 1 && m.suggestions?.length" class="row suggestions">
              <button v-for="tip in m.suggestions" :key="tip" :disabled="busy" @click="send(tip)">{{ tip }}<Icon name="arrow"/></button>
            </div>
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
            <button v-if="activeController" type="button" @click="stop"><Icon name="stop"/>停止接收</button>
            <button v-else class="primary" :disabled="busy || !draft.trim() || !session"><Icon name="send"/>发送</button></div>
        </form>
      </section>
      <aside>
        <section class="panel preferences">
          <h2><Icon name="sliders"/>购物偏好</h2>
          <h3 class="row spread">当前会话
            <button class="link" :disabled="busy || !Object.keys(eligible).length" :title="Object.values(eligible).join(' · ')" @click="saveDefaults"><Icon name="star"/>存为长期记忆</button>
          </h3>
          <div class="row" v-if="tags.length || prefs?.revoked_history.length">
            <span v-for="[label, patch] in tags" :key="JSON.stringify(patch)" class="tag" :class="{ danger: patch.remove_excluded }">{{ label }}
              <button :disabled="busy" :aria-label="'移除' + label" @click="removeTag(patch)"><Icon name="x"/></button>
            </span>
            <s v-for="word in prefs?.revoked_history" class="tag">{{ word }}</s>
          </div>
          <p v-else>对话中提到的品类、预算和偏好会显示在这里。</p>
          <button v-if="edited" class="link" :disabled="busy" @click="send('请按当前会话的新条件重新搜索')"><Icon name="search"/>按新条件重搜</button>
          <h3 class="row spread">长期记忆（跨会话）<button v-if="memories.length" class="link" :disabled="busy" @click="forget()">清空</button></h3>
          <div v-if="memories.length" class="row">
            <span v-for="m in memories" :key="m.key" class="tag neutral">{{ describe(m) }}
              <button :disabled="busy" :aria-label="'删除' + describe(m)" @click="forget(m.key)"><Icon name="x"/></button>
            </span>
          </div>
          <p v-else>说「记住我平时穿 M 码」，下次购物时沿用。</p>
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
