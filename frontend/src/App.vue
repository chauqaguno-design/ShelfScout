<script setup lang="ts">
import { computed, nextTick, onMounted, reactive, ref, shallowRef, watch } from 'vue'
import { bundleQuote, couponRule, getProductDetail, cacheRate, clearMemories, deleteMemory, getHealth, getSession, memoryCandidates, money, newId,
  getActiveUserId, setActiveUserId, memoryHistory, patchPreferences, patchStage, putShortlist, retractMemory, saveMemory, streamChat, triggerDrift } from './api'
import type { Replacement, Tab, DriftMode, DriftResult, Health, MemoryFact, MemoryRevision, Message, PreferencePatchRequest,
  ProductRecord, QuoteCardData, Session, SkuInfo, SkuQuantity, Trace } from './types'
import ProductDrawer from './components/ProductDrawer.vue'
import ShoppingStage from './components/ShoppingStage.vue'
import TraceDrawer from './components/TraceDrawer.vue'

const isZh = computed(() => health.value?.catalog_locale === 'zh' || health.value?.currency === 'CNY')
const cur = computed<'USD' | 'CNY'>(() => isZh.value ? 'CNY' : 'USD')
const sym = computed(() => isZh.value ? '¥' : '$')
const fmt = (cents: number) => money(cents, cur.value)
const starters = computed(() => isZh.value ? [
  ['sparkles', '帮我配一套家用厨房升级组合（不锈钢菜刀 + 保温杯），总预算 350 元，凑满 ¥300 减 ¥40'],
  ['search', '帮我挑一款便携式热敷眼部按摩仪，把最推荐的那款直接加进选购清单'],
  ['bookmark', '记住我运动鞋穿 42 码、自购避开真皮，另外下月准备一家三口秋季露营'],
  ['bag', '这次帮朋友买一款 200 元以内的不锈钢家用菜刀'],
] : [
  ['sparkles', '帮我配一套徒步装备（靴子 + 背包 + 帽子），总预算 100 美元（凑满 $80 减 $15）'],
  ['search', '找一双 45 美元以内的防水徒步靴，不要真皮'],
  ['bookmark', '记住我平时穿 M 码、预算 50 美元以内、避开真皮'],
  ['bag', '这次帮朋友买双真皮徒步靴，预算 60 美元以内'],
])
const drills = computed<Record<DriftMode, string>>(() => ({
  price_up: isZh.value ? '模拟涨价 +¥20' : '模拟涨价 +$5',
  stockout: '模拟售罄', version_bump: '模拟改版本', restock: '恢复库存原价',
}))
const storageKey = 'shelfscout_session_id'
const activeUser = ref(getActiveUserId())
const legacySession = localStorage.getItem(storageKey)
if (legacySession) {
  if (!localStorage.getItem(storageKey + ':default'))
    localStorage.setItem(storageKey + ':default', legacySession)
  localStorage.removeItem(storageKey)
}
let sessionId: string, turnGeneration = 0
const activeController = shallowRef<AbortController>()
const health = ref<Health>(), session = ref<Session>(), trace = ref<Trace>()
const messages = ref<Message[]>([]), card = ref<QuoteCardData>(), diff = ref<DriftResult>()
const draft = ref(''), clarifyDraft = ref(''), status = ref(''), error = ref('')
const askLabels: Record<string, string> = {
  max_price_usd: '预算上限', max_price_cny: '预算上限',
  min_price_usd: '最低价格', min_price_cny: '最低价格',
  bundle_budget_usd: '组合总预算', bundle_budget_cny: '组合总预算',
  category: '商品品类', material: '材质要求', color: '颜色偏好',
  brand: '品牌偏好', min_rating: '评分要求', relaxation: '条件放宽',
  excluded_terms: '排除条件', excluded_material: '排除材质',
}
function askLabel(attr?: string) {
  return (attr && askLabels[attr]) || attr || '补充偏好'
}
function submitClarify() {
  const text = clarifyDraft.value.trim()
  if (!text || busy.value) return
  clarifyDraft.value = ''
  send(text)
}
const loading = ref(true), submitting = ref(false), drawer = ref(false)
const busy = computed(() => loading.value || submitting.value || !!activeController.value)
const timeline = ref<HTMLElement>(), menu = ref<HTMLDialogElement>()
const panel = ref<'preferences' | 'orders'>('preferences'), engineering = ref(false)
const pending = computed(() => session.value?.pending_quote)
const drillSku = ref('')
watch(() => pending.value?.quote.quote_id, () => {
  const items = pending.value?.items
  if (items?.length && !items.some(i => i.sku_id === drillSku.value)) drillSku.value = items[0].sku_id
})
const listed = computed(() => session.value?.stage.shortlist.map(p => p.parent_asin) ?? [])
function show(view: 'preferences' | 'orders') {
  panel.value = view
  menu.value?.showModal()
}
async function refresh() {
  const state = await getSession(sessionId)
  if (state.user_id !== activeUser.value || state.session_id !== sessionId)
    throw new Error('当前会话已切换')
  session.value = state
  memories.value = state.memories
  card.value = state.pending_quote ?? undefined
  return state
}
function setTab(tab: Tab) {
  const stage = session.value?.stage
  if (!stage || busy.value) return
  const previous = stage.active_tab
  stage.active_tab = tab
  if (previous !== tab) run(async () => {
    try { await patchStage(sessionId, tab) }
    catch (e) { stage.active_tab = previous; throw e }
  })
  if (window.matchMedia('(max-width: 900px)').matches)
    document.querySelector('.stage')?.scrollIntoView({ block: 'start' })
}
function toggleList(id: string) {
  if (!session.value || busy.value) return
  const ids = listed.value.includes(id) ? listed.value.filter(i => i !== id) : [...listed.value, id]
  run(async () => { Object.assign(session.value!.stage, await putShortlist(sessionId, ids)) })
}
function replace(change: Replacement) {
  if (busy.value) return
  run(async () => {
    await patchStage(sessionId, session.value!.stage.active_tab, change)
    await refresh()
  })
}
const asin = ref<string | null>(null), edited = ref(false), memories = ref<MemoryFact[]>([])
const labels: Record<string, string> = {
  usual_size: '服装尺码', usual_shoe_size: '常用鞋码', preferred_color: '偏好颜色',
  excluded_material: '避开材质/成分', typical_max_budget_usd: '常用预算',
  typical_max_budget_cny: '预算备注', preferred_brand: '偏好品牌',
  current_project: '当前企划', shoe_sizing: '鞋码习惯', avoid_leather: '避开真皮',
}
const catLabels: Record<string, string> = {
  constraint: '红线', preference: '偏好', context: '背景',
}
const describe = (m: MemoryFact) => {
  const cat = m.category ? `[${catLabels[m.category] || m.category}] ` : ''
  const prefix = m.key === 'typical_max_budget_usd' ? '$' : m.key === 'typical_max_budget_cny' ? '¥' : ''
  return cat + (labels[m.key] || m.key) + ' · ' + prefix + m.value
}
const lastSearchChips = computed(() => {
  const f = session.value?.last_search_filters
  if (!f || !isZh.value) return [] as string[]
  const out: string[] = []
  if (typeof f.query === 'string' && f.query) out.push('搜索词 · ' + f.query)
  if (typeof f.category === 'string' && f.category) out.push(f.category)
  if (typeof f.min_price_cny === 'number') out.push('最低 ¥' + f.min_price_cny)
  if (typeof f.max_price_cny === 'number') out.push('预算 ≤ ¥' + f.max_price_cny)
  if (typeof f.material === 'string' && f.material) out.push('材质 · ' + f.material)
  if (typeof f.color === 'string' && f.color) out.push('颜色 · ' + f.color)
  if (Array.isArray(f.must_exclude)) {
    for (const term of f.must_exclude) if (typeof term === 'string') out.push('排除 · ' + term)
  }
  return out
})
const prefs = computed(() => session.value?.preferences)
const tags = computed(() => {
  const p = prefs.value
  const chips: [string, PreferencePatchRequest][] = []
  if (!p) return chips
  if (p.category) chips.push([p.category, { clear_category: true }])
  if (p.min_price_usd != null) chips.push(['最低 ' + sym.value + p.min_price_usd, { clear_min_price: true }])
  if (p.max_price_usd != null) chips.push(['预算 ≤ ' + sym.value + p.max_price_usd, { clear_max_price: true }])
  if (p.min_rating != null) chips.push(['评分 ≥ ' + p.min_rating, { clear_min_rating: true }])
  for (const [k, v] of Object.entries(p.hard_constraints)) chips.push([k + ' · ' + v, { remove_hard_key: k }])
  for (const v of p.soft_preferences) chips.push([v, { remove_soft: v }])
  for (const v of p.excluded_terms) chips.push(['排除 · ' + v, { remove_excluded: v }])
  return chips
})
const eligible = computed(() => memoryCandidates(prefs.value, cur.value))
const revisions = ref<MemoryRevision[]>([]), historyOpen = ref(false)
const loadHistory = async () => {
  if (!historyOpen.value) return
  const uid = activeUser.value
  const { items } = await memoryHistory()
  if (uid === activeUser.value && historyOpen.value) revisions.value = items
}
function toggleHistory(event: Event) {
  historyOpen.value = (event.target as HTMLDetailsElement).open
  if (historyOpen.value) run(loadHistory)
  else revisions.value = []
}
function remember(fact: MemoryFact) {
  memories.value = [...memories.value.filter(m => m.key !== fact.key), fact]
}
const forget = (key?: string, purge = false) => run(async () => {
  if (purge && !window.confirm('彻底删除' + (key ? labels[key] : '全部长期偏好') + '及其变更历史？此操作无法撤销。')) return
  if (key) await (purge ? deleteMemory(key) : retractMemory(key))
  else await clearMemories()
  memories.value = key ? memories.value.filter(m => m.key !== key) : []
  revisions.value = []
  await loadHistory()
})
const saveDefaults = () => run(async () => {
  for (const [key, value] of Object.entries(eligible.value)) remember(await saveMemory(key, value))
  await loadHistory()
})
const removeTag = (patch: PreferencePatchRequest) => run(async () => {
  await patchPreferences(sessionId, patch)
  await refresh()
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
function switchUser() {
  setActiveUserId(activeUser.value)
  historyOpen.value = false
  revisions.value = []
  memories.value = []
  drillSku.value = ''
  hydrate()
}
function hydrate(fresh = false) {
  stop()
  const key = storageKey + ':' + activeUser.value
  sessionId = fresh ? newId() : localStorage.getItem(key) || newId()
  localStorage.setItem(key, sessionId)
  session.value = card.value = trace.value = undefined
  messages.value = []
  clarifyDraft.value = ''
  edited.value = drawer.value = false
  diff.value = undefined
  asin.value = null
  draft.value = ''
  return run(async () => {
    const [info, state] = await Promise.all([getHealth(), refresh()])
    health.value = info
    messages.value = state.history.map(restore)
    const replies = messages.value.filter(m => m.role === 'assistant').reverse()
    replies.forEach((m, i) => { m.skills = state.recent_traces[i]?.loaded_skills })
    trace.value = state.history.length ? state.recent_traces[0] : undefined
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
  clarifyDraft.value = ''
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
      if (type === 'status') status.value = engineering.value ? data.message :
        data.stage === 'thinking' ? '正在整理需求…' : data.stage === 'subagent' ? '正在比较商品…' : '正在核对商品与偏好…'
      if (type === 'text_delta') { status.value = ''; reply.content += data.delta }
      if (type === 'product_card') reply.update = '已更新 ' + data.products.length + ' 件推荐'
      if (type === 'compare_report') reply.update = '已更新横向对比'
      if (type === 'bundle_plan') reply.update = '已更新组合试算和清单'
      if (type === 'suggestions') reply.suggestions = data.items.slice(0, 3)
      if (type === 'memory_saved') {
        reply.saved = data.items
        data.items.forEach(remember)
      }
      if (type === 'quote_card') {
        reply.update = '已生成单件报价'
        diff.value = undefined
      }
      if (type === 'cart_update') {
        reply.update = '已同步更新选购清单（' + data.cart.item_count + ' 件）'
        if (session.value) {
          if (data.shortlist) session.value.stage.shortlist = data.shortlist
          if (data.shortlist_summary) session.value.stage.shortlist_summary = data.shortlist_summary
          session.value.stage.active_tab = 'shortlist'
        }
      }
      if (type === 'trace') {
        reply.skills = data.loaded_skills
        reply.askAttribute = data.ask_attribute || undefined
        trace.value = data
        session.value!.preferences = data.preferences
        if (data.last_search_filters) session.value!.last_search_filters = data.last_search_filters
      }
      if (type === 'error') reply.error = engineering.value ? data.message : '暂时无法完成本次请求，请稍后重试。'
      if (type === 'done' && !data.ok) reply.error ||= '对话未完成，请重试。'
      scroll()
      // The server can flush all 24-character deltas in a single read.
      if (type === 'text_delta' && !document.hidden) await new Promise(resolve => setTimeout(resolve, 24))
    }, controller.signal)
    if (myGen === turnGeneration) {
      await refresh()
      await loadHistory()
    }
  } catch (e) {
    if (myGen === turnGeneration && !controller.signal.aborted) reply.error = String(e)
  } finally {
    if (myGen === turnGeneration) { status.value = ''; activeController.value = undefined }
  }
}
function selectSku(p: ProductRecord, sku: SkuInfo) {
  asin.value = null
  send('请为 ' + p.parent_asin + ' ' + sku.color + ' ' + sku.size + '（' + sku.sku_id + '）1 件出报价，使用可用的最优优惠券')
}
async function showQuote(items: SkuQuantity[]) {
  const next = await bundleQuote(sessionId, items)
  card.value = session.value!.pending_quote = next
  diff.value = undefined
}
function generate(items: SkuQuantity[]) {
  if (!busy.value) run(() => showQuote(items))
}
function substitute(skuId: string, product: ProductRecord) {
  const original = card.value?.items
  const old = original?.find(i => i.sku_id === skuId)
  if (busy.value || !original || !old) return
  run(async () => {
    const asin = product.parent_asin
    const { skus } = await getProductDetail(asin, false)
    const eligible = skus.filter(s => s.stock >= old.quantity)
    const sku = eligible.find(s => s.color === old.color && s.size === old.size)
      ?? eligible.find(s => s.size === old.size) ?? eligible[0]
    if (!sku) throw new Error('平替库存不足，请改选其他商品。')
    const items = original.map(i => ({
      sku_id: i.sku_id === skuId ? sku.sku_id : i.sku_id, quantity: i.quantity,
    }))
    await showQuote(items)
    if (listed.value.includes(old.parent_asin)) {
      const ids = listed.value.map(id => id === old.parent_asin ? asin : id)
      Object.assign(session.value!.stage, await putShortlist(sessionId, ids))
    }
  })
}
async function closeQuote(committed: boolean) {
  if (!session.value) return
  session.value.pending_quote = null
  if (committed) await run(async () => {
    const state = await getSession(sessionId)
    Object.assign(session.value!, { orders: state.orders, active_coupons: state.active_coupons })
    session.value!.stage.shortlist_summary = state.stage.shortlist_summary
  })
}
async function drill(mode: DriftMode) {
  const sku_id = pending.value ? drillSku.value : diff.value?.sku_id
  if (busy.value || !sku_id || (!pending.value && mode !== 'restock')) return
  const delta = mode === 'price_up' && isZh.value ? 2000 : 500
  await run(async () => { diff.value = await triggerDrift({ sku_id, mode, price_delta_cents: delta }) })
}
</script>

<template>
  <header>
    <div class="wrap bar topbar">
      <div class="row brand"><i><Icon name="bag"/></i>ShelfScout · 寻架
        <select v-model="activeUser" class="user-switch" aria-label="切换用户" :disabled="busy" @change="switchUser">
          <option value="default">默认用户 A</option>
          <option value="demo_b">演示用户 B</option>
        </select>
      </div>
      <button @click="show('preferences')"><Icon name="sliders"/>我的偏好<span class="count">{{ tags.length + memories.length }}</span></button>
      <button @click="show('orders')"><Icon name="receipt"/>历史订单<span class="count">{{ session?.orders.length ?? 0 }}</span></button>
      <button :aria-pressed="engineering" @click="engineering = !engineering; drawer = false">
        <Icon name="trace-icon"/>工程演示<span class="switch"/>
      </button>
      <button class="primary" :disabled="loading || submitting" @click="hydrate(true)"><Icon name="plus"/>新会话</button>
    </div>
    <div v-if="engineering" class="wrap row engineering">
      <span v-if="health" class="health tag"><i/>{{ health.total_products.toLocaleString('en-US') }} {{ isZh ? '中文商品' : '商品' }} · {{ health.model }}<template v-if="health.embedding_model"> · {{ health.embedding_model }}</template> · {{ health.cache_backend === 'redis' ? 'Redis' : 'Memory' }}</span>
      <button class="trace-toggle" :aria-expanded="drawer" aria-controls="trace" @click="drawer = !drawer">
        <Icon name="trace-icon"/>调用追踪<span v-if="trace" class="tag">Prefix Cache {{ cacheRate(trace.usage) }}</span><Icon name="down"/>
      </button>
    </div>
  </header>
  <dialog ref="menu" class="evidence menu" @click.self="menu?.close()" :aria-label="panel === 'orders' ? '历史订单' : '我的偏好'">
    <section>
      <div class="row spread evidence-head">
        <h2>{{ panel === 'orders' ? '历史订单' : '我的偏好' }}</h2>
        <button autofocus aria-label="关闭" @click="menu?.close()"><Icon name="x"/></button>
      </div>
      <div v-if="error" class="notice danger">{{ error }}</div>
        <section v-if="panel === 'preferences'" class="preferences">
          
          <h3 class="row spread">{{ isZh ? '最近一次检索条件' : '当前会话' }}
            <button v-if="!isZh" class="link" :disabled="busy || !Object.keys(eligible).length" :title="Object.values(eligible).join(' · ')" @click="saveDefaults"><Icon name="star"/>存为长期记忆</button>
          </h3>
          <div class="row" v-if="isZh && lastSearchChips.length">
            <span v-for="chip in lastSearchChips" :key="chip" class="tag" :class="{ danger: chip.startsWith('排除') }">{{ chip }}</span>
          </div>
          <div class="row" v-else-if="tags.length || prefs?.revoked_history.length">
            <span v-for="[label, patch] in tags" :key="JSON.stringify(patch)" class="tag" :class="{ danger: patch.remove_excluded }">{{ label }}
              <button :disabled="busy" :aria-label="'移除' + label" @click="removeTag(patch)"><Icon name="x"/></button>
            </span>
            <s v-for="word in prefs?.revoked_history" class="tag">{{ word }}</s>
          </div>
          <p v-else>{{ isZh ? '当前采用开放式即时检索（预算可选），每次检索实际生效的条件会显示在这里。' : '对话中提到的品类、预算和偏好会显示在这里。' }}</p>
          <button v-if="edited" class="link" :disabled="busy" @click="menu?.close(); send('请按当前会话的新条件重新搜索')"><Icon name="search"/>按新条件重搜</button>
          <h3 class="row spread">长期记忆（跨会话）<button v-if="memories.length || revisions.length" class="link" :disabled="busy" @click="forget(undefined, true)">彻底清空</button></h3>
          <div v-if="memories.length">
            <div v-for="m in memories" :key="m.key" class="row spread">
              <span class="tag neutral">{{ describe(m) }}</span>
              <span>
                <button class="link" :disabled="busy" @click="forget(m.key)">撤销偏好</button>
                <button class="link" :disabled="busy" @click="forget(m.key, true)">彻底删除</button>
              </span>
            </div>
          </div>
          <p v-else>说「记住我平时穿 M 码」，下次购物时沿用。</p>
          <details :key="activeUser" class="memory-history" @toggle="toggleHistory">
            <summary>变更历史 / 冲突溯源</summary>
            <p v-if="!revisions.length">{{ busy ? '正在读取…' : '暂无变更记录' }}</p>
            <div v-for="r in revisions" :key="r.id">
              <div class="row spread">
                <strong>{{ labels[r.key] }} · {{ r.version > 1 ? 'v' + (r.version - 1) + ' → ' : '' }}v{{ r.version }}</strong>
                <span>{{ r.operation === 'set' ? '设置为 ' + r.value : '撤销' }}</span>
              </div>
              <p v-if="r.source_quote">「{{ r.source_quote }}」</p>
              <small>{{ r.created_at }} UTC · {{ r.source === 'manual' ? '手动操作' : '对话' }}</small>
              <button v-if="r.operation === 'retract' && revisions.find(v => v.key === r.key)?.id === r.id"
                class="link" :disabled="busy" @click="forget(r.key, true)">彻底删除此项历史</button>
            </div>
          </details>
        </section>
        <section v-else class="orders">
          <h2><Icon name="receipt"/>本会话已确认订单<span class="count">{{ session?.orders.length ?? 0 }}</span></h2>
          <p v-if="!session?.orders.length">暂无订单</p>
          <div v-for="order in session?.orders" :key="order.order_id" class="order">
            <strong>{{ order.item_count > 1 ? '合并订单' : '单品订单' }} · {{ order.quantity }} 件</strong>
            <small> · {{ order.order_id }}</small>
            <div v-for="item in order.items" :key="item.sku_id" class="receipt-line">
              <div>{{ item.title_zh || item.title }}
                <small>{{ item.color }} · {{ item.size }} × {{ item.quantity }}</small>
              </div>
              <b>{{ fmt(item.line_subtotal_cents) }}</b>
            </div>
            <div class="row spread">{{ couponRule(order.coupon_title, order.coupon_code, cur) }}
              <span v-if="order.discount_cents">− {{ fmt(order.discount_cents) }}</span>
            </div>
            <div class="row spread">实付总额<b class="price">{{ fmt(order.final_price_cents) }}</b></div>
          </div>
        </section>
    </section>
  </dialog>
  <ProductDrawer :asin="asin" :rate="isZh ? undefined : health?.usd_to_cny" :currency="cur" :busy="busy" :action-error="error"
    :listed="!!asin && listed.includes(asin)" :full="listed.length >= 8"
    @close="asin = null" @select-sku="selectSku" @add="toggleList"/>
  <main class="wrap">
    <template v-if="engineering">
      <TraceDrawer v-if="drawer" :trace="trace"/>
        <section class="panel drill">
          <h2><Icon name="flask"/>故障演练<span class="tag" :class="{ neutral: !pending }">{{ pending ? '可演练' : '等待报价' }}</span></h2>
          <label v-if="pending && pending.items.length > 1" class="row">演练商品
            <select v-model="drillSku" :disabled="busy">
              <option v-for="line in pending.items" :key="line.sku_id" :value="line.sku_id">
                {{ line.product.title_zh || line.product.title }} · {{ line.color }} {{ line.size }}
              </option>
            </select>
          </label>
          <p v-else>{{ pending ? 'SKU · ' + pending.quote.sku_id : '生成报价后，可模拟价格、库存或版本变化。' }}</p>
          <div class="drills">
            <button v-for="(label, mode) in drills" :key="mode" :disabled="busy || (!pending && !(diff && mode === 'restock'))" @click="drill(mode)">
              <Icon :name="mode"/>{{ label }}
            </button>
          </div>
          <div v-if="diff" class="notice warning" role="status">
            {{ diff.sku_id }} · {{ drills[diff.mode] }}
            <div>价格 {{ fmt(diff.before.price_cents) }} → {{ fmt(diff.after.price_cents) }}</div>
            库存 {{ diff.before.stock }} → {{ diff.after.stock }} · 版本 v{{ diff.before.version }} → v{{ diff.after.version }}
          </div>
        </section>
    </template>
    <div v-if="error" class="notice danger" role="alert">{{ error }} <button :disabled="busy" @click="hydrate()">重新加载</button></div>
    <div class="layout">
      <section class="panel chat" aria-label="购物对话">
        <div ref="timeline" class="timeline">
          <div v-if="!messages.length" class="welcome">
            <svg class="art" viewBox="0 0 220 116" aria-hidden="true"><use href="#welcome-art"/></svg>
            <h1>今天想挑点什么？</h1>
            <p>说说你想买的东西，或从下面选一个例子。</p>
            <div class="starters">
              <button v-for="[icon, text] in starters" :key="icon" :disabled="busy || !session" @click="send(text)">
                <i><Icon :name="icon"/></i><span>{{ text }}</span><Icon name="arrow"/>
              </button>
            </div>
          </div>
          <article v-for="(m, i) in messages" :key="i" :class="m.role">
            <div v-if="m.role === 'assistant'" class="row byline"><Icon name="bag"/>寻架
              <span v-for="skill in m.skills" :key="skill" class="tag skill"><Icon name="sparkles"/>已加载技能 · {{ skill === 'planning-goals' ? '组合规划' : '选购研究' }}</span>
            </div>
            <div v-if="m.content" class="bubble">{{ m.content }}</div>
            <small v-if="m.stopped">已停止接收</small>
            <div v-if="m.error" class="notice danger" role="alert">{{ m.error }}</div>
            <span v-if="m.update" class="tag synced">{{ m.update }}</span>
            <div v-for="fact in m.saved?.filter(f => memories.some(v => v.key === f.key && v.value === f.value))" :key="fact.key" class="row saved">
              <Icon name="bookmark"/>已记住：{{ describe(fact) }}<button class="link" :disabled="busy" @click="forget(fact.key)">撤销</button>
            </div>
            <section v-if="i === messages.length - 1 && m.askAttribute" class="clarify-card" aria-label="补充确认">
              <div class="clarify-head"><Icon name="sliders"/><span>待你确认 · {{ askLabel(m.askAttribute) }}</span></div>
              <div v-if="m.suggestions?.length" class="row clarify-options">
                <button v-for="tip in m.suggestions" :key="tip" type="button" :disabled="busy" @click="send(tip)">
                  {{ tip }}<Icon name="arrow"/>
                </button>
              </div>
              <div class="clarify-custom">
                <input v-model="clarifyDraft" type="text" maxlength="200" :disabled="busy"
                  :placeholder="isZh ? '或者自己填写（如：预算 220 元、不要真皮…）' : 'Or type your own preference…'"
                  @keydown.enter.exact="!$event.isComposing && ($event.preventDefault(), submitClarify())"/>
                <button type="button" class="primary" :disabled="busy || !clarifyDraft.trim()" @click="submitClarify">确认</button>
              </div>
            </section>
            <div v-else-if="i === messages.length - 1 && m.suggestions?.length" class="row suggestions">
              <button v-for="tip in m.suggestions" :key="tip" :disabled="busy" @click="send(tip)">{{ tip }}<Icon name="arrow"/></button>
            </div>
          </article>
          <span v-if="status" class="tag status" role="status">{{ status }}</span>
        </div>
        <button v-if="pending" class="pending" @click="setTab('shortlist')">
          <Icon name="receipt"/>有一份待确认报价 · {{ fmt(pending.quote.final_price_cents) }}<Icon name="arrow"/>
        </button>
        <form @submit.prevent="send(draft)">
          <textarea v-model="draft" rows="2" maxlength="2000" aria-label="购物需求" placeholder="输入购物需求，或继续追问…"
            @keydown.enter.exact="!$event.isComposing && ($event.preventDefault(), send(draft))"></textarea>
          <div class="row spread"><small>Enter 发送 · Shift + Enter 换行</small>
            <button v-if="activeController" type="button" @click="stop"><Icon name="stop"/>停止接收</button>
            <button v-else class="primary" :disabled="busy || !draft.trim() || !session"><Icon name="send"/>发送</button></div>
        </form>
      </section>
      <ShoppingStage v-if="session" :key="session.session_id" :session="session" :card="card" :diff="diff"
        :rate="isZh ? undefined : health?.usd_to_cny" :currency="cur" :engineering="engineering" :busy="busy"
        @inspect="asin = $event" @list="toggleList" @replace="replace" @tab="setTab"
        @submitting="submitting = $event" @closed="closeQuote" @send="send" @generate="generate" @substitute="substitute"/>
      <section v-else class="panel empty">{{ loading ? '正在恢复会话…' : '暂时无法读取会话' }}</section>
    </div>
  </main>
</template>
