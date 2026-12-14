<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { couponRule, getProductDetail, money, nativePrice } from '../api'
import type { CompareItem, DriftResult, ProductRecord, QuoteCardData, Replacement, Selection, Session, SkuQuantity, Tab } from '../types'
import ProductCard from './ProductCard.vue'
import QuoteCard from './QuoteCard.vue'

const props = defineProps<{
  session: Session; busy: boolean; engineering: boolean; rate?: number; currency?: 'USD' | 'CNY'; card?: QuoteCardData; diff?: DriftResult
}>()
const cur = computed<'USD' | 'CNY'>(() => props.currency ?? 'USD')
const isCny = computed(() => cur.value === 'CNY')
const sym = computed(() => isCny.value ? '¥' : '$')
const fmt = (cents: number) => money(cents, cur.value)
const emit = defineEmits<{
  inspect: [asin: string]; list: [asin: string]; replace: [change: Replacement]; tab: [tab: Tab]
  send: [message: string]; submitting: [value: boolean]; closed: [committed: boolean]
  generate: [items: SkuQuantity[]]
  substitute: [sku: string, product: ProductRecord]
}>()
const stage = computed(() => props.session.stage)
const tab = computed(() => stage.value.active_tab)
const report = computed(() => stage.value.compare_report)
const bundle = computed(() => stage.value.bundle_estimate)
const selections = ref<Record<string, Selection>>({})
const failures = ref(new Set<string>())
const loading = new Set<string>()
const pricedList = computed(() => stage.value.shortlist.filter(p => nativePrice(p) != null))

async function loadSkus(asin: string) {
  if (loading.has(asin)) return
  loading.add(asin)
  failures.value.delete(asin)
  try {
    const { skus } = await getProductDetail(asin, false)
    const old = selections.value[asin] ?? props.session.pending_quote?.items.find(i => i.parent_asin === asin)
    const sku = skus.find(s => s.sku_id === old?.sku_id) ?? skus.find(s => s.stock) ?? skus[0]
    selections.value[asin] = { skus, sku_id: sku.sku_id, quantity: old?.quantity ?? 1 }
  } catch {
    failures.value.add(asin)
  } finally {
    loading.delete(asin)
  }
}
watch([tab, pricedList], () => {
  if (tab.value === 'shortlist') {
    for (const p of pricedList.value) if (!selections.value[p.parent_asin]) loadSkus(p.parent_asin)
  }
}, { immediate: true })
watch(() => props.diff, diff => {
  if (!diff) return
  const sku = selections.value[diff.after.parent_asin]?.skus.find(s => s.sku_id === diff.sku_id)
  if (sku) Object.assign(sku, diff.after)
})
watch(() => props.session.orders[0]?.order_id, () => {
  for (const line of props.session.orders[0]?.items ?? []) {
    if (selections.value[line.parent_asin]) loadSkus(line.parent_asin)
  }
})
watch(() => props.card, card => {
  for (const line of card?.items ?? []) {
    const pick = selections.value[line.parent_asin]
    if (pick) {
      pick.sku_id = line.sku_id
      pick.quantity = line.quantity
      const sku = pick.skus.find(s => s.sku_id === line.sku_id)
      if (sku) Object.assign(sku, line.sku)
    }
  }
})
const lines = computed(() => pricedList.value.map(p => {
  const pick = selections.value[p.parent_asin]
  const sku = pick?.skus.find(s => s.sku_id === pick.sku_id)
  const quantity = pick?.quantity ?? 1
  return { sku_id: pick?.sku_id ?? '', quantity, valid: !!sku && sku.stock >= quantity && !failures.value.has(p.parent_asin),
    cents: (sku?.price_cents ?? Math.round(nativePrice(p)! * 100)) * quantity }
}))
const count = computed(() => lines.value.reduce((sum, i) => sum + i.quantity, 0))
const ready = computed(() => count.value > 0 && lines.value.every(i => i.valid))
// Recalculate locally as quantities or simulated prices change. The server rechecks the quote.
const bill = computed(() => {
  const summary = stage.value.shortlist_summary
  if (lines.value.every((i, n) => i.quantity === 1 && i.cents === Math.round(nativePrice(pricedList.value[n])! * 100)))
    return summary
  const prices = lines.value.map(i => i.cents).sort((a, b) => b - a)
  const subtotal = prices.reduce((sum, n) => sum + n, 0)
  const coupons = props.session.active_coupons.map(c => ({ ...c })).sort((a, b) => b.discount_cents - a.discount_cents)
  const best = coupons.find(c => c.min_spend_cents <= subtotal)
  const discount = Math.min(best?.discount_cents ?? 0, subtotal)
  const higher = props.session.active_coupons.find(c => c.min_spend_cents > subtotal && c.discount_cents > discount)
  let savings = 0
  for (const price of prices) {
    const c = coupons.find(c => c.remaining_uses && price >= c.min_spend_cents)
    if (c) { c.remaining_uses--; savings += Math.min(price, c.discount_cents) }
  }
  return { ...summary, subtotal_cents: subtotal, split_discount_cents: savings, split_final_cents: subtotal - savings,
    bundle_discount_cents: discount, bundle_final_cents: subtotal - discount,
    bundle_coupon_code: best?.coupon_code ?? null, bundle_coupon_title: best?.title ?? null,
    next_coupon_title: higher?.title ?? null, next_coupon_code: higher?.coupon_code ?? null,
    gap_cents: higher ? higher.min_spend_cents - subtotal : 0 }
})
const extra = computed(() => bill.value.bundle_discount_cents - bill.value.split_discount_cents)
function generate(items: SkuQuantity[]) {
  emit('generate', items.map(({ sku_id, quantity }) => ({ sku_id, quantity })))
}
const listed = computed(() => stage.value.shortlist.map(p => p.parent_asin))
const exclude = computed(() => [...new Set([...listed.value, ...stage.value.products.map(p => p.parent_asin)])])
const priced = ref(false), sort = ref('default'), selected = ref<string[]>([])
const pane = ref<HTMLElement>()
watch([tab, () => stage.value.products, () => props.card], () => { pane.value?.scrollTo(0, 0) })
watch(() => stage.value.products, () => { selected.value = [] })
const visible = computed(() => {
  if (tab.value === 'shortlist') return stage.value.shortlist
  const items = stage.value.products.filter(p => !priced.value || nativePrice(p) != null)
  if (sort.value === 'rating') items.sort((a, b) => (b.average_rating ?? -1) - (a.average_rating ?? -1))
  if (sort.value === 'price') items.sort((a, b) => (nativePrice(a) ?? Infinity) - (nativePrice(b) ?? Infinity))
  return items
})
function toggle(id: string) {
  const ids = selected.value
  if (ids.includes(id)) ids.splice(ids.indexOf(id), 1)
  else if (ids.length < 4) ids.push(id)
}
const attributes = computed(() => new Set(report.value?.items.flatMap(item => Object.keys(item.attributes))))
const price = (p: CompareItem) => parseFloat(p.price_display.replace(/^[$¥￥]/, ''))
const rating = (p: CompareItem) => parseFloat(p.rating_display)
const lowest = computed(() => Math.min(...(report.value?.items.map(price).filter(Number.isFinite) ?? [])))
const highest = computed(() => Math.max(...(report.value?.items.map(rating).filter(Number.isFinite) ?? [])))
const steps = [
  ['sliders', '说出预算、品类或避坑要求'],
  ['eye', '查看中文依据、评分与风险提示'],
  ['compare', '一键换款、横向对比并锁定报价'],
]
</script>

<template>
  <section class="panel stage" aria-label="购物舞台">
    <nav aria-label="购物视图">
      <button :aria-pressed="tab === 'results'" @click="emit('tab', 'results')">推荐结果（{{ stage.products.length }}）</button>
      <button :aria-pressed="tab === 'compare'" @click="emit('tab', 'compare')">横向对比</button>
      <button :aria-pressed="tab === 'shortlist'" @click="emit('tab', 'shortlist')">选购清单（{{ listed.length }}）<i v-if="session.pending_quote" aria-label="有待确认报价"/></button>
    </nav>
    <div ref="pane" class="stage-body">
      <template v-if="tab === 'results'">
        <div v-if="!stage.products.length" class="guide">
          <div>
            <h2>从需求到报价，只需三步</h2>
            <ol>
              <li v-for="([icon, label], index) in steps" :key="icon">
                <b>0{{ index + 1 }}</b><i><Icon :name="icon"/></i>{{ label }}
              </li>
            </ol>
          </div>
          <div>
            <h2><Icon name="ticket"/>可用优惠券</h2>
            <div class="tickets">
              <div v-for="c in session.active_coupons" :key="c.coupon_code" class="coupon">
                <b>满 {{ sym }}{{ c.min_spend_cents / 100 }} 减 {{ sym }}{{ c.discount_cents / 100 }}</b>
                <small>码 {{ c.coupon_code }}</small>
              </div>
            </div>
            <p v-if="!session.active_coupons.length">暂无可用优惠券</p>
            <small>{{ isCny ? '每笔订单限用一张。商品来自阿里 eMCR 开源淘宝目录，规格、库存与交易均为本地模拟。' : '每笔订单限用一张。商品来自 Amazon 历史目录，规格、库存与交易均为本地模拟。' }}</small>
          </div>
        </div>
        <div v-else class="row spread filters">
          <label class="row"><input v-model="priced" type="checkbox">仅看有标价</label>
          <select v-model="sort" aria-label="推荐排序">
            <option value="default">综合推荐</option><option v-if="!isCny" value="rating">评分从高到低</option><option value="price">价格从低到高</option>
          </select>
          <div v-if="selected.length" class="row selection">
            已选 {{ selected.length }} / 4
            <button class="primary" :disabled="busy || selected.length < 2" @click="emit('send', '请横向对比 ' + selected.join('、') + (isCny ? ' 的价格、品牌和规格材质' : ' 的价格、材质和评分'))">开始对比</button>
            <button @click="selected = []">清空</button>
          </div>
        </div>
        <p v-if="stage.products.length && !visible.length" class="empty">暂无有标价的商品，可取消筛选查看全部。</p>
      </template>
      <template v-if="tab === 'compare'">
        <section v-if="report" class="report">
          <strong>{{ report.summary }}</strong>
          <div><table>
            <thead><tr><th>横向对比</th><th v-for="p in report.items" :key="p.parent_asin">
              <button class="title-link" @click="emit('inspect', p.parent_asin)">{{ p.title }}<Icon name="eye"/></button>
            </th></tr></thead>
            <tbody>
              <tr><th>价格</th><td v-for="p in report.items" :key="p.parent_asin" :class="{ best: price(p) === lowest }">
                {{ p.price_display }}<small v-if="price(p) === lowest">最低价</small>
              </td></tr>
              <tr v-if="!isCny"><th>评分</th><td v-for="p in report.items" :key="p.parent_asin" :class="{ best: rating(p) === highest }">
                {{ p.rating_display }}<small v-if="rating(p) === highest">最高评分</small>
              </td></tr>
              <tr v-for="key in attributes" :key="key"><th>{{ key }}</th><td v-for="p in report.items" :key="p.parent_asin">{{ p.attributes[key] || '未标注' }}</td></tr>
              <tr><th>优点</th><td v-for="p in report.items" :key="p.parent_asin">{{ p.pros.join('、') || '—' }}</td></tr>
              <tr><th>不足</th><td v-for="p in report.items" :key="p.parent_asin">{{ p.cons.join('、') || '—' }}</td></tr>
            </tbody>
          </table></div>
          {{ report.recommendation }}<small>{{ report.missing_fields_note }}</small>
        </section>
        <div v-else class="empty"><Icon name="compare"/><h3>先挑几件感兴趣的商品</h3>
          <p>在推荐结果中选择 2–4 件商品，就能对比价格、评分和材质。</p>
          <button @click="emit('tab', 'results')">查看推荐</button>
        </div>
      </template>
      <!-- Retain the local receipt or retry key while switching tabs. -->
      <div v-show="tab === 'shortlist'">
        <QuoteCard v-if="card" :key="card.quote.quote_id" :card="card" :rate="rate" :currency="cur" :disabled="busy"
          :engineering="engineering"
          :current="session.pending_quote?.quote.quote_id === card.quote.quote_id"
          @drift="loadSkus" @requote="generate(card.items)" @inspect-product="emit('inspect', $event)"
          @submitting="emit('submitting', $event)" @confirmed="emit('closed', true)" @closed="emit('closed', $event)"
          @pick-substitute="(sku, p) => emit('substitute', sku, p)"/>
        <div class="row spread list-head"><h3>我的清单 · {{ listed.length }} / 8</h3>
          <button class="link" @click="emit('tab', 'results')"><Icon name="plus"/>从推荐中添加</button>
        </div>
        <p v-if="!listed.length">点商品上的「加入清单」，就能在这里挑规格、看优惠。</p>
      </div>
      <div v-if="tab !== 'compare' && visible.length" class="products">
        <ProductCard v-for="p in visible" :key="p.parent_asin" :product="p" :session-id="session.session_id"
          :busy="busy" :shortlist="tab === 'shortlist'" :listed="listed.includes(p.parent_asin)" :full="listed.length >= 8"
          :selected="selected.includes(p.parent_asin)" :limit="selected.length >= 4" :exclude="exclude"
          :selection="selections[p.parent_asin]" :load-failed="failures.has(p.parent_asin)"
          @choose="selections[p.parent_asin] = $event" @reload="loadSkus(p.parent_asin)"
          @inspect="emit('inspect', p.parent_asin)" @toggle="toggle(p.parent_asin)"
          @list="emit('list', p.parent_asin)" @replace="emit('replace', $event)"/>
      </div>
      <section v-if="tab === 'shortlist' && (listed.length || bundle)" class="bill">
        <h3>清单试算与合并报价</h3>
        <small v-if="bill.missing_price_count">{{ bill.missing_price_count }} 件暂无标价，不参与试算和报价。</small>
        <div class="breakdown">
          <div>商品小计<b>{{ fmt(bill.subtotal_cents) }}</b></div>
          <div>合并下单最优优惠<b>{{ couponRule(bill.bundle_coupon_title, bill.bundle_coupon_code, cur) }}</b></div>
          <div>合并预计实付<b class="price">{{ fmt(bill.bundle_final_cents) }}
            <small v-if="rate && !isCny">≈ ¥{{ (bill.bundle_final_cents * rate / 100).toFixed(2) }}</small></b></div>
        </div>
        <div class="row spread">
          <p v-if="bill.gap_cents">再凑 {{ fmt(bill.gap_cents) }} 可享 {{ couponRule(bill.next_coupon_title, bill.next_coupon_code, cur) }}</p>
          <span v-if="lines.length > 1" class="tag">{{ extra > 0 ? '比拆单多省 ' + fmt(extra) :
            extra < 0 ? '拆单预计多省 ' + fmt(-extra) : '与拆单优惠相同' }}</span>
        </div>
        <button class="primary" :disabled="busy || !ready" @click="generate(lines)">生成合并报价（{{ count }} 件）</button>
        <small>每单限用一张券。报价不预扣库存或券，确认时统一复核。</small>
        <details v-if="bundle">
          <summary>上次组合试算 · 仅作满减参考</summary>
          <button v-for="item in bundle.items" :key="item.parent_asin" class="bundle-item" @click="emit('inspect', item.parent_asin)">
            <span>{{ item.title_zh || item.title }}</span><b>{{ fmt(item.price_cents) }}</b>
          </button>
          <small v-if="bundle.missing_price_asins.length">缺价未计入 · {{ bundle.missing_price_asins.join('、') }}</small>
          <p>组合小计 {{ fmt(bundle.subtotal_cents) }} · 满减 {{ fmt(bundle.discount_cents) }} · 参考合计 {{ fmt(bundle.final_price_cents) }}</p>
          <p v-if="bundle.budget_usd != null">预算 {{ sym }}{{ bundle.budget_usd }} · {{ bundle.within_budget ? '已计价部分在预算内' : '超出预算' }}</p>
        </details>
      </section>
    </div>
  </section>
</template>
