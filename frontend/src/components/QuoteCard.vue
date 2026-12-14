<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { confirmCheckout, couponRule, money, nativePrice, newId } from '../api'
import type { ConfirmOrderResult, ProductRecord, QuoteCardData } from '../types'

const props = defineProps<{ card: QuoteCardData; rate?: number; currency?: 'USD' | 'CNY'; disabled: boolean; current: boolean; engineering: boolean }>()
const cur = computed<'USD' | 'CNY'>(() => props.currency ?? 'USD')
const isCny = computed(() => cur.value === 'CNY')
const sym = computed(() => isCny.value ? '¥' : '$')
const fmt = (cents: number) => money(cents, cur.value)
const emit = defineEmits<{
  confirmed: []
  pickSubstitute: [sku: string, product: ProductRecord]
  requote: []
  inspectProduct: [asin: string]
  submitting: [busy: boolean]
  closed: [committed: boolean]
  drift: [asin: string]
}>()
// The parent keys this component by quote_id. Keep the key across page reloads too.
const { quote, product, sku, items } = props.card
const multiple = items.length > 1
const simulate = ref(false)
const couponLabel = computed(() => couponRule(props.card.coupon_title, quote.coupon_code, cur.value))
const storageKey = 'shelfscout_quote_' + quote.quote_id
const idempotencyKey = sessionStorage.getItem(storageKey) || newId()
sessionStorage.setItem(storageKey, idempotencyKey)
const busy = ref(false)
const cardElement = ref<HTMLElement>()
const retry = ref('')
const result = ref<ConfirmOrderResult>()
const currentSku = computed(() => result.value?.current_sku)
const affected = computed(() => items.find(i => i.sku_id === result.value?.drifted_sku_id))
const asin = computed(() => sku?.parent_asin || product?.parent_asin || currentSku.value?.parent_asin)
const expiry = new Date(quote.expires_at)
const secondsLeft = () => Math.max(0, Math.ceil((expiry.getTime() - Date.now()) / 1000))
const seconds = ref(secondsLeft())
const expired = computed(() => seconds.value === 0)
const countdown = computed(() => Math.floor(seconds.value / 60) + '分' + String(seconds.value % 60).padStart(2, '0') + '秒')
const locked = computed(() => props.disabled || busy.value)
const reasons: Record<string, string> = {
  PRICE_CHANGED: '价格已变更', OUT_OF_STOCK: '库存不足', VERSION_CONFLICT: '商品规格已更新',
  QUOTE_EXPIRED: '报价已过期', QUOTE_NOT_PENDING: '报价已失效', COUPON_EXHAUSTED: '优惠券已用完',
  QUOTE_NOT_FOUND: '未找到报价', IDEMPOTENCY_CONFLICT: '订单信息不一致',
}
let timer: number
onMounted(() => {
  timer = window.setInterval(() => {
    seconds.value = secondsLeft()
    if (!expired.value) return
    clearInterval(timer)
    if (props.current && !retry.value && !busy.value && !result.value) emit('closed', false)
  }, 1000)
})
onUnmounted(() => clearInterval(timer))

async function submit(simulate = false) {
  if (locked.value || result.value || (!retry.value && (!props.current || expired.value))) return
  busy.value = true
  emit('submitting', true)
  try {
    const response = await confirmCheckout({
      session_id: quote.session_id, quote_id: quote.quote_id, idempotency_key: idempotencyKey,
      simulate_timeout_after_commit: simulate,
    })
    if ('retryable' in response) {
      retry.value = '订单已提交，暂未收到回执。可安全重试，不会重复下单。'
      emit('closed', true)
      return
    }
    retry.value = ''
    result.value = response
    if (response.ok) emit('confirmed')
    else {
      if (response.drifted_parent_asin) emit('drift', response.drifted_parent_asin)
      emit('closed', false)
    }
  } catch {
    retry.value = '暂未收到订单回执，请保留此报价重试。'
  } finally {
    busy.value = false
    emit('submitting', false)
    await nextTick()
    cardElement.value?.querySelector('.notice')?.scrollIntoView({ block: 'nearest' })
  }
}
</script>

<template>
  <section ref="cardElement" class="quote">
    <div class="row spread">
      <h3>{{ current ? '待确认' : '' }}{{ multiple ? '合并报价' : '单品报价' }} · {{ quote.quantity }} 件</h3>
      <span class="tag">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 4 6v5q0 6 8 10 8-4 8-10V6Z M8.5 12l2.5 2.5 4.5-5"/></svg>
        本地模拟交易 · 需本人确认
      </span>
    </div>
    <table v-if="multiple" class="quote-lines">
      <thead><tr><th>商品与规格</th><th>单价 × 数量</th><th>小计</th></tr></thead>
      <tbody>
        <tr v-for="line in items" :key="line.sku_id" :class="{ danger: affected?.sku_id === line.sku_id }">
          <td>
            <button class="title-link" @click="emit('inspectProduct', line.parent_asin)">
              {{ line.product.title_zh || line.product.title }}
            </button>
            <small>{{ line.color }} · {{ line.size }}<template v-if="engineering"> · {{ line.sku_id }}</template></small>
          </td>
          <td>{{ fmt(line.unit_price_cents) }} × {{ line.quantity }}</td>
          <td><b>{{ fmt(line.line_subtotal_cents) }}</b></td>
        </tr>
      </tbody>
    </table>
    <template v-else>
      <strong>{{ product?.title_zh || product?.title || quote.sku_id }}</strong>
      <small><template v-if="engineering">SKU {{ quote.sku_id }} · </template>{{ sku?.color }} / {{ sku?.size }} · 库存 {{ sku?.stock ?? '未知' }}</small>
    </template>
    <div class="breakdown">
      <div>商品小计 <span v-if="!multiple">{{ fmt(items[0].unit_price_cents) }} × {{ quote.quantity }}</span><b>{{ fmt(quote.subtotal_cents) }}</b></div>
      <div>{{ couponLabel }}<b>− {{ fmt(quote.discount_cents) }}</b></div>
      <div>实付<b class="price">{{ fmt(quote.final_price_cents) }}
        <small v-if="rate && !isCny">≈ ¥{{ (quote.final_price_cents * rate / 100).toFixed(2) }}</small></b></div>
    </div>
    <div v-if="current && !expired && !retry" class="row spread">
      <small>报价有效至 {{ expiry.toLocaleTimeString('zh-CN', { hour12: false }) }}</small>
      <b class="tag" :class="{ warning: seconds <= 30 }">剩余 {{ countdown }}</b>
    </div>
    <div v-if="result?.ok && result.order" class="notice" role="status">
      <strong>下单成功 · {{ fmt(result.order.final_price_cents) }}</strong>
      <span v-if="result.idempotent_replay" class="tag">已恢复原订单，未重复下单</span>
      <div>订单号 {{ result.order.order_id }}</div>
    </div>
    <template v-else-if="result?.error_code">
      <div role="alert" class="notice danger">
        已拦截 · {{ reasons[result.error_code] || '请重新报价' }}<span v-if="engineering">（{{ result.error_code }}）</span>
        <template v-if="currentSku && affected">
          <div><strong>{{ affected.product.title_zh || affected.product.title }} · {{ affected.color }} {{ affected.size }}</strong></div>
          <div class="row drift">
            <span v-if="currentSku.price_cents !== affected.unit_price_cents">
              原报价 {{ fmt(affected.unit_price_cents) }} → 当前价 {{ fmt(currentSku.price_cents) }}
              （{{ currentSku.price_cents > affected.unit_price_cents ? '+' : '−' }}{{ fmt(Math.abs(currentSku.price_cents - affected.unit_price_cents)) }}）
            </span>
            <span v-if="currentSku.stock < affected.quantity">
              {{ currentSku.stock === 0 ? '已售罄' : '库存不足' }} · 需 {{ affected.quantity }} 件，库存
              <template v-if="affected.sku.stock !== currentSku.stock">{{ affected.sku.stock }} → </template>{{ currentSku.stock }} 件
            </span>
            <span v-if="currentSku.version !== affected.sku_version">版本 v{{ affected.sku_version }} → v{{ currentSku.version }}</span>
          </div>
          <div v-if="multiple">整单已原子拦截，其余商品库存与优惠券均未扣减。</div>
        </template>
        <div v-if="multiple && result.error_code === 'COUPON_EXHAUSTED'">整单已回滚，所有商品库存均未扣减。</div>
      </div>
      <button v-if="affected || ['QUOTE_EXPIRED', 'COUPON_EXHAUSTED'].includes(result.error_code)" class="primary"
        :disabled="locked" @click="emit('requote')">{{ multiple ? '按最新价格重新生成合并报价' : '按最新价格重新询价' }}</button>
      <small v-if="multiple && result.error_code === 'OUT_OF_STOCK'">原规格补货后可重新报价，也可在清单中改选规格或选择下方平替。</small>
      <button v-if="!multiple && result.error_code === 'OUT_OF_STOCK' && asin" @click="emit('inspectProduct', asin)">
        <Icon name="eye"/>查看其他规格
      </button>
      <div v-if="result.substitutes.length" class="products">
        <article v-for="p in result.substitutes" :key="p.parent_asin" class="product">
          <button class="title-link" @click="emit('inspectProduct', p.parent_asin)">{{ p.title_zh || p.title }}</button>
          <small>{{ p.store }}<template v-if="!isCny"> · 评分 {{ p.average_rating ?? '暂无' }}</template> · {{ p.parent_asin }}</small>
          <b class="price">{{ nativePrice(p) == null ? '暂无标价' : sym + nativePrice(p)!.toFixed(2) }}
            <small v-if="!isCny && p.price_cny != null">≈ ¥{{ p.price_cny.toFixed(2) }}</small></b>
          <button v-if="affected" :disabled="locked" @click="emit('pickSubstitute', affected.sku_id, p)">改选该件平替并重算</button>
        </article>
      </div>
    </template>
    <div v-else-if="retry" role="alert" class="notice warning">
      {{ retry }}
      <button :disabled="locked" @click="submit()">安全重试</button>
    </div>
    <div v-else-if="expired || !current" class="row">报价已失效
      <button :disabled="locked" @click="emit('requote')">重新询价</button>
    </div>
    <div v-else class="row">
      <button class="primary" :disabled="locked" @click="submit(engineering && simulate)">{{ busy ? '正在提交…' : '确认并模拟下单' }}</button>
      <label v-if="engineering" class="row">
        <input v-model="simulate" type="checkbox" :disabled="locked">模拟提交后超时（504）
      </label>
      <small v-if="engineering && simulate">超时演练也会提交本地订单并扣库存。</small>
    </div>
  </section>
</template>
