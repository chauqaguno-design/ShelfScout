<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import { confirmCheckout, newId, usd } from '../api'
import type { ConfirmOrderResult, CouponInfo, ProductRecord, QuoteCardData } from '../types'

const props = defineProps<{ card: QuoteCardData; rate?: number; disabled: boolean; current: boolean; engineering: boolean; coupons: CouponInfo[] }>()
const emit = defineEmits<{
  confirmed: []
  pickSubstitute: [product: ProductRecord]
  requote: [card: QuoteCardData]
  inspectProduct: [asin: string]
  submitting: [busy: boolean]
  closed: [committed: boolean]
}>()
// The parent keys this component by quote_id. Keep the key across page reloads too.
const { quote, product, sku } = props.card
const couponLabel = computed(() => {
  const c = props.coupons.find(item => item.coupon_code === quote.coupon_code)
  if (!c) return quote.coupon_code || '未使用'
  return '满 $' + c.min_spend_cents / 100 + ' 减 $' + c.discount_cents / 100 + '（' + c.coupon_code + '）'
})
const storageKey = 'shelfscout_quote_' + quote.quote_id
const idempotencyKey = sessionStorage.getItem(storageKey) || newId()
sessionStorage.setItem(storageKey, idempotencyKey)
const busy = ref(false)
const cardElement = ref<HTMLElement>()
const retry = ref('')
const result = ref<ConfirmOrderResult>()
const currentSku = computed(() => result.value?.current_sku)
const asin = computed(() => sku?.parent_asin || product?.parent_asin || currentSku.value?.parent_asin)
const expiry = new Date(quote.expires_at)
const expired = ref(false)
const locked = computed(() => props.disabled || busy.value)
const reasons: Record<string, string> = {
  PRICE_CHANGED: '价格已变更', OUT_OF_STOCK: '库存不足', VERSION_CONFLICT: '商品规格已更新',
  QUOTE_EXPIRED: '报价已过期', QUOTE_NOT_PENDING: '报价已失效', COUPON_EXHAUSTED: '优惠券已用完',
  QUOTE_NOT_FOUND: '未找到报价', IDEMPOTENCY_CONFLICT: '订单信息不一致',
}
let timer: number
onMounted(() => {
  timer = window.setTimeout(() => {
    expired.value = true
    if (props.current && !retry.value && !busy.value && !result.value) emit('closed', false)
  }, expiry.getTime() - Date.now())
})
onUnmounted(() => clearTimeout(timer))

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
    else emit('closed', false)
  } catch {
    retry.value = '暂未收到订单回执，请保留此报价重试。'
  } finally {
    busy.value = false
    emit('submitting', false)
    await nextTick()
    cardElement.value?.querySelector('.notice')?.scrollIntoView({ block: 'nearest' })
    cardElement.value?.querySelector('.products')?.scrollIntoView({ block: 'nearest' })
  }
}
</script>

<template>
  <section ref="cardElement" class="quote">
    <div class="row spread">
      <h3>{{ current ? '待确认报价' : '报价单' }}</h3>
      <span class="tag">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 4 6v5q0 6 8 10 8-4 8-10V6Z M8.5 12l2.5 2.5 4.5-5"/></svg>
        本地模拟交易 · 需本人确认
      </span>
    </div>
    <strong>{{ product?.title_zh || product?.title || quote.sku_id }}</strong>
    <small><template v-if="engineering">SKU {{ quote.sku_id }} · </template>{{ sku?.color }} / {{ sku?.size }} · 库存 {{ sku?.stock ?? '未知' }}</small>
    <div class="breakdown">
      <div>原价 · {{ usd(quote.unit_price_cents) }} × {{ quote.quantity }}<b>{{ usd(quote.subtotal_cents) }}</b></div>
      <div>优惠券 {{ couponLabel }}<b>− {{ usd(quote.discount_cents) }}</b></div>
      <div>实付<b class="price">{{ usd(quote.final_price_cents) }}
        <small v-if="rate">≈ ¥{{ (quote.final_price_cents * rate / 100).toFixed(2) }}</small></b></div>
    </div>
    <small>报价有效至 {{ expiry.toLocaleString('zh-CN', { hour12: false }) }}</small>
    <div v-if="result?.ok && result.order" class="notice" role="status">
      <strong>下单成功 · {{ usd(result.order.final_price_cents) }}</strong>
      <span v-if="result.idempotent_replay" class="tag">已恢复原订单，未重复下单</span>
      <div>订单号 {{ result.order.order_id }}</div>
    </div>
    <template v-else-if="result?.error_code">
      <div role="alert" class="notice danger">
        已拦截 · {{ reasons[result.error_code] || '请重新报价' }}<span v-if="engineering">（{{ result.error_code }}）</span>
        <div v-if="currentSku" class="row drift">
          <span v-if="currentSku.price_cents !== quote.unit_price_cents">
            原报价 {{ usd(quote.unit_price_cents) }} → 当前价 {{ usd(currentSku.price_cents) }}
            （{{ currentSku.price_cents > quote.unit_price_cents ? '+' : '−' }}{{ usd(Math.abs(currentSku.price_cents - quote.unit_price_cents)) }}）
          </span>
          <span v-if="currentSku.stock < quote.quantity">当前库存 {{ currentSku.stock }} 件</span>
          <span v-if="engineering && currentSku.version !== quote.sku_version">版本 v{{ quote.sku_version }} → v{{ currentSku.version }}</span>
        </div>
      </div>
      <button v-if="['PRICE_CHANGED', 'VERSION_CONFLICT', 'QUOTE_EXPIRED'].includes(result.error_code)" class="primary"
        :disabled="locked" @click="emit('requote', card)">按最新价格重新询价</button>
      <button v-else-if="result.error_code === 'OUT_OF_STOCK' && asin" @click="emit('inspectProduct', asin)">
        <Icon name="eye"/>查看其他规格
      </button>
      <div v-if="result.substitutes.length" class="products">
        <article v-for="p in result.substitutes" :key="p.parent_asin" class="product">
          <button class="title-link" @click="emit('inspectProduct', p.parent_asin)">{{ p.title_zh || p.title }}</button>
          <small>{{ p.store }} · 评分 {{ p.average_rating ?? '暂无' }} · {{ p.parent_asin }}</small>
          <b class="price">{{ p.price_usd == null ? '暂无标价' : '$' + p.price_usd.toFixed(2) }}
            <small v-if="p.price_cny != null">≈ ¥{{ p.price_cny.toFixed(2) }}</small></b>
          <button :disabled="locked" @click="emit('pickSubstitute', p)">改选此平替报价</button>
        </article>
      </div>
    </template>
    <div v-else-if="retry" role="alert" class="notice warning">
      {{ retry }}
      <button :disabled="locked" @click="submit()">安全重试</button>
    </div>
    <div v-else-if="expired || !current" class="row">报价已失效
      <button :disabled="locked" @click="emit('requote', card)">重新询价</button>
    </div>
    <div v-else class="row">
      <button class="primary" :disabled="locked" @click="submit()">{{ busy ? '正在提交…' : '确认下单' }}</button>
      <button v-if="engineering" :disabled="locked" @click="submit(true)" title="演练会实际提交本地订单">演练：模拟提交后超时 (504)</button>
      <small v-if="engineering">超时演练也会提交本地订单并扣库存。</small>
    </div>
  </section>
</template>
