<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { nativePrice, swap } from '../api'
import type { Candidate, ProductRecord, Replacement, Selection, SwapGoal, SwapRequest } from '../types'

const props = defineProps<{
  product: ProductRecord; sessionId: string; busy: boolean; shortlist: boolean
  selection?: Selection; loadFailed?: boolean
  listed: boolean; full: boolean; selected: boolean; limit: boolean; exclude: string[]
}>()
const emit = defineEmits<{
  choose: [selection: Selection]; reload: []
  inspect: []; toggle: []; list: []; replace: [change: Replacement]
}>()
const p = computed(() => props.product)
const isCny = computed(() => p.value.currency === 'CNY')
const sym = computed(() => isCny.value ? '¥' : '$')
const imgErr = ref(false)
const variant = computed(() => props.selection?.skus.find(s => s.sku_id === props.selection?.sku_id))
const basePrice = computed(() => nativePrice(p.value))
const unitPrice = computed(() => props.shortlist && variant.value ? variant.value.price_cents / 100 : basePrice.value)
function choose(sku_id: string, quantity: number) {
  const skus = props.selection?.skus
  const sku = skus?.find(s => s.sku_id === sku_id)
  if (skus && sku) emit('choose', { skus, sku_id, quantity: Math.max(1, Math.min(5, sku.stock, quantity)) })
}
const brief = computed(() => {
  if (p.value.summary_zh) return p.value.summary_zh
  const text = isCny.value ? p.value.categories.slice(-2).join(' › ') : (p.value.categories.at(-1) || p.value.features[0])
  return text ? text.slice(0, 65) + (text.length > 65 ? '…' : '') : '暂无更多商品说明'
})
const specChips = computed(() => {
  if (!isCny.value) return []
  return p.value.features.slice(0, 3).map(f => f.length > 22 ? f.slice(0, 22) + '…' : f)
})
const request = ref<SwapRequest>()
const candidates = ref<Candidate[]>([])
const message = ref('')

function close() {
  request.value = undefined
  candidates.value = []
  message.value = ''
}
watch(() => props.product, () => { imgErr.value = false; close() })
async function find(goal: SwapGoal) {
  close()
  request.value = { parent_asin: p.value.parent_asin, goal, exclude_asins: props.exclude }
  const req = request.value
  message.value = '正在查找同类商品…'
  try {
    const result = await swap(props.sessionId, req)
    if (request.value !== req) return
    message.value = result.message
    candidates.value = result.candidates
  } catch {
    if (request.value === req) message.value = '换款查询失败，请重试。'
  }
}
function delta(n: number | null, money = false) {
  if (n == null) return '无法比较'
  return (n < 0 ? '−' : n > 0 ? '+' : '') + (money ? sym.value : '') + Math.abs(n).toFixed(money ? 2 : 1)
}
</script>

<template>
  <article class="product">
    <div class="product-head">
      <img v-if="p.image_url && !imgErr" :src="p.image_url" :alt="p.title" loading="lazy" class="thumb" @error="imgErr = true"/>
      <div class="product-title-col">
        <button class="title-link" @click="emit('inspect')">{{ p.title_zh || p.title }}</button>
        <small>{{ p.store || '店铺未标注' }}<template v-if="isCny && p.details['品牌']"> · {{ p.details['品牌'] }}</template></small>
      </div>
    </div>
    <b v-if="unitPrice != null" class="price">{{ sym }}{{ unitPrice.toFixed(2) }}
      <small v-if="!isCny && p.price_cny != null && unitPrice === p.price_usd">≈ ¥{{ p.price_cny.toFixed(2) }}</small>
    </b>
    <small v-else>暂无标价，不可下单</small>
    <div v-if="isCny && specChips.length" class="row spec-chips">
      <span v-for="chip in specChips" :key="chip" class="tag neutral">{{ chip }}</span>
    </div>
    <small v-else-if="!isCny" class="row"><Icon name="star"/>{{ p.average_rating ?? '暂无评分' }} · {{ p.rating_number }} 条评价
      <span v-if="p.rating_number > 0 && p.rating_number < 15" class="risk">⚠ 评价样本较少</span>
    </small>
    <p class="brief">{{ brief }}</p>
    <template v-if="shortlist && basePrice != null">
      <div v-if="selection" class="row variant">
        <select :value="selection.sku_id" :disabled="busy" aria-label="模拟规格"
          @change="choose(($event.target as HTMLSelectElement).value, selection.quantity)">
          <option v-for="s in selection.skus" :key="s.sku_id" :value="s.sku_id" :disabled="!s.stock">
            {{ s.color }} · {{ s.size }}（库存 {{ s.stock }}）
          </option>
        </select>
        <div class="row stepper">
          <button :disabled="busy || selection.quantity <= 1" aria-label="减少数量"
            @click="choose(selection.sku_id, selection.quantity - 1)">−</button>
          <b>{{ selection.quantity }}</b>
          <button :disabled="busy || selection.quantity >= Math.min(5, variant?.stock ?? 0)" aria-label="增加数量"
            @click="choose(selection.sku_id, selection.quantity + 1)">+</button>
        </div>
      </div>
      <button v-if="loadFailed" @click="emit('reload')">规格加载失败，点击重试</button>
      <small v-else-if="!selection">正在读取模拟规格…</small>
      <small v-else-if="!variant || variant.stock < selection.quantity" class="danger">库存不足，请调整数量或改选规格。</small>
    </template>
    <div class="row actions">
      <button @click="emit('inspect')">查看依据</button>
      <button v-if="!shortlist" :aria-pressed="selected" :disabled="busy || (!selected && limit)" @click="emit('toggle')">
        {{ selected ? '移出对比' : '加入对比' }}
      </button>
      <button :disabled="busy || (!listed && full)" @click="emit('list')">
        {{ listed ? '移出清单' : full ? '清单已满' : '加入清单' }}
      </button>
    </div>
    <div class="row swaps">
      <button v-if="!isCny" class="link" :disabled="busy || p.average_rating == null" @click="find('higher_rating')">换评分更高</button>
      <button class="link" :disabled="busy || basePrice == null" @click="find('lower_price')">换更便宜</button>
    </div>
    <div v-if="request" class="alternatives" aria-live="polite">
      <div class="row spread"><strong>同类替代款</strong><button class="link" @click="close">收起</button></div>
      <p v-if="message">{{ message }}</p>
      <div v-for="c in candidates" :key="c.parent_asin" class="candidate">
        <strong>{{ c.title_zh || c.title }}</strong>
        <div>{{ sym }}{{ nativePrice(c)?.toFixed(2) }}<template v-if="!isCny"> · 评分 {{ c.average_rating ?? '暂无' }} · {{ c.rating_number }} 条评价</template><template v-else> · {{ c.store }}</template></div>
        <div>价格变化 {{ delta(c.price_delta_usd, true) }}<template v-if="!isCny"> · 评分变化 {{ delta(c.rating_delta) }}</template></div>
        <small>已保留约束 · {{ c.preserved_constraints.join(' / ') }}</small>
        <button :disabled="busy" @click="emit('replace', { ...request, replacement_asin: c.parent_asin })">替换此款</button>
      </div>
    </div>
  </article>
</template>
