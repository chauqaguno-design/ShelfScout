<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { swap } from '../api'
import type { Candidate, ProductRecord, Replacement, SwapGoal, SwapRequest } from '../types'

const props = defineProps<{
  product: ProductRecord; sessionId: string; busy: boolean; shortlist: boolean
  listed: boolean; full: boolean; selected: boolean; limit: boolean; exclude: string[]
}>()
const emit = defineEmits<{
  inspect: []; toggle: []; list: []; replace: [change: Replacement]
}>()
const p = computed(() => props.product)
const brief = computed(() => {
  if (p.value.summary_zh) return p.value.summary_zh
  const text = p.value.categories.at(-1) || p.value.features[0]
  return text ? text.slice(0, 65) + (text.length > 65 ? '…' : '') : '暂无更多商品说明'
})
const request = ref<SwapRequest>()
const candidates = ref<Candidate[]>([])
const message = ref('')

function close() {
  request.value = undefined
  candidates.value = []
  message.value = ''
}
watch(() => props.product, close)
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
  return (n < 0 ? '−' : n > 0 ? '+' : '') + (money ? '$' : '') + Math.abs(n).toFixed(money ? 2 : 1)
}
</script>

<template>
  <article class="product">
    <div>
      <button class="title-link" @click="emit('inspect')">{{ p.title_zh || p.title }}</button>
      <small>{{ p.store || '店铺未标注' }}</small>
    </div>
    <b v-if="p.price_usd != null" class="price">${{ p.price_usd.toFixed(2) }}
      <small v-if="p.price_cny != null">≈ ¥{{ p.price_cny.toFixed(2) }}</small>
    </b>
    <small v-else>暂无标价，不可下单</small>
    <small class="row"><Icon name="star"/>{{ p.average_rating ?? '暂无评分' }} · {{ p.rating_number }} 条评价
      <span v-if="p.rating_number > 0 && p.rating_number < 15" class="risk">⚠ 评价样本较少</span>
    </small>
    <p class="brief">{{ brief }}</p>
    <div class="row actions">
      <button @click="emit('inspect')">{{ shortlist && p.price_usd != null ? '选规格询价' : '查看依据' }}</button>
      <button v-if="!shortlist" :aria-pressed="selected" :disabled="busy || (!selected && limit)" @click="emit('toggle')">
        {{ selected ? '移出对比' : '加入对比' }}
      </button>
      <button :disabled="busy || (!listed && full)" @click="emit('list')">
        {{ listed ? '移出清单' : full ? '清单已满' : '加入清单' }}
      </button>
    </div>
    <div class="row swaps">
      <button class="link" :disabled="busy || p.average_rating == null" @click="find('higher_rating')">换评分更高</button>
      <button class="link" :disabled="busy || p.price_usd == null" @click="find('lower_price')">换更便宜</button>
    </div>
    <div v-if="request" class="alternatives" aria-live="polite">
      <div class="row spread"><strong>同类替代款</strong><button class="link" @click="close">收起</button></div>
      <p v-if="message">{{ message }}</p>
      <div v-for="c in candidates" :key="c.parent_asin" class="candidate">
        <strong>{{ c.title_zh || c.title }}</strong>
        <div>${{ c.price_usd?.toFixed(2) }} · 评分 {{ c.average_rating ?? '暂无' }} · {{ c.rating_number }} 条评价</div>
        <div>价格变化 {{ delta(c.price_delta_usd, true) }} · 评分变化 {{ delta(c.rating_delta) }}</div>
        <small>已保留约束 · {{ c.preserved_constraints.join(' / ') }}</small>
        <button :disabled="busy" @click="emit('replace', { ...request, replacement_asin: c.parent_asin })">替换此款</button>
      </div>
    </div>
  </article>
</template>
