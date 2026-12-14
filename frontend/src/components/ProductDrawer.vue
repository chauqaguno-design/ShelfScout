<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { getProductDetail, usd } from '../api'
import type { ProductDetailResponse, ProductRecord, SkuInfo } from '../types'

const props = defineProps<{ asin: string | null; rate?: number; busy?: boolean; listed: boolean; full: boolean; actionError?: string }>()
const emit = defineEmits<{ close: []; add: [asin: string]; selectSku: [product: ProductRecord, sku: SkuInfo] }>()
const dialog = ref<HTMLDialogElement>()
const detail = ref<ProductDetailResponse>()
const product = computed(() => detail.value?.product)
const error = ref('')
let requestId = 0
async function load(asin: string | null) {
  const id = ++requestId
  detail.value = undefined
  error.value = ''
  if (!asin) return dialog.value?.close()
  await nextTick()
  if (id !== requestId) return
  dialog.value?.showModal()
  dialog.value?.firstElementChild?.scrollTo(0, 0)
  try {
    const data = await getProductDetail(asin)
    if (id === requestId) detail.value = data
  } catch (e) {
    if (id === requestId) error.value = '商品资料加载失败。' + String(e)
  }
}
watch(() => props.asin, load, { immediate: true })
</script>

<template>
  <dialog ref="dialog" class="evidence" aria-labelledby="product-title"
    @cancel.prevent="emit('close')" @click.self="emit('close')">
    <section>
      <div class="evidence-head">
        <div class="row spread">
          <span class="tag">ASIN · {{ asin }}</span>
          <button autofocus aria-label="关闭商品详情" @click="emit('close')"><Icon name="x"/></button>
        </div>
        <h2 id="product-title">{{ product?.title_zh || product?.title || '商品详情与证据' }}</h2>
        <small v-if="product?.title_zh && product.title_zh !== product.title" class="en-origin">{{ product.title }}</small>
      </div>
      <div v-if="error" class="notice danger row" role="alert">{{ error }}<button @click="load(asin)">重试</button></div>
      <p v-else-if="!product" role="status">正在查阅商品资料…</p>
      <template v-else>
        <div v-if="product.summary_zh" class="notice summary">
          <strong>中文卖点摘要</strong><div>{{ product.summary_zh }}</div>
        </div>
        <p class="row">{{ product.store || '未标注店铺' }}
          <span class="row"><Icon name="star"/>{{ product.average_rating ?? '暂无评分' }} · {{ product.rating_number }} 条评价</span>
        </p>
        <p>{{ product.categories.join(' › ') || '未标注品类' }}</p>
        <div v-if="product.price_usd == null" class="notice warning">暂无有效标价 · 当前不支持直接报价下单</div>
        <template v-else>
          <h3>模拟规格与库存（本地交易沙箱）</h3>
          <div v-if="detail?.skus.length" class="sku-list">
            <table>
              <thead><tr><th>颜色</th><th>尺码</th><th>库存</th><th>单价</th><th>询价</th></tr></thead>
              <tbody>
                <tr v-for="sku in detail.skus" :key="sku.sku_id">
                  <td>{{ sku.color }}</td><td>{{ sku.size }}</td>
                  <td><span class="tag" :class="{ danger: !sku.stock }">{{ sku.stock ? '库存 ' + sku.stock : '缺货' }}</span></td>
                  <td><b>{{ usd(sku.price_cents) }}</b><small v-if="rate">≈ ¥{{ (sku.price_cents * rate / 100).toFixed(2) }}</small></td>
                  <td><button :disabled="busy || sku.stock === 0" @click="emit('selectSku', product, sku)">按此规格询价</button></td>
                </tr>
              </tbody>
            </table>
          </div>
          <p v-else>暂无可选规格</p>
        </template>
        <button class="primary add" :disabled="busy || listed || full" @click="emit('add', product.parent_asin)">
          {{ listed ? '已加入选购清单' : full ? '清单已满（8 件）' : '加入选购清单' }}
        </button>
        <p v-if="actionError" role="alert">{{ actionError }}</p>
        <details>
          <summary>原始商品资料 · Amazon 英文目录</summary>
          <h3>商品特点</h3>
          <ul v-if="product.features.length"><li v-for="(feature, i) in product.features" :key="i">{{ feature }}</li></ul>
          <p v-else>商品详情未标注</p>
          <h3>商品详情</h3>
          <table v-if="Object.keys(product.details).length">
            <tbody><tr v-for="(value, key) in product.details" :key="key"><th>{{ key }}</th><td>{{ value ?? '商品详情未标注' }}</td></tr></tbody>
          </table>
          <p v-else>商品详情未标注</p>
        </details>
        <footer>商品资料：Amazon 历史商品目录 · 库存与报价：本地交易模拟系统</footer>
      </template>
    </section>
  </dialog>
</template>
