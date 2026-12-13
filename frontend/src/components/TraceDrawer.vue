<script setup lang="ts">
import { computed } from 'vue'
import { cacheRate } from '../api'
import type { Trace, TraceStep } from '../types'

const props = defineProps<{ trace?: Trace }>()
const usage = computed(() => props.trace?.usage)
function details(step: TraceStep) {
  const args = Object.keys(step.args).length ? JSON.stringify(step.args) : ''
  return [args, step.summary].filter(Boolean).join(' · ')
}
</script>

<template>
  <section id="trace" class="panel drawer" aria-label="调用追踪">
    <template v-if="usage && trace">
      <div class="metrics">
        <div>Prompt Tokens <b>{{ usage.prompt_tokens }}</b></div>
        <div>Prefix Cache Hit Tokens <b>{{ usage.cached_tokens }} · {{ cacheRate(usage) }}</b></div>
        <div>Completion Tokens <b>{{ usage.completion_tokens }}</b></div>
        <div>Total Latency <b>{{ usage.latency_ms }} ms</b></div>
      </div>
      <div v-if="trace.loaded_skills?.length" class="row skills">
        <Icon name="sparkles"/>已按需加载技能：
        <span v-for="skill in trace.loaded_skills" :key="skill" class="tag skill">{{ skill }}</span>
      </div>
      <ol>
        <li v-for="(step, i) in trace.steps" :key="i" :class="{ danger: step.error }">
          <template v-if="step.name === 'load_skill'">
            <span class="tag skill"><Icon name="sparkles"/>load_skill</span><strong>{{ step.args.name || step.kind }}</strong>
          </template>
          <template v-else>
            <span class="tag" :class="step.kind">{{ step.kind }}</span><strong>{{ step.name }}</strong>
          </template>
          <code>{{ step.duration_ms }} ms</code>
          <code :title="details(step)">{{ details(step) }}</code>
          <span v-if="step.error">{{ step.error }}</span>
        </li>
      </ol>
    </template>
    <p v-else>完成一轮对话后，这里会显示模型用量和每一步的调用详情。</p>
  </section>
</template>
