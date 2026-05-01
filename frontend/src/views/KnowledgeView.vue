<template>
  <div class="view-container">
    <div class="page-header">
      <h2>知识库管理</h2>
      <p>查看和管理前端文档知识库</p>
    </div>

    <div class="page-content">
      <!-- 错误提示 -->
      <div v-if="error" class="alert alert-error">
        <span>{{ error }}</span>
        <button style="margin-left: auto; background: none; border: none; cursor: pointer; color: #991b1b;" @click="loadStats">↻ 重试</button>
      </div>

      <!-- 骨架屏加载 -->
      <div v-if="loading" class="skeleton-stats">
        <div class="skeleton skeleton-stat"></div>
        <div class="skeleton skeleton-stat"></div>
        <div class="skeleton skeleton-stat"></div>
        <div class="skeleton skeleton-card"></div>
      </div>

      <!-- 统计卡片 -->
      <div v-else class="card-grid" style="margin-bottom: 24px;">
        <div class="card stat-card">
          <span class="label">文档块总数</span>
          <span class="value">{{ stats.chunk_count }}</span>
        </div>
        <div class="card stat-card">
          <span class="label">向量索引</span>
          <span class="value" style="font-size: 20px;">
            <span :class="['status-badge', stats.index_exists ? 'success' : 'idle']">
              {{ stats.index_exists ? '已创建' : '未创建' }}
            </span>
          </span>
        </div>
        <div class="card stat-card">
          <span class="label">ChromaDB</span>
          <span class="value" style="font-size: 20px;">
            <span :class="['status-badge', stats.chroma_exists ? 'success' : 'idle']">
              {{ stats.chroma_exists ? '已创建' : '未创建' }}
            </span>
          </span>
        </div>
      </div>

      <!-- 文档源 -->
      <div class="card" style="margin-bottom: 24px;">
        <h3 style="margin-bottom: 16px; font-size: 16px;">文档源</h3>
        <div v-if="Object.keys(sources).length === 0">
          <p class="empty-hint">暂无文档源数据</p>
        </div>
        <div v-else class="card-grid">
          <div v-for="(src, name) in sources" :key="name" class="card" style="padding: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
              <strong style="text-transform: uppercase; font-size: 13px; color: var(--primary);">{{ name }}</strong>
              <span style="font-size: 12px; color: var(--text-secondary);">{{ src.doc_count }} 页</span>
            </div>
            <div style="font-size: 12px; color: var(--text-secondary); word-break: break-all;">{{ src.domain }}</div>
          </div>
        </div>
      </div>

      <!-- 构建知识库 -->
      <div class="card">
        <h3 style="margin-bottom: 16px; font-size: 16px;">构建知识库</h3>
        <p style="font-size: 13px; color: var(--text-secondary); margin-bottom: 16px;">
          采集文档 → 分块 → 向量化 → 存储。此操作可能需要几分钟。
        </p>
        <div style="display: flex; gap: 12px; align-items: flex-end;">
          <div class="form-group" style="margin-bottom: 0; flex: 1;">
            <label>每源最大页数</label>
            <input v-model.number="maxPages" type="number" min="5" max="100" />
          </div>
          <button class="btn btn-primary" @click="handleBuild" :disabled="building">
            {{ building ? buildProgress : '开始构建' }}
          </button>
        </div>
        <!-- 构建错误 -->
        <div v-if="buildError" class="alert alert-error" style="margin-top: 12px;">
          {{ buildError }}
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { getKbStats, getKbSources, buildKb } from '../api/client'

const stats = ref({ chunk_count: 0, index_exists: false, chroma_exists: false })
const sources = ref({})
const maxPages = ref(30)
const building = ref(false)
const buildProgress = ref('')
const loading = ref(true)
const error = ref('')
const buildError = ref('')

async function loadStats() {
  loading.value = true
  error.value = ''
  try {
    const [statsRes, sourcesRes] = await Promise.all([
      getKbStats(),
      getKbSources(),
    ])
    stats.value = statsRes
    sources.value = sourcesRes.sources
  } catch (e) {
    error.value = '加载知识库信息失败，请确认后端服务已启动。'
    console.error('[KnowledgeView] 加载失败:', e)
  }
  loading.value = false
}

async function handleBuild() {
  building.value = true
  buildError.value = ''
  buildProgress.value = '构建中...'
  try {
    await buildKb(null, maxPages.value)
    const poll = setInterval(async () => {
      try {
        const s = await getKbStats()
        stats.value = s
        if (s.build_status && !s.build_status.running) {
          building.value = false
          buildProgress.value = ''
          clearInterval(poll)
          await loadStats()
        }
      } catch {
        building.value = false
        buildError.value = '构建失败，请重试。'
        buildProgress.value = ''
        clearInterval(poll)
      }
    }, 2000)
  } catch (e) {
    building.value = false
    buildError.value = '启动构建失败: ' + (e.message || '未知错误')
    buildProgress.value = ''
  }
}

onMounted(loadStats)
</script>
