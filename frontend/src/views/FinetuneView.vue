<template>
  <div class="view-container">
    <div class="page-header">
      <h2>微调管理</h2>
      <p>Embedding 微调与 LLM QLoRA 微调</p>
    </div>

    <div class="page-content">
      <!-- 标签页 -->
      <div class="tabs">
        <div :class="['tab', activeTab === 'data' && 'active']" @click="activeTab = 'data'">数据准备</div>
        <div :class="['tab', activeTab === 'embedding' && 'active']" @click="activeTab = 'embedding'">Embedding 微调</div>
        <div :class="['tab', activeTab === 'llm' && 'active']" @click="activeTab = 'llm'">LLM QLoRA</div>
        <div :class="['tab', activeTab === 'history' && 'active']" @click="activeTab = 'history'; loadTasks()">任务历史</div>
      </div>

      <!-- 数据准备 -->
      <div v-show="activeTab === 'data'">
        <div class="card" style="max-width: 720px;">
          <h3 style="margin-bottom: 16px; font-size: 16px;">生成训练数据</h3>
          <div class="card-grid" style="margin-bottom: 16px;">
            <div class="stat-card">
              <span class="label">文档块</span>
              <span class="value" style="font-size: 22px;">{{ dataStats.chunks || 0 }}</span>
            </div>
            <div class="stat-card">
              <span class="label">三元组</span>
              <span class="value" style="font-size: 22px;">{{ dataStats.triplets || 0 }}</span>
            </div>
            <div class="stat-card">
              <span class="label">RAG 样本</span>
              <span class="value" style="font-size: 22px;">{{ dataStats.rag_data || 0 }}</span>
            </div>
          </div>
          <div style="display: flex; gap: 12px; align-items: flex-end;">
            <div class="form-group" style="margin-bottom: 0; flex: 1;">
              <label>每文档生成 query 数</label>
              <input v-model.number="numSamples" type="number" min="100" max="2000" step="100" />
            </div>
            <button class="btn btn-primary" @click="handleGenerate" :disabled="generating">
              {{ generating ? '生成中...' : '生成数据' }}
            </button>
          </div>
          <div v-if="dataError" class="alert alert-error" style="margin-top: 12px;">{{ dataError }}</div>
        </div>
      </div>

      <!-- Embedding 微调 -->
      <div v-show="activeTab === 'embedding'">
        <div class="card" style="max-width: 720px;">
          <h3 style="margin-bottom: 16px; font-size: 16px;">Embedding 微调</h3>
          <div class="form-group">
            <label>Epochs</label>
            <input v-model.number="embParams.epochs" type="number" min="1" max="20" />
          </div>
          <div class="form-group">
            <label>Batch Size</label>
            <input v-model.number="embParams.batch_size" type="number" min="4" max="128" />
          </div>
          <div class="form-group">
            <label>Learning Rate</label>
            <input v-model.number="embParams.lr" type="number" step="0.00001" />
          </div>
          <div style="display: flex; gap: 12px; align-items: center; margin-top: 8px; flex-wrap: wrap;">
            <div style="display: flex; gap: 8px;">
              <button
                v-if="embStatus !== 'running'"
                class="btn btn-primary"
                @click="handleEmbedTrain"
                :disabled="embStatus === 'running'"
              >启动训练</button>
              <button
                v-if="embStatus === 'running'"
                class="btn btn-danger"
                @click="handleCancel(embTaskId, 'emb')"
              >取消训练</button>
              <button
                v-if="embStatus === 'error'"
                class="btn btn-secondary"
                @click="handleEmbedTrain"
              >重试</button>
            </div>
            <span :class="['status-badge', embStatus]">{{ embStatusText }}</span>
          </div>
          <div v-if="embLogs.length" class="log-box" style="margin-top: 16px;">
            <div v-for="(log, i) in embLogs" :key="i">{{ log }}</div>
          </div>
        </div>
      </div>

      <!-- LLM QLoRA -->
      <div v-show="activeTab === 'llm'">
        <div class="card" style="max-width: 720px;">
          <h3 style="margin-bottom: 16px; font-size: 16px;">LLM QLoRA 微调</h3>
          <div class="form-group">
            <label>Epochs</label>
            <input v-model.number="llmParams.epochs" type="number" min="1" max="10" />
          </div>
          <div class="form-group">
            <label>Batch Size</label>
            <input v-model.number="llmParams.batch_size" type="number" min="1" max="8" />
          </div>
          <div class="form-group">
            <label>Learning Rate</label>
            <input v-model.number="llmParams.lr" type="number" step="0.0001" />
          </div>
          <div class="form-group">
            <label>LoRA Rank (r)</label>
            <input v-model.number="llmParams.lora_r" type="number" min="4" max="64" step="4" />
          </div>
          <div style="display: flex; gap: 12px; align-items: center; margin-top: 8px; flex-wrap: wrap;">
            <div style="display: flex; gap: 8px;">
              <button
                v-if="llmStatus !== 'running'"
                class="btn btn-primary"
                @click="handleLlmTrain"
                :disabled="llmStatus === 'running'"
              >启动微调</button>
              <button
                v-if="llmStatus === 'running'"
                class="btn btn-danger"
                @click="handleCancel(llmTaskId, 'llm')"
              >取消训练</button>
              <button
                v-if="llmStatus === 'error'"
                class="btn btn-secondary"
                @click="handleLlmTrain"
              >重试</button>
            </div>
            <span :class="['status-badge', llmStatus]">{{ llmStatusText }}</span>
          </div>
          <div v-if="llmProgress > 0 && llmProgress < 1 && llmStatus === 'running'" class="progress-bar-wrap" style="margin-top: 16px;">
            <div class="progress-bar">
              <div class="progress-fill" :style="{ width: (llmProgress * 100) + '%' }"></div>
            </div>
            <span class="progress-text">{{ (llmProgress * 100).toFixed(0) }}%</span>
          </div>
          <div v-if="llmLogs.length" class="log-box" style="margin-top: 16px;">
            <div v-for="(log, i) in llmLogs" :key="i">{{ log }}</div>
          </div>
        </div>
      </div>

      <!-- 任务历史 -->
      <div v-show="activeTab === 'history'">
        <div class="card" style="max-width: 720px;">
          <h3 style="margin-bottom: 16px; font-size: 16px;">训练任务历史</h3>
          <div v-if="taskList.length === 0" class="empty-hint">暂无训练任务</div>
          <div v-else class="task-list">
            <div v-for="(task, id) in taskList" :key="id" class="task-item">
              <div class="task-info">
                <span :class="['status-badge', task.status]">{{ statusLabel(task.status) }}</span>
                <span>{{ task.type === 'embedding' ? 'Embedding' : 'LLM' }}</span>
                <span class="task-time">{{ task.start_time ? task.start_time.slice(0, 16).replace('T', ' ') : '' }}</span>
              </div>
              <div class="task-actions">
                <button
                  v-if="task.status === 'running'"
                  class="btn btn-danger"
                  style="padding: 4px 10px; font-size: 12px;"
                  @click="handleCancel(id, task.type === 'embedding' ? 'emb' : 'llm')"
                >取消</button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, onUnmounted } from 'vue'
import {
  getDataStats, generateData,
  startEmbeddingTrain, startLlmTrain, getTrainStatus, cancelTask, listTasks,
} from '../api/client'

const STORAGE_KEY_EMB = 'rag_finetune_emb_task'
const STORAGE_KEY_LLM = 'rag_finetune_llm_task'

const activeTab = ref('data')
const dataStats = ref({})
const dataError = ref('')
const numSamples = ref(500)
const generating = ref(false)

// Embedding
const embParams = ref({ epochs: 3, batch_size: 16, lr: 2e-5 })
const embTaskId = ref('')
const embStatus = ref('idle')
const embLogs = ref([])
const embStatusText = computed(() => ({
  idle: '空闲', running: '训练中', completed: '已完成',
  error: '出错', cancelled: '已取消',
}[embStatus.value] || embStatus.value))

// LLM
const llmParams = ref({ epochs: 3, batch_size: 2, lr: 2e-4, lora_r: 8 })
const llmTaskId = ref('')
const llmStatus = ref('idle')
const llmLogs = ref([])
const llmProgress = ref(0)
const llmStatusText = computed(() => ({
  idle: '空闲', running: '训练中', completed: '已完成',
  error: '出错', cancelled: '已取消',
}[llmStatus.value] || llmStatus.value))

// 任务历史
const taskList = ref({})

let pollTimer = null

function statusLabel(status) {
  return { idle: '空闲', running: '运行中', completed: '已完成', error: '出错', cancelled: '已取消' }[status] || status
}

// ===== sessionStorage 持久化 =====
function saveTaskToStorage(key, taskId, status, logs, progress) {
  sessionStorage.setItem(key, JSON.stringify({
    taskId, status, logs, progress, savedAt: Date.now(),
  }))
}

function clearTaskFromStorage(key) {
  sessionStorage.removeItem(key)
}

function restoreFromStorage(key, taskIdRef, statusRef, logsRef, progressRef) {
  const raw = sessionStorage.getItem(key)
  if (!raw) return false
  try {
    const saved = JSON.parse(raw)
    if (!saved.taskId || saved.status === 'completed' || saved.status === 'cancelled') {
      sessionStorage.removeItem(key)
      return false
    }
    taskIdRef.value = saved.taskId
    statusRef.value = saved.status || 'running'
    if (saved.logs) logsRef.value = saved.logs
    if (saved.progress != null && progressRef) progressRef.value = saved.progress
    return true
  } catch {
    sessionStorage.removeItem(key)
    return false
  }
}

// ===== 数据加载 =====
async function loadDataStats() {
  try {
    dataStats.value = await getDataStats()
    dataError.value = ''
  } catch {
    dataError.value = '加载数据统计失败'
  }
}

// ===== 生成训练数据 =====
async function handleGenerate() {
  generating.value = true
  dataError.value = ''
  try {
    await generateData(numSamples.value)
    await loadDataStats()
  } catch (e) {
    dataError.value = '生成失败: ' + (e.message || '')
  }
  generating.value = false
}

// ===== 启动训练 =====
async function handleEmbedTrain() {
  dataError.value = ''
  try {
    const res = await startEmbeddingTrain(embParams.value)
    embTaskId.value = res.task_id
    embStatus.value = 'running'
    embLogs.value = ['训练已启动...']
    saveTaskToStorage(STORAGE_KEY_EMB, res.task_id, 'running', ['训练已启动...'])
    startPolling()
  } catch (e) {
    embStatus.value = 'error'
    embLogs.value = ['启动失败: ' + (e.message || '未知错误')]
  }
}

async function handleLlmTrain() {
  try {
    const res = await startLlmTrain(llmParams.value)
    llmTaskId.value = res.task_id
    llmStatus.value = 'running'
    llmProgress.value = 0
    llmLogs.value = ['微调已启动...']
    saveTaskToStorage(STORAGE_KEY_LLM, res.task_id, 'running', ['微调已启动...'], 0)
    startPolling()
  } catch (e) {
    llmStatus.value = 'error'
    llmLogs.value = ['启动失败: ' + (e.message || '未知错误')]
  }
}

// ===== 取消训练 =====
async function handleCancel(taskId, type) {
  if (!taskId) return
  try {
    await cancelTask(taskId)
    if (type === 'emb') {
      embLogs.value.push('正在取消...')
    } else {
      llmLogs.value.push('正在取消...')
    }
  } catch (e) {
    if (type === 'emb') {
      embLogs.value.push('取消失败: ' + (e.message || ''))
    } else {
      llmLogs.value.push('取消失败: ' + (e.message || ''))
    }
  }
}

async function loadTasks() {
  try {
    const res = await listTasks()
    taskList.value = res.tasks || {}
  } catch {}
}

// ===== 轮询 =====
function startPolling() {
  if (pollTimer) return
  let failCount = 0
  pollTimer = setInterval(async () => {
    try {
      if (embTaskId.value && embStatus.value === 'running') {
        const s = await getTrainStatus(embTaskId.value)
        embStatus.value = s.status
        embLogs.value = s.logs ?? embLogs.value
        saveTaskToStorage(STORAGE_KEY_EMB, embTaskId.value, s.status, s.logs)
        if (s.status !== 'running') clearTaskFromStorage(STORAGE_KEY_EMB)
      }
      if (llmTaskId.value && llmStatus.value === 'running') {
        const s = await getTrainStatus(llmTaskId.value)
        llmStatus.value = s.status
        llmLogs.value = s.logs ?? llmLogs.value
        llmProgress.value = s.progress ?? llmProgress.value
        saveTaskToStorage(STORAGE_KEY_LLM, llmTaskId.value, s.status, s.logs, s.progress)
        if (s.status !== 'running') clearTaskFromStorage(STORAGE_KEY_LLM)
      }
      failCount = 0
      const embDone = !embTaskId.value || embStatus.value !== 'running'
      const llmDone = !llmTaskId.value || llmStatus.value !== 'running'
      if (embDone && llmDone) {
        clearInterval(pollTimer)
        pollTimer = null
      }
    } catch {
      failCount++
      if (failCount >= 5) {
        clearInterval(pollTimer)
        pollTimer = null
        if (embStatus.value === 'running') embStatus.value = 'error'
        if (llmStatus.value === 'running') llmStatus.value = 'error'
      }
    }
  }, 3000)
}

// ===== 生命周期 =====
onMounted(async () => {
  await loadDataStats()
  // 从 sessionStorage 恢复运行中的任务
  const hasEmb = restoreFromStorage(STORAGE_KEY_EMB, embTaskId, embStatus, embLogs)
  const hasLlm = restoreFromStorage(STORAGE_KEY_LLM, llmTaskId, llmStatus, llmLogs, llmProgress)
  if (hasEmb || hasLlm) {
    startPolling()
  }
})

onUnmounted(() => {
  // 组件卸载时不停止轮询，只清理引用
  // 训练在后台继续，重新挂载时从 sessionStorage 恢复
  if (pollTimer) {
    clearInterval(pollTimer)
    pollTimer = null
  }
})
</script>
