<template>
  <div class="chat-container">
    <div class="chat-messages" ref="messagesRef">
      <!-- 空状态 -->
      <div v-if="messages.length === 0" class="empty-state">
        <div class="icon">💬</div>
        <p>开始提问吧</p>
        <p class="empty-hint">支持 React、Vue、Next.js、Tailwind CSS 等前端技术问答</p>
      </div>

      <div v-for="(msg, i) in messages" :key="msg.id" :class="['message', msg.role]">
        <div class="message-avatar">
          {{ msg.role === 'user' ? '你' : 'AI' }}
        </div>
        <div class="message-body">
          <div
            :class="['message-content', msg.isStreaming && 'typing-cursor']"
          >{{ msg.content || (msg.isStreaming ? '' : '思考中...') }}</div>

          <!-- 参考来源 -->
          <div v-if="msg.sources && msg.sources.length" class="sources">
            <div class="sources-title">参考来源</div>
            <div v-for="(s, j) in msg.sources.slice(0, 3)" :key="j" class="source-item">
              [{{ j + 1 }}] {{ s.chunk?.source || '未知' }}
              <span class="score">· 相关度 {{ (s.score * 100).toFixed(1) }}%</span>
            </div>
          </div>

          <!-- 重试按钮（错误/超时消息显示） -->
          <button
            v-if="msg.isError && i === messages.length - 1"
            class="btn-retry"
            @click="retry(i)"
          >↻ 重试</button>
        </div>
      </div>
    </div>

    <div class="chat-input-wrapper">
      <div class="chat-input-box">
        <textarea
          ref="inputRef"
          v-model="input"
          class="chat-input"
          :placeholder="loading ? 'AI 正在回答中...' : '输入你的问题... (Enter 发送, Shift+Enter 换行)'"
          rows="1"
          :disabled="loading"
          @keydown.enter.exact.prevent="send"
          @input="autoResize"
        />
        <button class="send-btn" @click="send" :disabled="!input.trim() || loading">
          ➤
        </button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, nextTick, onMounted, watch } from 'vue'
import { ragStream } from '../api/client'
import { chatStore } from '../stores/chat'

const messages = chatStore.messages
const input = ref('')
const loading = ref(false)
const messagesRef = ref(null)
const inputRef = ref(null)
let scrollRaf = null

function autoResize() {
  const el = inputRef.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 160) + 'px'
}

function scrollToBottom() {
  if (scrollRaf) return
  scrollRaf = requestAnimationFrame(() => {
    const el = messagesRef.value
    if (el) el.scrollTop = el.scrollHeight
    scrollRaf = null
  })
}

// 新消息加入时自动滚动
watch(() => messages.length, () => nextTick(scrollToBottom))

function getLastUserIndex() {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') return i
  }
  return -1
}

async function send() {
  const text = input.value.trim()
  if (!text || loading.value) return

  chatStore.addMessage('user', text)
  input.value = ''
  loading.value = true
  await nextTick()
  scrollToBottom()

  const assistantMsg = chatStore.addMessage('assistant', '', [])
  assistantMsg.isStreaming = true

  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 60000)

  try {
    let hasContent = false
    await ragStream(
      text,
      5,
      (token) => {
        assistantMsg.content += token
        hasContent = true
        scrollToBottom()
      },
      (ctx) => {
        assistantMsg.sources = ctx
      },
      controller.signal
    )
    if (!hasContent) {
      assistantMsg.content = '（模型未返回有效内容，请重试）'
      assistantMsg.isError = true
    }
  } catch (e) {
    if (e.name === 'AbortError') {
      assistantMsg.content = '请求超时（60 秒），请重试。'
    } else {
      assistantMsg.content = '请求失败，请确认后端服务已启动。'
    }
    assistantMsg.isError = true
  } finally {
    clearTimeout(timeout)
    loading.value = false
    assistantMsg.isStreaming = false
    scrollToBottom()
  }
}

async function retry(errorMsgIndex) {
  // 找到前一个用户消息
  const userIndex = getLastUserIndex()
  if (userIndex === -1) return

  // 移除失败的回答
  if (errorMsgIndex > userIndex) {
    messages.splice(errorMsgIndex, 1)
  }

  // 重新发送
  const userText = messages[userIndex].content
  // 移除用户消息，由 send 重新添加
  messages.splice(userIndex, 1)

  // 在 nextTick 后重新触发 send
  await nextTick()
  input.value = userText
  await nextTick()
  send()
}

onMounted(() => {
  scrollToBottom()
  if (inputRef.value) inputRef.value.focus()
})
</script>
