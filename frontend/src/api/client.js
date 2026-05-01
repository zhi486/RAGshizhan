import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

export async function ragQuery(query, topK = 5) {
  const { data } = await api.post('/rag/query', { query, top_k: topK })
  return data
}

export async function ragStream(query, topK = 5, onToken, onContext, signal) {
  const response = await fetch('/api/rag/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, top_k: topK }),
    signal,
  })

  const reader = response.body.getReader()
  const decoder = new TextDecoder()

  while (true) {
    const { done, value } = await reader.read()
    if (done) break

    const text = decoder.decode(value)
    const lines = text.split('\n').filter(l => l.startsWith('data: '))

    for (const line of lines) {
      const payload = line.slice(6)
      if (payload === '[DONE]') return
      try {
        const data = JSON.parse(payload)
        if (data.type === 'context') onContext?.(data.data)
        if (data.type === 'token') onToken?.(data.data)
      } catch {}
    }
  }
}

export async function getKbStats() {
  const { data } = await api.get('/kb/stats')
  return data
}

export async function getKbSources() {
  const { data } = await api.get('/kb/sources')
  return data
}

export async function buildKb(sources, maxPages = 30) {
  const { data } = await api.post('/kb/build', { sources, max_pages: maxPages })
  return data
}

export async function getDataStats() {
  const { data } = await api.get('/finetune/data/stats')
  return data
}

export async function generateData(numSamples = 500) {
  const { data } = await api.post('/finetune/data/generate', { num_samples: numSamples })
  return data
}

export async function startEmbeddingTrain(params) {
  const { data } = await api.post('/finetune/train/embedding', params)
  return data
}

export async function startLlmTrain(params) {
  const { data } = await api.post('/finetune/train/llm', params)
  return data
}

export async function getTrainStatus(taskId) {
  const { data } = await api.get(`/finetune/status/${taskId}`)
  return data
}

export async function getHealth() {
  const { data } = await api.get('/health')
  return data
}

export async function cancelTask(taskId) {
  const { data } = await api.post(`/finetune/cancel/${taskId}`)
  return data
}

export async function listTasks() {
  const { data } = await api.get('/finetune/tasks')
  return data
}
