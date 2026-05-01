import { reactive } from 'vue'

let msgId = 0

export const chatStore = reactive({
  messages: [],
  addMessage(role, content = '', sources = []) {
    const msg = { id: ++msgId, role, content, sources }
    this.messages.push(msg)
    return msg
  },
  clearMessages() {
    this.messages = []
  },
})
