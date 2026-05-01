import { createRouter, createWebHistory } from 'vue-router'
import ChatView from '../views/ChatView.vue'
import KnowledgeView from '../views/KnowledgeView.vue'
import FinetuneView from '../views/FinetuneView.vue'

const routes = [
  { path: '/', name: 'chat', component: ChatView },
  { path: '/knowledge', name: 'knowledge', component: KnowledgeView },
  { path: '/finetune', name: 'finetune', component: FinetuneView },
]

const router = createRouter({
  history: createWebHistory(),
  routes,
})

export default router
