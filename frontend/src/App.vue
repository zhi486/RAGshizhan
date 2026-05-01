<template>
  <div id="app">
    <aside class="sidebar">
      <div class="sidebar-header">
        <h1>前端 RAG 助手</h1>
        <p>基于本地知识库</p>
      </div>
      <nav class="sidebar-nav">
        <router-link to="/" :class="{ active: $route.path === '/' }">
          <span class="icon">💬</span>
          <span>对话</span>
        </router-link>
        <router-link to="/knowledge" :class="{ active: $route.path === '/knowledge' }">
          <span class="icon">📚</span>
          <span>知识库</span>
        </router-link>
        <router-link to="/finetune" :class="{ active: $route.path === '/finetune' }">
          <span class="icon">⚙️</span>
          <span>微调</span>
        </router-link>
      </nav>
      <div class="sidebar-footer">
        RTX 4060 · Qwen2.5-7B
      </div>
    </aside>
    <main class="main-content">
      <router-view />
    </main>
  </div>
</template>

<script setup>
</script>
