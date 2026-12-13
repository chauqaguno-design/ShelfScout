import { createApp, h } from 'vue'
import App from './App.vue'
import './style.css'

const app = createApp(App)
app.component('Icon', ({ name }: { name: string }) =>
  h('svg', { viewBox: '0 0 24 24', 'aria-hidden': true }, [h('use', { href: '#' + name })]))
app.mount('#app')
