import { createApp } from 'vue'
import '@fontsource-variable/space-grotesk'
import '@fontsource-variable/jetbrains-mono'
import './styles/main.css'
import App from './App.vue'
import { reveal } from './directives/reveal.js'

createApp(App).directive('reveal', reveal).mount('#app')
