# Assessment de diseño · Build 122 (3 dic)

- **Rama:** `feature/shop-board` (commit `6528c345`) · **Base:** build 121 · todas las pruebas pasan (run 47211392141) · TestFlight VALID (run 47214521869).

| Qué | Figma | Estado |
|---|---|---|
| Menú v9: Clean Cut grande con START HERE; 6 tarjetas en orden alfabético; solo NEW y BETA; Voiceover al final atenuada (SOON); sin chips | 3167:2 | ✅ igual (captura create_menu) |
| Batch and Plan · Multiple: selector Single video / Multiple, "Start batch", frase, 3 pasos, hasta 10 videos | 3169:71 | ✅ igual (captura batch_plan) |
| Batch and Plan · Single video: "Upload one video", 3 pasos | 3169:149 | ✅ igual (captura batch_plan_single) |
| Aviso al terminar el batch con "Plan week" → Plan my week con esos videos elegidos | (sin frame) | ✅ en código; falta probar en iPhone |
| Clon: sin competir con el video de Selly, luz entre tomas solo del fondo, sRGB sin HDR | — | ✅ en código; falta probar en iPhone |

Diferencias conocidas:
- En el simulador sin sesión no salen las imágenes ni los videos de Selly (el manifest pide sesión).
- La barra de abajo de las pantallas de Batch and Plan en Figma es la vieja (sin Home); la app usa la nueva.
- Las fuentes "Plus Jakarta Sans" del Figma se dibujan con la fuente de la app (CS.jakarta = Inter), como en todo lo demás.
