# Nav v7 · el carrito, como «Meet your dot», día y noche (15 dic)

Figma: 3271:2 Home día · 3271:141 Home noche · 3271:280 Selly día · 3271:380 Selly noche. APROBADO por la PO por partes en el chat (imágenes como_dot_v3, secuencia, burbujas, «sí» a noche por el sol, «camiseta»).

| | Figma | App |
|---|---|---|
| Selly | carrito, ancho 242 de 390 (62 %), ruedas en y 466 (55.2 %), carita al centro | `SellyPlacement.cartFrame`: lienzo 720×1280 del video, carrito 440 de ancho, ruedas en 830 |
| Videos | 3 → 4 → 2 (bucle) | `CartShow.chain`, `SellyVideo(then:)` |
| Saludo | 1.ª línea centrada en y 548 (64.9 %), 29 pt entre líneas | `SellyPlacement.greetingLine1 = 0.649` |
| Colores del saludo | día #0D0D0D / #5D5D5D · noche blanco / #BFC6EE | `SellyGreetingView` + `SunClock` |
| Burbuja | vidrio blanco 27 % (noche 22 %), borde 43 %, SF Pro Semibold 15, x 45 y 200 | `SellyGlassBubble`, `bubbleOrigin (0.115, 0.237)` |
| Noche | domo con los colores de ChatGPT de noche, fondo negro | `HomeV2Backdrop.nightEdge` |
| Barra / Record / Upload / caja de Selly (noche) | #16161C, elegido #2C2C36 · Record #461628/#FF5F73 · Upload #1A2250/#96AFFF · caja #1C1C22 | `CSTabBar.dark`, `pill`, `darkBox` |
| Iconos | $ a (0.513, 0.158), camiseta en vez de guitarras | `ProductShapes` |

## 16 dic — videos de Home v2 (mejorados)
- Versiones de día y de noche separadas, de 1080×2340, mejoradas en Higgsfield.
- La carita de Selly queda centrada: se medía 76 px a la derecha y ahora queda en el centro ±2 px.
- El $ es blanco.
- El hilo se ve.
- La intro ya no tiene el corte en el borde derecho.
- No hay frames nuevos en Figma: son los videos de la PO, no un diseño nuevo.
