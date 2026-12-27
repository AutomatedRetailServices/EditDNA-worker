# Plan, Batch y Single video (PO, 27 dic 2026)

Un solo sistema: **una pantalla y todo lo demás en pop-ups** (tarjeta blanca, radio 38, a 10 pt del borde, sobre la pantalla oscurecida).
Las imágenes aprobadas se enviaron solo por el chat (llevan fotos de la PO; no van al repo público).

**Entrada de Plan aprobada por la PO (no cambiarla):** "Add videos" con Single video y Batch (iconos 3D), y debajo "Ready to schedule" con la tarjeta azul Week Plan. A las 3:22 am se cambió por la semana directa y la PO lo rechazó (3:32 am): se restauró. Batch tiene además su botón en la barra.

| Pantalla | Archivo | Pop-ups |
| --- | --- | --- |
| Batch (pestaña) y Single video | `PlanComposer.swift` | Add to your batch (Single video · Join clips), galería, Join clips |
| Plan (pestaña) | `PlanView.swift` | Ready to post, un video, Fill it for me, Share, Posted (Not posted), No videos ready yet |
| Pop-ups de Plan | `WeekPlanView.swift`, `PlanShare.swift` | — |
| Which day? | `WeekPlanView.swift` (Edits › Select, producto, Export › Add to Plan) | — |
| Selly is cutting N videos | `PlanComposer.swift` (`BatchCuttingView`) + `SellyCuttingView` | — |

Reglas
- Dos opciones = dos cuadros iguales, uno al lado del otro (nunca en lista).
- "Batch", nunca "Multiple". + Product abre siempre "What are you promoting?".
- Cada video del día tiene su propia hora (`PlanRules.times`). Se guarda al momento, sin "Build plan".
- Un video no publicado en su día sale arriba en Plan hasta 7 días (`PlanMissedLedger`, en el iPhone).
- Share entrega el video a la app (hoja de compartir del iPhone; Instagram abre en el video). CutSell nunca marca Posted solo: pregunta "Did you post it?".
- TikTok directo (Share Kit) solo funciona con la llave que da TikTok; hoy el build no la tiene.
- Abrir un video en el editor borra el archivo preparado de noche para publicarlo.

Colores (`PlanLook`): fondo #F7F8FC, tinta #0B1020, gris #5B6478, azul #1B46FA, azul claro #E8EEFF, botón #2F66FF → #1B46FA.
