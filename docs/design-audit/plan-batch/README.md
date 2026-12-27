# Plan, Batch y Single video (PO, 27 dic 2026)

Un solo sistema: **una pantalla y todo lo demás en pop-ups** (tarjeta blanca, radio 38, a 10 pt del borde, sobre la pantalla oscurecida).
Las imágenes aprobadas se enviaron solo por el chat (llevan fotos de la PO; no van al repo público).

| Pantalla | Archivo | Pop-ups |
| --- | --- | --- |
| Plan | `PlanView.swift` | Add videos (Single video · Batch), Share, cambiar día de un video no publicado |
| Single video / Batch | `PlanComposer.swift` | Add to your batch (Single video · Join clips), galería, Join clips |
| Week Plan | `WeekPlanView.swift` | Ready to post, un video (día, hora, red, Remove), Fill it for me, No videos ready yet |
| Which day? | `WeekPlanView.swift` (sobre toda la app, desde `MainTabView`) | Edits › Select y los videos de un producto |
| Selly is cutting N videos | `PlanComposer.swift` (`BatchCuttingView`) + `SellyCuttingView` | — |

Reglas
- Dos opciones = dos cuadros iguales, uno al lado del otro (nunca en lista).
- "Batch", nunca "Multiple". + Product abre siempre "What are you promoting?".
- Cada video del día tiene su propia hora (`PlanRules.times`). Se guarda al momento, sin "Build plan".
- Un video no publicado en su día sale arriba en Plan hasta 7 días (`PlanMissedLedger`, en el iPhone).
- Share: primero se hace el video y llega a Fotos; solo entonces cuenta como publicado.
- Abrir un video en el editor borra el archivo preparado de noche para publicarlo.

Colores (`PlanLook`): fondo #F7F8FC, tinta #0B1020, gris #5B6478, azul #1B46FA, azul claro #E8EEFF, botón #2F66FF → #1B46FA.
