# Green screen v3 — 8 dic 2026 (programado, sin build)

Pedido del PO (7–8 dic): la cámara abre directo; el fondo (foto o VIDEO) se elige y se ve en vivo antes de grabar;
sin Clean Cut ni subtítulos (es gratis, sirve como B-roll); en el editor un botón propio "Green screen", un solo
panel, moverse con los dedos + Reset, deslizar abajo para cerrar; Export: publicar o guardar como B-roll.

| Pantalla | Figma | Estado |
|---|---|---|
| Cámara + fondo en vivo (bandeja Photos / Videos / Off, Upload junto a grabar, barra de la cámara + Edge + BG sound) | 3221:2 | Programado |
| Editor: panel único (Off / Photos / Videos, Reset, Done, rayita para deslizar), dedito "Touch to move" | 3223:2 | Programado |
| Editor mientras te mueves (recuadro con puntos, Reset azul) | 3223:60 | Programado |
| Export: "Export & post" (pantalla de export de siempre) / "Save as B-roll" | 3226:2 | Programado |
| Aviso "Saved to your Photos" | 3225:2 | Programado |
| Barra del editor con "Green screen" (sin Captions en este modo) | 3223:2 | Programado (en los demás videos la barra tiene Captions + Green screen) |

Pantallas viejas marcadas "YA NO SE USA" en Figma (no borradas): 3215:2, 3215:89, 3215:144, 3222:2.

Diferencias a revisar con capturas:
- La barra de la cámara usa los íconos de la cámara de la app (pedido del PO "el mismo menú de la cámara actual"); Figma
  dibuja círculos genéricos.
- En la cámara, "BG sound" no suena mientras grabas (el micrófono lo grabaría); se oye en el editor y en el video final.

Captura del simulador (run 48075822826) comparada con Figma 3221:2: misma estructura (✕, barra a la derecha,
aviso, Upload + grabar, bandeja Photos / Videos / Off con "+"). Se corrigió: pantalla completa (arriba salía blanco),
la barra empujaba la bandeja fuera de la pantalla, la barra empieza bajo el ✕. En el simulador no hay cámara ni fondos
guardados (por eso negro y solo "+"). La captura no se sube al repo (es público). Faltan capturas del editor (necesitan
un proyecto real).
